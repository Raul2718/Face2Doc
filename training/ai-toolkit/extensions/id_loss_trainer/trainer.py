"""Qwen-compatible trainer for SigmaIDLoss."""

import importlib
import os
import sys
from typing import Optional

import torch

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer


class IDLossTrainer(DiffusionTrainer):
    def __init__(self, process_id, job, config, **kwargs):
        super().__init__(process_id, job, config, **kwargs)
        self.id_loss_config = self.get_conf("id_loss", None)
        if self.id_loss_config is None:
            self.id_loss_config = (self.get_conf("network", {}) or {}).get("id_loss", {})
        self.id_loss_config = self.id_loss_config or {}

        settings = self.id_loss_config
        self.id_loss_enabled = bool(settings.get("enabled", False))
        self.id_loss_eta = float(settings.get("eta", 1.0))
        self.id_loss_sigma_scaling = str(settings.get("sigma_scaling", "one_minus_sigma_linear")).lower()
        self.id_loss_sigma_threshold = float(settings.get("sigma_threshold", 0.9))
        self.id_loss_debug = bool(settings.get("debug", False))
        self.id_loss_log_every = int(settings.get("log_every", 10))
        self.id_loss_module = None
        self._id_loss_step = 0
        self._printed_id_loss = False

        self.id_loss_ramp_start_step = settings.get("start_step")
        self.id_loss_ramp_end_step = settings.get("end_step", settings.get("stop_step"))
        if self.id_loss_ramp_start_step is not None:
            self.id_loss_ramp_start_step = int(self.id_loss_ramp_start_step)
        if self.id_loss_ramp_end_step is not None:
            self.id_loss_ramp_end_step = int(self.id_loss_ramp_end_step)
        if self.id_loss_ramp_start_step is None and self.id_loss_ramp_end_step is not None:
            self.id_loss_ramp_start_step = 0
        if self.id_loss_ramp_start_step is not None and self.id_loss_ramp_end_step is None:
            self.id_loss_ramp_end_step = self.id_loss_ramp_start_step
        if self.id_loss_ramp_start_step is not None and self.id_loss_ramp_end_step < self.id_loss_ramp_start_step:
            raise ValueError("id_loss.end_step must be >= id_loss.start_step")

    def calculate_loss(
        self,
        noise_pred: torch.Tensor,
        noise: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch,
        mask_multiplier=1.0,
        prior_pred: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        loss = super().calculate_loss(
            noise_pred=noise_pred,
            noise=noise,
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            batch=batch,
            mask_multiplier=mask_multiplier,
            prior_pred=prior_pred,
            **kwargs,
        )
        id_loss = self.compute_id_loss(noise_pred, noisy_latents, timesteps, batch)
        return loss + id_loss if id_loss is not None else loss

    def compute_id_loss(self, noise_pred, noisy_latents, timesteps, batch):
        if not self.id_loss_enabled or self.id_loss_step_scale() <= 0:
            return None
        if batch.tensor is None:
            return None

        x0_latents = self.predict_x0_latents(noise_pred, noisy_latents, timesteps)
        pred_images = self.decode_qwen_latents(x0_latents)
        target_images = batch.tensor.to(pred_images.device, dtype=pred_images.dtype)
        sigmas = self.flow_train_sigmas(timesteps, n_dim=1, dtype=torch.float32, device=pred_images.device).reshape(-1)
        id_loss_modes = getattr(batch, "id_loss_modes", ["target"] * pred_images.shape[0])
        needs_input = any(mode != "target" for mode in id_loss_modes)
        input_images = self.prepare_input_images(batch, pred_images) if needs_input else None
        module = self.get_id_loss_module()
        result = module(
            pred_images,
            target_images,
            sigma=sigmas,
            input_images=input_images,
            id_loss_mode=id_loss_modes,
            return_details=self.id_loss_debug or bool(getattr(module, "skip_failed_detection", False)),
        )
        if isinstance(result, tuple):
            raw_loss, details = result
        else:
            raw_loss, details = result, None
        if raw_loss is None:
            if self.id_loss_debug:
                print("[id_loss_trainer] id loss skipped; no valid face detections.")
            return None

        raw_loss = raw_loss.mean() if raw_loss.ndim else raw_loss
        step_scale = self.id_loss_step_scale()
        id_loss = raw_loss * step_scale
        self._log_loss(raw_loss, id_loss, sigmas, details, step_scale)
        return id_loss

    def prepare_input_images(self, batch, pred_images):
        control = getattr(batch, "control_tensor", None)
        if control is None:
            raise ValueError(
                "[id_loss_trainer] the selected id_loss_mode requires batch.control_tensor. "
                "Configure control_path or control_path_alternatives for every sample."
            )
        control = control.to(pred_images.device, dtype=pred_images.dtype)
        if control.ndim != 4 or control.shape[0] != pred_images.shape[0]:
            raise ValueError(
                "[id_loss_trainer] expected control images shaped B,C,H,W with "
                f"batch size {pred_images.shape[0]}, got {tuple(control.shape)}."
            )
        if control.shape[1] < 3:
            raise ValueError(
                "[id_loss_trainer] control images need at least three channels, " f"got {control.shape[1]}."
            )
        return control[:, :3] * 2.0 - 1.0

    def _log_loss(self, raw_loss, id_loss, sigmas, details, step_scale):
        self._id_loss_step += 1
        if not self.id_loss_debug or (
            self._printed_id_loss and (self.id_loss_log_every <= 0 or self._id_loss_step % self.id_loss_log_every != 0)
        ):
            return
        skipped = 0
        if details is not None and details.get("valid_mask") is not None:
            skipped = int((~details["valid_mask"]).sum().item())
        active_modes = details.get("id_loss_modes", []) if details is not None else []
        mode_counts = ",".join(
            f"{mode}:{active_modes.count(mode)}" for mode in ("target", "input", "mean") if mode in active_modes
        )
        if not mode_counts:
            mode_counts = "unknown"
        print(
            "[id_loss_trainer] id loss active; "
            f"raw={raw_loss.detach().float().item():.6g}, "
            f"sigma={sigmas.detach().mean().item():.6g}, "
            f"eta={self.id_loss_eta:.6g}, "
            f"scaling={self.id_loss_sigma_scaling}, "
            f"threshold={self.id_loss_sigma_threshold:.6g}, "
            f"modes={mode_counts}, "
            f"step_scale={step_scale:.6g}, "
            f"skipped_detection={skipped}, "
            f"weighted={id_loss.detach().float().item():.6g}"
        )
        self._printed_id_loss = True

    def id_loss_step_scale(self):
        if self.id_loss_ramp_start_step is None:
            return 1.0
        step = int(getattr(self, "step_num", 0))
        start, end = self.id_loss_ramp_start_step, self.id_loss_ramp_end_step
        if step < start:
            return 0.0
        if end <= start or step >= end:
            return 1.0
        return float(step - start) / float(end - start)

    def get_id_loss_module(self):
        if self.id_loss_module is not None:
            return self.id_loss_module
        python_path = self.id_loss_config.get("python_path")
        if python_path and python_path not in sys.path:
            sys.path.insert(0, python_path)
        working_dir = self.id_loss_config.get("working_dir", python_path)
        loss_class_path = self.id_loss_config.get("loss_class", "extensions.id_loss_trainer.id_loss.SigmaIDLoss")
        old_cwd = os.getcwd()
        if working_dir:
            os.chdir(working_dir)
        try:
            module_path, class_name = loss_class_path.rsplit(".", 1)
            loss_class = getattr(importlib.import_module(module_path), class_name)
            loss_kwargs = dict(self.id_loss_config.get("loss_kwargs", {}) or {})
            loss_kwargs.setdefault("device", self.device)
            loss_kwargs.setdefault("eta", self.id_loss_eta)
            loss_kwargs.setdefault("sigma_scaling", self.id_loss_sigma_scaling)
            loss_kwargs.setdefault("sigma_threshold", self.id_loss_sigma_threshold)
            self.id_loss_module = loss_class(**loss_kwargs)
        finally:
            if working_dir:
                os.chdir(old_cwd)
        self.id_loss_module = self.id_loss_module.to(self.device_torch)
        self.id_loss_module.eval()
        for parameter in self.id_loss_module.parameters():
            parameter.requires_grad = False
        return self.id_loss_module

    def predict_x0_latents(self, noise_pred, noisy_latents, timesteps):
        noisy_latents = self.primary_noisy_latents(noisy_latents, noise_pred)
        sigmas = self.flow_train_sigmas(
            timesteps,
            n_dim=noise_pred.ndim,
            dtype=noise_pred.dtype,
            device=noise_pred.device,
        )
        return noisy_latents.to(noise_pred.device, dtype=noise_pred.dtype) - sigmas * noise_pred

    @staticmethod
    def primary_noisy_latents(noisy_latents, noise_pred):
        if noisy_latents.shape == noise_pred.shape:
            return noisy_latents
        if noisy_latents.shape[0] != noise_pred.shape[0]:
            raise ValueError("ID loss received mismatched latent batch sizes.")
        if noisy_latents.shape[1] < noise_pred.shape[1]:
            raise ValueError("ID loss cannot recover target latents from noisy_latents.")
        if noisy_latents.shape[2:] != noise_pred.shape[2:]:
            raise ValueError("ID loss received mismatched latent spatial shapes.")
        return noisy_latents[:, : noise_pred.shape[1], ...]

    def decode_qwen_latents(self, latents):
        vae = self.sd.vae
        device = getattr(self.sd, "vae_device_torch", self.device_torch)
        dtype = getattr(self.sd, "vae_torch_dtype", self.sd.torch_dtype)
        if vae.device == torch.device("cpu"):
            vae.to(device)
        vae.eval()
        vae.requires_grad_(False)
        latents = latents.to(device=device, dtype=dtype).unsqueeze(2)
        mean = (
            torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        )
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        images = vae.decode(latents / std + mean, return_dict=False)[0]
        return images[:, :, 0].to(self.device_torch, dtype=self.sd.torch_dtype)

    @staticmethod
    def flow_train_sigmas(timesteps, n_dim, dtype, device):
        sigmas = timesteps.to(device=device, dtype=dtype) / 1000.0
        while sigmas.ndim < n_dim:
            sigmas = sigmas.unsqueeze(-1)
        return sigmas
