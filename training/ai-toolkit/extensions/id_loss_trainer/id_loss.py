"""Configurable sigma-aware identity loss."""

from collections.abc import Sequence
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaface import AdaFace
from .face_cropper import FaceCropper


class SigmaIDLoss(nn.Module):
    """Keep gradients only through prediction identity embeddings."""

    SUPPORTED_SIGMA_SCALINGS = {"one_minus_sigma_linear", "sigma_quadratic", "sigma_linear", "none"}
    SUPPORTED_ID_LOSS_MODES = {"target", "input", "mean"}

    def __init__(
        self,
        device,
        adaface_checkpoint_path,
        crop_type: Optional[str] = "mtcnn_aligned_crop",
        batch_average: bool = True,
        skip_failed_detection: bool = False,
        eta: float = 1.0,
        sigma_scaling: str = "one_minus_sigma_linear",
        sigma_threshold: float = 0.9,
    ):
        super().__init__()
        sigma_scaling = str(sigma_scaling).lower()
        if sigma_scaling not in self.SUPPORTED_SIGMA_SCALINGS:
            options = ", ".join(sorted(self.SUPPORTED_SIGMA_SCALINGS))
            raise ValueError(f"Unknown sigma_scaling {sigma_scaling!r}; supported values: {options}.")
        self.device = device
        self.crop_type = crop_type
        self.batch_average = bool(batch_average)
        self.skip_failed_detection = bool(skip_failed_detection)
        self.eta = float(eta)
        self.sigma_scaling = sigma_scaling
        self.sigma_threshold = float(sigma_threshold)
        self.frs = AdaFace(device=device, checkpoint_path=adaface_checkpoint_path)
        self.cropper = FaceCropper(device=device, crop_type=crop_type) if crop_type is not None else None

    def compute_lambda(self, sigma: torch.Tensor):
        """Compute eta times the configured sigma scaling."""
        if self.sigma_scaling == "one_minus_sigma_linear":
            scaling = 1.0 - sigma
        elif self.sigma_scaling == "sigma_quadratic":
            scaling = sigma.square()
        elif self.sigma_scaling == "sigma_linear":
            scaling = sigma
        else:
            scaling = torch.ones_like(sigma)
        return torch.where(
            sigma >= self.sigma_threshold,
            torch.zeros_like(sigma),
            self.eta * scaling,
        )

    @staticmethod
    def _sigma_for_batch(sigma, batch_size: int, device):
        sigma = torch.as_tensor(sigma, device=device, dtype=torch.float32).reshape(-1)
        if sigma.numel() == 1 and batch_size != 1:
            sigma = sigma.expand(batch_size)
        if sigma.numel() != batch_size:
            raise ValueError(f"Expected {batch_size} sigma values, got shape {tuple(sigma.shape)}.")
        return sigma

    @classmethod
    def _id_loss_modes_for_batch(
        cls,
        id_loss_mode: Union[str, Sequence[str]],
        batch_size: int,
    ):
        if isinstance(id_loss_mode, str):
            modes = [id_loss_mode] * batch_size
        else:
            modes = list(id_loss_mode)
        if len(modes) != batch_size:
            raise ValueError(f"Expected {batch_size} id_loss_mode values, got {len(modes)}.")
        modes = [str(mode).lower() for mode in modes]
        invalid_modes = sorted(set(modes) - cls.SUPPORTED_ID_LOSS_MODES)
        if invalid_modes:
            options = ", ".join(sorted(cls.SUPPORTED_ID_LOSS_MODES))
            invalid = ", ".join(repr(mode) for mode in invalid_modes)
            raise ValueError(f"Unknown id_loss_mode values: {invalid}; supported values: {options}.")
        return modes

    def _crop(self, pred, target, input_images, needs_input_mask):
        batch_size = pred.shape[0]
        if self.cropper is None:
            mask = torch.ones(batch_size, device=pred.device, dtype=torch.bool)
            return pred, target, input_images, mask, {"valid_mask": mask}

        needs_input = bool(needs_input_mask.any().item())
        if self.skip_failed_detection:
            pred_crops, pred_valid = self.cropper.crop_with_mask(pred)
            with torch.no_grad():
                target_crops, target_valid = self.cropper.crop_with_mask(target)
                if needs_input:
                    input_crops, input_valid = self.cropper.crop_with_mask(input_images)
                else:
                    input_crops, input_valid = None, None
            mask = pred_valid & target_valid
            if needs_input:
                mask = mask & (~needs_input_mask | input_valid)
        else:
            pred_crops = self.cropper.crop(pred)
            with torch.no_grad():
                target_crops = self.cropper.crop(target)
                input_crops = self.cropper.crop(input_images) if needs_input else None
            mask = torch.ones(batch_size, device=pred.device, dtype=torch.bool)
            pred_valid = target_valid = mask
            input_valid = mask if needs_input else None

        details = {
            "pred_crops": pred_crops,
            "target_crops": target_crops,
            "pred_valid_mask": pred_valid,
            "target_valid_mask": target_valid,
            "valid_mask": mask,
        }
        if needs_input:
            details.update({"input_crops": input_crops, "input_valid_mask": input_valid})
        return pred_crops, target_crops, input_crops, mask, details

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sigma: torch.Tensor,
        input_images: Optional[torch.Tensor] = None,
        id_loss_mode: Union[str, Sequence[str]] = "target",
        return_details: bool = False,
    ):
        if pred.ndim != 4 or target.ndim != 4 or pred.shape[0] != target.shape[0]:
            raise ValueError("pred and target must be B,C,H,W tensors with equal batch size.")
        modes = self._id_loss_modes_for_batch(id_loss_mode, pred.shape[0])
        mode_indices = torch.tensor(
            [{"target": 0, "input": 1, "mean": 2}[mode] for mode in modes],
            device=pred.device,
            dtype=torch.int64,
        )
        needs_input_mask = mode_indices.ne(0)
        needs_input = bool(needs_input_mask.any().item())
        if needs_input and (input_images is None or input_images.ndim != 4 or input_images.shape[0] != pred.shape[0]):
            raise ValueError(
                "input_images must be a B,C,H,W tensor matching pred when id_loss_mode requires input."
            )

        pred, target = pred.float(), target.float()
        input_images = input_images.float() if input_images is not None else None
        sigma = self._sigma_for_batch(sigma, pred.shape[0], pred.device)
        pred_crops, target_crops, input_crops, mask, details = self._crop(
            pred,
            target,
            input_images,
            needs_input_mask,
        )
        if not mask.any():
            details["id_loss_modes"] = []
            return (None, details) if return_details else None

        pred_crops = pred_crops[mask]
        target_crops = target_crops[mask]
        sigma = sigma[mask]
        mode_indices = mode_indices[mask]
        active_modes = [mode for mode, is_valid in zip(modes, mask.tolist()) if is_valid]
        if input_crops is not None:
            input_crops = input_crops[mask]

        pred_emb = self.frs(pred_crops, enable_grad=True)
        with torch.no_grad():
            target_emb = self.frs(target_crops, enable_grad=False).detach()
            input_emb = None
            if mode_indices.ne(0).any():
                input_emb = self.frs(input_crops, enable_grad=False).detach()

        sim_target = F.cosine_similarity(pred_emb, target_emb, dim=1)
        identity_loss = 1.0 - sim_target
        if mode_indices.ne(0).any():
            sim_input = F.cosine_similarity(pred_emb, input_emb, dim=1)
            identity_loss = torch.where(mode_indices.eq(1), 1.0 - sim_input, identity_loss)
            identity_loss = torch.where(mode_indices.eq(2), 1.0 - (sim_target + sim_input) / 2.0, identity_loss)
        lambda_id = self.compute_lambda(sigma.to(identity_loss.dtype))
        loss = identity_loss * lambda_id

        details.update(
            {
                "identity_loss": identity_loss.detach(),
                "lambda_id": lambda_id.detach(),
                "id_loss_modes": active_modes,
            }
        )
        if self.batch_average:
            loss = loss.mean()
        return (loss, details) if return_details else loss


IDLoss = SigmaIDLoss
