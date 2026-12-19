from toolkit.extension import Extension


class IDLossTrainerExtension(Extension):
    uid = "id_loss_trainer"
    name = "Configurable ID Loss Trainer"

    @classmethod
    def get_process(cls):
        from .trainer import IDLossTrainer

        return IDLossTrainer


AI_TOOLKIT_EXTENSIONS = [IDLossTrainerExtension]
