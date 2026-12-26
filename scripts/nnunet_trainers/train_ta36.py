"""Run nnU-Net training with the project's trainers and pretrained output layer transfer."""

# Keep the custom transforms importable in spawned augmentation workers.
import centerline_recall  # noqa: F401
import side_swap  # noqa: F401
import vessel_initialization  # noqa: F401
from nnunetv2.run import run_training
from output_transfer import transfer_output_layers

nnunet_load_checkpoint = run_training.maybe_load_checkpoint


def load_checkpoint(trainer, continue_training, validation_only, pretrained_weights=None):
    nnunet_load_checkpoint(trainer, continue_training, validation_only, pretrained_weights)
    if pretrained_weights is not None and not validation_only:
        transfer_output_layers(trainer.network, trainer.dataset_json["labels"], pretrained_weights)


if __name__ == "__main__":
    run_training.maybe_load_checkpoint = load_checkpoint
    run_training.run_training_entry()
