"""Keep the custom transform importable in spawned augmentation workers."""

import centerline_recall  # noqa: F401
import vessel_initialization  # noqa: F401
from nnunetv2.run.run_training import run_training_entry


if __name__ == "__main__":
    run_training_entry()
