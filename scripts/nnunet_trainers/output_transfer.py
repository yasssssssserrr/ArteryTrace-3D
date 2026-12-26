"""Keep pretrained output weights for classes that both label maps share by name."""

import json
from pathlib import Path

import torch


def transfer_output_layers(network, labels, weights):
    """nnU-Net restarts every output layer. Copy back the rows of the shared classes."""
    source_labels = json.loads((Path(weights).resolve().parents[1] / "dataset.json").read_bytes())["labels"]
    if any(isinstance(value, (list, tuple)) for value in (*labels.values(), *source_labels.values())):
        print("Output layers are not transferred between region-based label maps")
        return []
    shared = [name for name in labels if name in source_labels]
    target_rows = [int(labels[name]) for name in shared]
    source_rows = [int(source_labels[name]) for name in shared]
    source = torch.load(weights, map_location="cpu", weights_only=False)["network_weights"]
    parameters = {key: value for key, value in network.named_parameters() if ".seg_layers." in key}
    if not shared or not parameters:
        raise ValueError(f"No output classes to transfer from {weights}")
    with torch.no_grad():
        for key, value in parameters.items():
            if len(value) != len(labels) or len(source[key]) != len(source_labels):
                raise ValueError(f"{key} does not have one row per class")
            value[target_rows] = source[key][source_rows].to(value)
    print(f"Transferred {len(shared)} of {len(labels)} output classes from {weights}")
    return shared
