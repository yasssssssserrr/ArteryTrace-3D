"""TB56 inference: the UZH ensemble labels the 36 arteries, our model adds veins and external carotids."""

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from acvl_utils.morphology.morphology_helper import generic_filter_components
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from scipy.ndimage import find_objects

from coordmednext_ta36.geometry import ABSENT_VESSELS
from fusion import fuse, merge, most_likely
from uzh_primus import build_primus

do_you_use_pytorch_cuda = True

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/opt/ml/model")) / "arterytrace-tb56"
ARTERY_MODELS = ("uzh-resencm", "uzh-plainconv", "uzh-primus")
EXTENDED_MODEL = "tb56"
# UZH removes components up to this many voxels from its own predictions.
SMALL_COMPONENT = 10
# Veins and external carotids also lose pieces under this share of their largest piece.
FIRST_NEW_LABEL, SMALL_SHARE = 37, 0.1


def select_device():
    requested = os.environ.get("TB56_DEVICE", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No GPU found. Four models on CPU would exceed the 15 minute limit.")
    return torch.device(requested)


def load_model(name, device):
    folder = MODEL_DIR / name
    plans = PlansManager(json.loads((folder / "plans.json").read_bytes()))
    dataset = json.loads((folder / "dataset.json").read_bytes())
    checkpoint = torch.load(folder / "checkpoint.pth", map_location="cpu", weights_only=True)
    configuration = plans.get_configuration(checkpoint["configuration"])
    arguments = dict(configuration.network_arch_init_kwargs)
    spec = arguments.pop("_primus", None)
    classes = len(dataset["labels"])
    if spec:
        network = build_primus(spec, classes)
    else:
        network = get_network_from_plans(
            configuration.network_arch_class_name, arguments,
            configuration.network_arch_init_kwargs_req_import, 1, classes,
            allow_init=False, deep_supervision=False,
        )
    network.load_state_dict(checkpoint["network_weights"])
    predictor = nnUNetPredictor(use_mirroring=False, device=device, allow_tqdm=False,
                                perform_everything_on_device=device.type == "cuda")
    predictor.manual_initialization(network.to(device).eval(), plans, configuration, None, dataset, name, None)
    return predictor


def preprocess(scan):
    folder = MODEL_DIR / ARTERY_MODELS[0]
    plans = PlansManager(json.loads((folder / "plans.json").read_bytes()))
    dataset = json.loads((folder / "dataset.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="tb56-") as temporary:
        path = Path(temporary) / "case_0000.nii"
        sitk.WriteImage(scan, str(path))
        data, _, properties = DefaultPreprocessor(verbose=False).run_case(
            [str(path)], None, plans, plans.get_configuration("3d_fullres"), dataset)
    return torch.from_numpy(np.asarray(data)), properties


def predict_logits(name, data, device):
    started = time.time()
    predictor = load_model(name, device)
    plans, configuration = predictor.plans_manager, predictor.configuration_manager
    # All models share one preprocessed scan, so their grids and normalization must agree.
    if (not np.allclose(configuration.spacing, (0.6, 0.375, 0.375), atol=1e-4)
            or configuration.normalization_schemes != ["ZScoreNormalization"]
            or list(plans.transpose_forward) != [0, 1, 2]):
        raise ValueError(f"{name} needs different preprocessing")
    logits = predictor.predict_sliding_window_return_logits(data).cpu()
    del predictor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"{name}: {time.time() - started:.0f} s", flush=True)
    return logits


def remove_small_components(labels):
    cleaned = labels.copy()
    for label, box in enumerate(find_objects(labels), start=1):
        if box is None:
            continue
        mask = labels[box] == label
        share = SMALL_SHARE if label >= FIRST_NEW_LABEL else 0
        keep = generic_filter_components(
            mask, lambda ids, sizes: [i for i, size in zip(ids, sizes)
                                      if size > SMALL_COMPONENT and size >= share * max(sizes)])
        cleaned[box][mask & ~keep] = 0
    return cleaned


def segment(scan, modality):
    """Label one LPS scan and return the array in its own voxel grid."""
    device = select_device()
    data, properties = preprocess(scan)
    shape = properties["shape_after_cropping_and_before_resampling"]
    with torch.inference_mode():
        arteries = fuse((predict_logits(name, data, device) for name in ARTERY_MODELS), shape, device=device)
        first, last = ABSENT_VESSELS[modality]
        extended = most_likely(predict_logits(EXTENDED_MODEL, data, device), shape,
                               absent=range(first, last + 1), device=device)
    labels = np.zeros(properties["shape_before_cropping"], dtype=np.uint8)
    box = tuple(slice(start, stop) for start, stop in properties["bbox_used_for_cropping"])
    labels[box] = merge(arteries, extended)
    return remove_small_components(labels)


def infer(image, modality):
    started = time.time()
    orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(image.GetDirection())
    scan = sitk.DICOMOrient(image, "LPS")
    mask = sitk.GetImageFromArray(segment(scan, modality))
    mask.CopyInformation(scan)
    mask = sitk.DICOMOrient(mask, orientation)
    if mask.GetSize() != image.GetSize():
        raise RuntimeError(f"Mask size {mask.GetSize()} does not match the scan {image.GetSize()}")
    mask.CopyInformation(image)
    print(f"Finished in {time.time() - started:.0f} s", flush=True)
    return mask


def infer_ct(img: sitk.Image) -> sitk.Image:
    return infer(img, "ct")


def infer_mr(img: sitk.Image) -> sitk.Image:
    return infer(img, "mr")
