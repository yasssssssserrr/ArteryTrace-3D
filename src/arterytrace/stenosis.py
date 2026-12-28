"""Grade each TopBrain vessel of interest from the shape of its label mask."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

GRADES = ("none", "moderate", "severe", "occlusion")
LABELS = {
    "BA": 1, "R-P1P2": 2, "L-P1P2": 3, "R-ICA-C6-C7": 4, "R-M1": 5, "L-ICA-C6-C7": 6, "L-M1": 7,
    "R-Pcom": 8, "L-Pcom": 9, "R-A1A2": 11, "L-A1A2": 12, "R-A3": 13, "L-A3": 14, "R-M2": 17, "R-M3": 18,
    "L-M2": 19, "L-M3": 20, "R-P3P4": 21, "L-P3P4": 22, "R-VA": 23, "L-VA": 24, "R-OA": 33, "L-OA": 34,
    "R-ICA-C1-C5": 35, "L-ICA-C1-C5": 36, "VoG": 37, "StS": 38, "R-ICV": 39, "L-ICV": 40, "SSS": 43,
    "ConS": 44, "R-TS": 45, "L-TS": 46, "R-SigS": 47, "L-SigS": 48,
}
ARTERIES = ("BA", *(f"{side}-{name}" for name in ("P1P2", "ICA-C6-C7", "M1", "A1A2", "M2", "VA", "OA", "ICA-C1-C5")
                    for side in "RL"))
VEINS = ("VoG", "StS", "SSS", "R-TS", "L-TS", "R-SigS", "L-SigS")
VESSELS = ARTERIES + VEINS
SCORED_VESSELS = {"CTA": VESSELS, "MRA": ARTERIES}  # TB56 labels no veins in MRA

# Vessels expected at the two ends. "*" is the vessel's own side. A blocked vessel often stops short of them.
_ENDS = {
    "BA": (("R-VA", "L-VA"), ("R-P1P2", "L-P1P2")),
    "P1P2": (("BA", "*-Pcom", "*-ICA-C6-C7"), ("*-P3P4",)),
    "ICA-C6-C7": (("*-ICA-C1-C5",), ("*-M1",)),
    "M1": (("*-ICA-C6-C7",), ("*-M2",)),
    "A1A2": (("*-ICA-C6-C7",), ("*-A3",)),
    "M2": (("*-M1",), ("*-M3",)),
    "VA": (("BA",), ("BA",)),
    "OA": (("*-ICA-C6-C7", "*-ICA-C1-C5"),) * 2,
    "ICA-C1-C5": (("*-ICA-C6-C7",),) * 2,
    "VoG": (("StS",), ("R-ICV", "L-ICV")),
    "StS": (("VoG",), ("ConS", "SSS", "R-TS", "L-TS")),
    "SSS": (("ConS", "R-TS", "L-TS", "StS"),) * 2,
    "TS": (("ConS", "SSS", "StS"), ("*-SigS",)),
    "SigS": (("*-TS",),) * 2,
}

SIZES = ("volume", "length", "width", "narrowest", "width_p10", "width_p90")
FEATURES = (*SIZES, "pieces", "detached", "narrowing", "taper", "inflow_gap", "outflow_gap", "absent_neighbors")
MIN_PIECE = 10  # voxels
# The smallest ophthalmic artery in the TB56 training labels has 2.96 mm³. Smaller ones are segmentation noise.
MIN_OPHTHALMIC = 2.9
MAX_GAP = 15.0  # mm
CUBE = np.ones((3, 3, 3))


def _side(vessel):
    return vessel.split("-", 1) if vessel[:2] in ("R-", "L-") else (None, vessel)


def _other_side(vessel):
    side, name = _side(vessel)
    return f"{'L' if side == 'R' else 'R'}-{name}" if side else None


def _neighbors(vessel):
    side, name = _side(vessel)
    return [[other.replace("*", str(side)) for other in group] for group in _ENDS[name]]


def _centerline(mask, spacing):
    """Longest path through the skeleton of one connected piece, in mm."""
    voxels = np.argwhere(skeletonize(mask))
    if len(voxels) < 3:
        return np.argwhere(mask).mean(axis=0, keepdims=True) * spacing
    points = voxels * spacing
    pairs = cKDTree(voxels).query_pairs(1.8, output_type="ndarray")
    steps = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    graph = coo_matrix((steps, (pairs[:, 0], pairs[:, 1])), shape=(len(voxels),) * 2).tocsr()

    def farthest(start):
        distance, previous = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
        return int(np.where(np.isfinite(distance), distance, -1).argmax()), previous

    start, _ = farthest(0)
    end, previous = farthest(start)
    path = [end]
    while path[-1] != start:
        path.append(int(previous[path[-1]]))
    return points[path]


def _width_profile(voxels, centerline, voxel_volume):
    """Vessel diameter at about every mm of the centerline, from the volume around it."""
    steps = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    length = float(steps.sum())
    count = int(length)
    if count < 4:
        ball = 2 * (len(voxels) * voxel_volume * 3 / 4 / np.pi) ** (1 / 3)
        return length, centerline.mean(axis=0, keepdims=True), np.array([ball])
    travelled = np.r_[0, np.cumsum(steps)]
    smooth = ndimage.uniform_filter1d(centerline, 5, axis=0, mode="nearest")
    fine = np.linspace(0, length, 8 * count + 1)
    curve = np.stack([np.interp(fine, travelled, axis) for axis in smooth.T], axis=1)
    # Each voxel counts for the two steps around it. Counting only the nearest makes even vessels look uneven.
    position = cKDTree(curve).query(voxels)[1] / 8
    step = np.minimum(position.astype(int), count - 1)
    share = position - step
    area = np.bincount(step, 1 - share, count + 1) + np.bincount(step + 1, share, count + 1)
    area *= voxel_volume / (length / count)
    area[[0, -1]] *= 2  # The end points own half a step
    return length, curve[::8], 2 * np.sqrt(ndimage.uniform_filter1d(area, 3, mode="nearest") / np.pi)


def _narrowing(width):
    """Lowest ratio of the width to the normal width beside it, and where it is."""
    lowest, position = 1.0, int(width.argmin())
    for i in range(2, len(width) - 2):
        beside = [np.median(part) for part in (width[max(0, i - 12):max(0, i - 2)], width[i + 3:i + 13])
                  if len(part) >= 3]
        if beside and width[i] / max(np.mean(beside), 0.1) < lowest:
            lowest, position = width[i] / max(np.mean(beside), 0.1), i
    return float(lowest), position


def _measure_vessel(points, spacing):
    index = np.rint(points / spacing).astype(int)
    low = index.min(axis=0) - 1
    mask = np.zeros(index.max(axis=0) - low + 2, dtype=bool)
    mask[tuple((index - low).T)] = True
    pieces, _ = ndimage.label(mask, CUBE)
    sizes = np.bincount(pieces.ravel())[1:]
    largest = pieces == 1 + sizes.argmax()

    volume = spacing.prod()
    length, centers, width = _width_profile(
        np.argwhere(largest) * spacing, _centerline(largest, spacing), volume)
    core = width[2:-2] if len(width) >= 9 else width
    narrowing, position = _narrowing(width)
    ends = [max(part.mean(), 0.1) for part in (width[:3], width[-3:])]
    return {
        "volume": float(len(points) * volume),
        "length": length,
        "width": float(np.median(core)),
        "narrowest": float(core.min()),
        "width_p10": float(np.percentile(core, 10)),
        "width_p90": float(np.percentile(core, 90)),
        "pieces": int((sizes >= MIN_PIECE).sum()),
        "detached": float(1 - sizes.max() / sizes.sum()),
        "narrowing": narrowing,
        "taper": float(abs(np.log(ends[0] / ends[1]))) if len(width) > 1 else 0.0,
        "location": [int(value) for value in np.rint(centers[position] / spacing) + low],
    }


def measure(labels, spacing, modality):
    """Measure every scored vessel. `labels` has LPS+ axes in x, y, z order. Absent vessels are None."""
    spacing = np.asarray(spacing, dtype=float)
    boxes = ndimage.find_objects(labels, max_label=max(LABELS.values()))
    points = {}
    for vessel, label in LABELS.items():
        box = boxes[label - 1]
        if box is not None:
            points[vessel] = (np.argwhere(labels[box] == label) + [axis.start for axis in box]) * spacing

    result = {}
    for vessel in SCORED_VESSELS[modality]:
        own = points.get(vessel)
        if own is None or (vessel.endswith("-OA") and len(own) * spacing.prod() < MIN_OPHTHALMIC):
            result[vessel] = None
            continue
        found = _measure_vessel(own, spacing)
        tree, ends = cKDTree(own), _neighbors(vessel)
        for name, group in zip(("inflow_gap", "outflow_gap"), ends):
            gaps = [tree.query(points[other])[0].min() for other in group if other in points]
            found[name] = float(min([*gaps, MAX_GAP]))
        neighbors = {other for group in ends for other in group}
        found["absent_neighbors"] = sum(other not in points for other in neighbors) / len(neighbors)
        result[vessel] = found
    return result


def feature_vector(found):
    return np.array([np.log(max(found[name], 0.05)) if name in SIZES else found[name] for name in FEATURES])


def to_rows(vessels, modality, reference):
    """Differences from the healthy reference, and between the left and the right vessel."""
    difference = {vessel: feature_vector(found) - reference[modality, vessel]
                  for vessel, found in vessels.items() if found}
    rows = []
    for vessel, own in difference.items():
        other = difference.get(_other_side(vessel))
        sides = np.zeros(len(SIZES)) if other is None else (own - other)[:len(SIZES)]
        rows.append(np.r_[own, sides, modality == "CTA", vessel in VEINS])
    return list(difference), np.array(rows)


def choose_grades(probabilities, boost):
    """The score weighs every grade of a vessel equally, so rare grades count more than their probability."""
    return [GRADES[i] for i in (probabilities * [1, *boost]).argmax(axis=1)]


def grade(vessels, modality, model):
    names, rows = to_rows(vessels, modality, model["reference"])
    if not names:
        return {}
    return dict(zip(names, choose_grades(model["forest"].predict_proba(rows), model["boost"])))


def report(vessels, grades):
    """The result in the challenge's JSON format."""
    return {
        "stenoses": [{"location": vessels[vessel]["location"], "vessel": vessel, "grade": found}
                     for vessel, found in grades.items() if found != "none"],
        "missing": [vessel for vessel, found in vessels.items() if found is None],
    }


def degrade(labels, strength, seed):
    """Roughen the vessel surfaces, so that a model trained on expert masks also accepts predicted ones."""
    random = np.random.default_rng(seed)
    result = np.zeros_like(labels)
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        box = tuple(slice(max(0, axis.start - 2), axis.stop + 2) for axis in box)
        mask = labels[box] == label
        noise = ndimage.gaussian_filter(random.standard_normal(mask.shape, dtype=np.float32), 1.5)
        inside = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
        inside -= np.where(mask, 0.5, -0.5)
        rough = (inside + noise * strength / noise.std() > 0.05) & (mask | (labels[box] == 0))
        pieces, _ = ndimage.label(rough, CUBE)
        sizes = np.bincount(pieces.ravel())
        sizes[0] = 0
        result[box][(sizes > MIN_PIECE)[pieces]] = label
    return result
