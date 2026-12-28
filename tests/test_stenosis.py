import numpy as np
import pytest

pytest.importorskip("skimage")

from arterytrace.stenosis import (
    ARTERIES, FEATURES, LABELS, VESSELS, choose_grades, degrade, measure, report, to_rows,
)

SPACING = (0.5, 0.5, 0.5)


def tube(vessel, radius, length=80, offset=20):
    """A straight vessel along z whose radius (in voxels) may depend on z."""
    labels = np.zeros((40, 40, 120), dtype=np.uint8)
    x, y = np.ogrid[:40, :40]
    for z in range(length):
        r = radius(z) if callable(radius) else radius
        labels[..., z + offset][(x - 20) ** 2 + (y - 20) ** 2 <= r**2] = LABELS[vessel]
    return labels


def test_measures_the_width_and_length_of_a_straight_vessel():
    found = measure(tube("L-VA", 4), SPACING, "CTA")["L-VA"]
    assert found["width"] == pytest.approx(4.0, abs=0.5)
    assert found["length"] == pytest.approx(40, abs=5)
    assert found["narrowing"] > 0.85
    assert found["pieces"] == 1


def test_finds_the_narrowest_point():
    labels = tube("L-VA", lambda z: 2 if 36 <= z < 46 else 5)
    found = measure(labels, SPACING, "CTA")["L-VA"]
    assert found["narrowing"] < 0.65
    assert abs(found["location"][2] - 61) <= 6


def test_vessel_without_voxels_is_absent():
    found = measure(tube("L-VA", 4), SPACING, "MRA")
    assert set(found) == set(ARTERIES)
    assert found["BA"] is None


def test_tiny_ophthalmic_artery_counts_as_absent():
    labels = np.zeros((20, 20, 20), dtype=np.uint8)
    labels[5:7, 5:7, 5:10] = LABELS["R-OA"]
    assert measure(labels, SPACING, "CTA")["R-OA"] is None


def test_single_voxel_vessel_does_not_fail():
    labels = np.zeros((10, 10, 10), dtype=np.uint8)
    labels[4, 4, 4] = LABELS["BA"]
    found = measure(labels, SPACING, "CTA")["BA"]
    assert all(np.isfinite(found[name]) for name in FEATURES)


def test_two_pieces_are_counted_and_the_neighbor_gap_is_measured():
    labels = tube("R-VA", 4, length=30) + tube("R-VA", 4, length=30, offset=60)
    labels[18:22, 18:22, 95:100] = LABELS["BA"]
    found = measure(labels, SPACING, "CTA")["R-VA"]
    assert found["pieces"] == 2
    assert found["inflow_gap"] == pytest.approx(3.0, abs=0.6)


def test_rows_compare_each_vessel_with_its_healthy_reference():
    vessels = measure(tube("L-VA", 4), SPACING, "CTA")
    reference = {("CTA", v): np.zeros(len(FEATURES)) for v in VESSELS}
    names, rows = to_rows(vessels, "CTA", reference)
    assert names == ["L-VA"]
    assert rows.shape[0] == 1 and np.isfinite(rows).all()


def test_rare_grades_need_less_probability():
    probabilities = np.array([[0.9, 0.02, 0.0, 0.08], [0.85, 0.02, 0.0, 0.13], [0.8, 0.1, 0.1, 0.0]])
    assert choose_grades(probabilities, (14, 14, 8)) == ["none", "occlusion", "moderate"]


def test_report_lists_findings_and_missing_vessels():
    vessels = {"BA": {"location": [1, 2, 3]}, "R-VA": {"location": [4, 5, 6]}, "L-VA": None}
    assert report(vessels, {"BA": "none", "R-VA": "severe"}) == {
        "stenoses": [{"location": [4, 5, 6], "vessel": "R-VA", "grade": "severe"}],
        "missing": ["L-VA"],
    }


def test_simulated_flaws_are_repeatable_and_add_no_new_labels():
    labels = tube("L-VA", 3)
    first, second = degrade(labels, 0.7, seed=1), degrade(labels, 0.7, seed=1)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, labels)
    assert set(np.unique(first)) <= {0, LABELS["L-VA"]}
