import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stenosis_model

from arterytrace.stenosis import LABELS, VESSELS


def container_main():
    pytest.importorskip("SimpleITK")
    # Both containers have a main.py, so load this one under its own name.
    spec = importlib.util.spec_from_file_location("stenosis_main", ROOT / "submission/topbrain-stenosis/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan(radius):
    labels = np.zeros((40, 40, 60), dtype=np.uint8)
    x, y = np.ogrid[:40, :40]
    labels[(x - 20) ** 2 + (y - 20) ** 2 <= radius**2, 5:55] = LABELS["BA"]
    return labels


@pytest.fixture
def trained():
    cases = [f"topcow_ct_{i:03d}" for i in range(48)]
    radius = {0: 6, 1: 4.5, 2: 3, 3: 1.5}
    measured = {case: stenosis_model.measure(scan(radius[i % 4]), (0.5,) * 3, "CTA") for i, case in enumerate(cases)}
    truth = {case: {"BA": i % 4} for i, case in enumerate(cases)}
    return stenosis_model.fit({"expert": measured}, truth, cases)


def test_true_grades_keep_the_worst_grade_and_leave_out_missing_vessels(tmp_path):
    sites = [{"vessel": "BA", "grade": "occlusion"}, {"vessel": "BA", "grade": "moderate"}]
    (tmp_path / "topcow_ct_001.json").write_text(json.dumps({"stenoses": sites, "missing": ["L-OA"]}))
    grades = stenosis_model.true_grades(tmp_path)["topcow_ct_001"]
    assert grades["BA"] == 3 and grades["R-VA"] == 0 and "L-OA" not in grades


def test_container_grades_a_thin_vessel_and_reports_absent_ones(trained):
    found = container_main().detect(scan(1.5), (0.5,) * 3, "CTA", trained)
    assert [(site["vessel"], site["grade"]) for site in found["stenoses"]] == [("BA", "occlusion")]
    assert set(found["missing"]) == set(VESSELS) - {"BA"}
    json.dumps(found)


def test_container_reports_every_vessel_missing_for_an_empty_mask(trained):
    found = container_main().detect(np.zeros((20, 20, 20), np.uint8), (0.5,) * 3, "MRA", trained)
    assert found["stenoses"] == [] and len(found["missing"]) == 17
