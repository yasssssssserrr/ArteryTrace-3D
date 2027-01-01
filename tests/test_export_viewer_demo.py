import numpy as np

from scripts.export_viewer_demo import to_8_bit


def test_scans_are_clipped_to_the_display_range():
    assert to_8_bit(np.array([-1000.0, -100.0, 300.0, 700.0, 3000.0]), "ct").tolist() == [0, 0, 128, 255, 255]
    mra = to_8_bit(np.arange(10000.0), "mr")
    assert mra.min() == 0 and mra.max() == 255 and (np.diff(mra.astype(int)) >= 0).all()
