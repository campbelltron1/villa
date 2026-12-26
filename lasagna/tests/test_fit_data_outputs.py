"""Exercise the dense fit writers without loading a model or optimizing a volume."""
import numpy as np
import pytest
from vc_reader import images

import lasagna_fit_data as fit


@pytest.mark.parametrize("width", [7, 3])
def test_fit_tifs_preserve_pages_and_channels(tmp_path, width):
    field = np.arange(2 * 5 * width, dtype=np.float32).reshape(2, 5, width)
    normal = np.stack((field, -field, field + 1))
    out = tmp_path / "tifs"
    fit._write_fit_tifs(out, normal, field, field % 2, field / 10)

    for z in range(len(field)):
        page = images.read(out / "normal.tif", page=z)
        assert page.shape == (5, width, 3)
        for channel in range(3):
            np.testing.assert_array_equal(page[..., channel], normal[channel, z])
        for name, ref in (("winding", field), ("validity", field % 2), ("density", field / 10)):
            page = images.read(out / f"{name}.tif", page=z)
            assert page.dtype == np.float32
            np.testing.assert_array_equal(page, ref[z])
