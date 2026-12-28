"""Exercise the GPU encoder transition on CPU with public PHerc0211 predictions."""
import hashlib
import os
from pathlib import Path
import sys
import json
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import torch
from vc_reader.reader import open_zarr, ZarrWriter

import gpu_pause
import preprocess_cos_omezarr as prep
from lasagna.inference_provenance import validate_portable_bundle


ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"
PINS = {
    ".zarray": "e94ae5d7a63dfbf5923a0030f3d2fe969383995acf02ffb60f73e72959e6319f",
    "45/18/10": "7342d6af995a818f913f9f3f537304cb10e2ee66964296ecb8d1e0f6bba6e2fe",
}


def read_crop(root):
    for key, pin in PINS.items():
        if os.environ.get("PHERC0211_LEVEL"):
            data = (Path(os.environ["PHERC0211_LEVEL"]) / key).read_bytes()
        else:
            with urlopen(ROOT + key, timeout=20) as response:
                data = response.read(600000)
        assert hashlib.sha256(data).hexdigest() == pin
        file = root / "real" / key
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(data)
    crop = open_zarr(root / "real", threads=1)[8704:8736, 3584:3616, 2048:2080]
    assert crop.shape == (32,) * 3 and np.count_nonzero(crop) == 3476
    return crop


def snapshot(bundle):
    return {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}


from scipy import ndimage
from lasagna.lasagna_volume import LasagnaVolume
from pred_dt_encode import encode_pred_dt
from textwrap import dedent


def prior_builder(path):
    # Only execute the pinned, pre-encoder marker and array expressions.
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "cb86f733816e68406a4296f9e6f55238111b4e74f0e30e1eb1dd578dd0a48088"
    text = raw.decode()
    marker = text[text.index("def _pred_dt_marker("):text.index("def _check_pred_dt_resume(")]
    scope = dict(hashlib=hashlib, Path=Path, is_remote=prep.is_remote)
    exec(marker, scope)
    body = dedent(text[text.index("\t\t\touter_dt = cnd."):text.index("\t\t\tdel m_gpu, outer_dt")])

    def encode(mask):
        results = []
        exec(body, dict(cp=np, cnd=ndimage, m_gpu=mask, gpu_results=results, _MAX_DT=48))
        return results[0]
    return scope["_pred_dt_marker"], encode


class ReachedOutput(Exception):
    pass


def stop():
    raise ReachedOutput()


def check(root, mode, layout, output, old_marker, stale):
    bundle = root / layout
    dest = bundle / output
    src = str(root / "input")
    args = ["predict3d", "--input", src, "--base-ref", src, "--base-scale", "1",
            "--pred-dt", src, "--output", str(dest), "--output-format", layout,
            "--unet-checkpoint", str(root / "stub.pt"), "--tile-size", "16", "--overlap", "0",
            "--border", "0", "--cos-scaledown", "1", "--scaledown", "1", "--device", "cpu",
            "--ome-chunk", "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]

    def seed(**kw):
        assert kw["use_gpu"] and kw["scaledown"] == 1
        kw["output_level_arr"][:] = stale

    # Only seed the fixture with the old transform. Real CLI writers and packers.
    with patch.object(prep, "_pred_dt_marker", old_marker), \
         patch.object(prep, "_compute_pred_dt_slab", side_effect=seed) as slab, \
         patch.object(prep, "run_preprocess_3d", wraps=prep.run_preprocess_3d) as run:
        assert prep.cli_main(args) == 0
        slab.assert_called_once()
    validate_portable_bundle(bundle)
    vol = LasagnaVolume.load(dest)
    group, idx = vol.channel_group("pred_dt")
    stored = open_zarr(vol.base_directory / group.zarr_path, threads=1)[:]
    np.testing.assert_array_equal(stored[idx] if stored.ndim == 4 else stored, stale)
    original = snapshot(bundle)
    kw = dict(run.call_args.kwargs, input_level=None, on_output_start=stop)
    try:
        prep.run_preprocess_3d(**kw)
    except ReachedOutput:
        verdict = "accepted"
    except prep._PredDTIncompatible as exc:
        assert "incompatible pred_dt" in str(exc)
        verdict = "rejected"
    assert verdict == ("accepted" if mode == "before" else "rejected")
    if mode == "after":
        # The fixed CLI should propagate incompatibility without overwriting provenance.
        try:
            prep.cli_main(args)
        except prep._PredDTIncompatible:
            pass
        else:
            raise AssertionError("CLI accepted an old GPU encoding")
    assert snapshot(bundle) == original
    validate_portable_bundle(bundle)
    print("RESULT", mode, layout, verdict, "unchanged", len(original))


def main(root, mode, prior):
    assert mode in ("before", "after")
    print("SOURCE", mode, hashlib.sha256(Path(prep.__file__).read_bytes()).hexdigest())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu_pause.gpu_pause_context = lambda: None
    prep.LasagnaCosPredict3DAdapter.load_model = lambda *a, **kw: lambda tile: tile.expand(-1, 8, -1, -1, -1)
    data = read_crop(root)
    source = ZarrWriter.create(root / "input", shape=data.shape, chunks=(8,)*3,
                               dtype="uint8", compressor=None, skip_empty=False)
    source[:] = data
    torch.save({}, root / "stub.pt")
    old_marker, encode_old = prior_builder(prior)
    mask = (data > 0).astype(np.uint8)
    stale = encode_old(mask)
    corrected = encode_pred_dt(mask, ndimage.distance_transform_edt, np)
    assert np.array_equal(stale[mask > 0], corrected[mask > 0])
    changed = int(np.count_nonzero(stale != corrected))
    assert changed
    print("CODES", mode, changed, "of", mask.size, "differ under SciPy")
    with patch.object(prep, "_pred_dt_gpu", return_value=True):
        check(root, mode, "compact", "volume.zarr", old_marker, stale)
        check(root, mode, "legacy", "volume.lasagna.json", old_marker, stale)
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
