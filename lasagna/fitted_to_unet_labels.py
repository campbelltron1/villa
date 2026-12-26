"""Convert fitted.zarr (normal, winding, validity, density) to UNet training labels.

Each TIF has one page per Z slice, with direction samples last:
  cos.tif       (Z, Y, X) float32  — cosine-encoded winding position
  grad_mag.tif  (Z, Y, X) float32  — sheet density
  dir_z.tif     (Z, Y, X, 2) float32  — direction encoding in XY plane
  dir_y.tif     (Z, Y, X, 2) float32  — direction encoding in XZ plane
  dir_x.tif     (Z, Y, X, 2) float32  — direction encoding in YZ plane
  validity.tif  (Z, Y, X) float32  — binary validity mask

Keep lasagna_fit.sha256 with the TIFFs when copying a new export. Batch resume
compares it with the completed fit, so a same-shape refit with changed fields
requires a fresh export. Older pairs without either digest and labels archived
without their fit still use the layout checks.

Usage:
  python fitted_to_unet_labels.py \\
      --input fitted.zarr \\
      --output-dir unet_labels
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import struct

import numpy as np
from vc_reader import images
from vc_reader.reader import ZarrGroup, open_group

_INCOMPLETE = ".unet_labels.incomplete"
_FIT_RECORD = "lasagna_fit.sha256"


def _encode_dir(gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Double-angle direction encoding from 2D gradient vector.

    Returns (dir0, dir1) each in [0, 1].
    """
    eps = 1e-8
    r2 = gx * gx + gy * gy + eps
    cos2t = (gx * gx - gy * gy) / r2
    sin2t = 2.0 * gx * gy / r2
    dir0 = 0.5 + 0.5 * cos2t
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    dir1 = 0.5 + 0.5 * (cos2t - sin2t) * inv_sqrt2
    return dir0.astype(np.float32), dir1.astype(np.float32)


def _open_fit(input_path: str | Path, label_shape: tuple[int, int, int] | None = None) -> ZarrGroup:
    """Validate the grid from metadata before NumPy can broadcast mismatched fields."""
    root = open_group(input_path)
    if root.attrs.get("lasagna_fit_incomplete"):
        raise ValueError(f"{input_path}: incomplete fit, rerun lasagna_fit_data.py before exporting labels")
    shape = root.array("winding").shape
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError(f"{input_path}: winding must be a nonempty ZYX volume, got {shape}")
    if label_shape is not None and label_shape != shape:
        raise ValueError(f"{input_path}: label shape {label_shape} does not match winding {shape}")
    for name, expected in (("normal", (3, *shape)), ("validity", shape), ("density", shape)):
        actual = root.array(name).shape
        if actual != expected:
            raise ValueError(f"{input_path}: {name} shape {actual}, expected {expected} for winding {shape}")
    return root


def _fit_record(root: ZarrGroup) -> bytes | None:
    if "lasagna_fit_sha256" not in root.attrs:
        return None
    digest = root.attrs["lasagna_fit_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid lasagna_fit_sha256 in fitted volume")
    return (digest + "\n").encode("ascii")


def convert(input_path: str, output_dir: str) -> None:
    print(f"[fitted_to_unet_labels] reading {input_path}", flush=True)
    root = _open_fit(input_path)
    expected_record = _fit_record(root)
    out = Path(output_dir)
    record = out / _FIT_RECORD
    if record.is_symlink() or (record.exists() and not record.is_file()):
        raise ValueError(f"{record}: expected a regular file")
    out.mkdir(parents=True, exist_ok=True)

    normal = np.array(root["normal"])      # (3, Z, Y, X) float32
    winding = np.array(root["winding"])    # (Z, Y, X) float32
    validity = np.array(root["validity"])  # (Z, Y, X) float32
    density = np.array(root["density"])    # (Z, Y, X) float32

    nx, ny, nz = normal[0], normal[1], normal[2]
    Z, Y, X = winding.shape
    print(f"[fitted_to_unet_labels] volume shape: Z={Z} Y={Y} X={X}", flush=True)

    # cos: cosine-encoded winding position
    # 1 on sheet (integer winding), 0 between sheets
    cos_label = (0.5 + 0.5 * np.cos(2.0 * np.pi * winding)).astype(np.float32)
    cos_label *= validity

    # grad_mag: sheet density (directly from fit-data)
    grad_mag_label = (density * validity).astype(np.float32)

    def write(name: str, data: np.ndarray) -> None:
        # Without explicit pages, vc_reader treats scalar widths up to 4 as channels.
        images.write_tiff(str(out / name), data, compression="lzw", pages=True)
        print(f"[fitted_to_unet_labels] wrote {name} {data.shape}", flush=True)

    # Each TIFF is atomic, but an overwrite can leave the previous validity.tif
    # beside new labels of the same shape. Keep this flag across failed retries.
    pending = out / _INCOMPLETE
    pending.mkdir(exist_ok=True)
    if pending.is_symlink() or any(pending.iterdir()):
        raise ValueError(f"{pending}: expected an empty marker directory")

    # A partial export must never carry a matching record. Legacy fits have none.
    record.unlink(missing_ok=True)
    write("cos.tif", cos_label)
    write("grad_mag.tif", grad_mag_label)
    write("dir_z.tif", np.stack(_encode_dir(nx, ny), axis=-1))
    write("dir_y.tif", np.stack(_encode_dir(nx, nz), axis=-1))
    write("dir_x.tif", np.stack(_encode_dir(ny, nz), axis=-1))
    # run_batch.sh uses this file as the completion marker.
    write("validity.tif", validity.astype(np.float32))
    if expected_record is not None:
        with record.open("xb") as stream:
            stream.write(expected_record)
    pending.rmdir()

    print(f"[fitted_to_unet_labels] done: {out}", flush=True)


def _label_layout(path: Path) -> tuple[str, tuple[int, int, int]]:
    """Read the storage format and ZYX shape without decoding pixel data."""
    import tifffile

    direction = path.name.startswith("dir_")
    if not path.is_file():
        raise ValueError("missing label file")
    with tifffile.TiffFile(path) as tif:
        if len(tif.series) != 1 or tif.series[0].dtype != np.float32:
            raise ValueError("expected a single float32 stack")
        series = tif.series[0]
        if series.size != sum(page.size for page in tif.pages):
            raise ValueError("TIFF pages do not cover the recorded shape")
        size = tif.filehandle.size
        for page in tif.pages:
            for offset, count in zip(page.dataoffsets, page.databytecounts, strict=True):
                if offset <= 0 or count <= 0 or offset + count > size:
                    raise ValueError("missing or truncated TIFF data")

        # The original tifffile exporter recorded ZYX and Z2YX in shaped metadata.
        if series.kind == "shaped":
            shape = series.shape
            if direction:
                if len(shape) != 4 or shape[1] != 2:
                    raise ValueError("expected a Z2YX direction stack")
                shape = (shape[0], *shape[2:])
            if len(shape) != 3:
                raise ValueError("expected a ZYX stack")
            return "shaped", shape

        # Series shape alone confuses a single YXS image with a ZYX volume.
        first = tif.pages[0]
        y, x = first.imagelength, first.imagewidth
        samples = 2 if direction else 1
        for page in tif.pages:
            if (page.imagelength, page.imagewidth, page.samplesperpixel) != (y, x, samples):
                raise ValueError(f"expected {samples} sample(s) per pixel on every {y}x{x} page")
        return "pages", (len(tif.pages), y, x)


def check_labels(input_path: Path, output_dir: Path) -> None:
    """Check all six labels before skipping a sample, even if the fit was archived."""
    pending = output_dir / _INCOMPLETE
    if pending.exists() or pending.is_symlink():
        raise ValueError(f"{pending}: incomplete export, rerun fitted_to_unet_labels.py")
    expected = None
    for name in ("validity", "cos", "grad_mag", "dir_z", "dir_y", "dir_x"):
        path = output_dir / f"{name}.tif"
        try:
            layout = _label_layout(path)
        except (OSError, ValueError, IndexError, struct.error) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if expected is None:
            expected = layout
        elif layout != expected:
            raise ValueError(f"{path}: got {layout}, expected {expected} to match validity.tif")

    if input_path.exists() or input_path.is_symlink():
        expected_record = _fit_record(_open_fit(input_path, expected[1]))
        record = output_dir / _FIT_RECORD
        if expected_record is None and not record.exists() and not record.is_symlink():
            return  # Legacy pair.
        if (expected_record is None or record.is_symlink() or not record.is_file()
                or record.stat().st_size != len(expected_record) or record.read_bytes() != expected_record):
            raise ValueError(f"{record}: labels do not match {input_path}, rerun fitted_to_unet_labels.py")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert fitted.zarr to UNet training label TIFs")
    p.add_argument("--input", required=True, help="Path to fitted.zarr")
    p.add_argument("--output-dir", required=True,
                   help="Output directory for label TIFs")
    p.add_argument("--check-only", action="store_true",
                   help="Check export completion and TIFF headers. Compare with the local fit if present.")
    args = p.parse_args()
    if args.check_only:
        try:
            check_labels(Path(args.input), Path(args.output_dir))
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
            p.exit(1, f"Cannot verify labels in {args.output_dir}: {exc}\n")
    else:
        convert(args.input, args.output_dir)


if __name__ == "__main__":
    main()
