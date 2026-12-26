"""Convert fitted.zarr (normal, winding, validity, density) to UNet training labels.

Each TIF has one page per Z slice, with direction samples last:
  cos.tif       (Z, Y, X) float32  — cosine-encoded winding position
  grad_mag.tif  (Z, Y, X) float32  — sheet density
  dir_z.tif     (Z, Y, X, 2) float32  — direction encoding in XY plane
  dir_y.tif     (Z, Y, X, 2) float32  — direction encoding in XZ plane
  dir_x.tif     (Z, Y, X, 2) float32  — direction encoding in YZ plane
  validity.tif  (Z, Y, X) float32  — binary validity mask

Usage:
  python fitted_to_unet_labels.py \\
      --input fitted.zarr \\
      --output-dir unet_labels
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from vc_reader import images
from vc_reader.reader import open_group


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


def convert(input_path: str, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[fitted_to_unet_labels] reading {input_path}", flush=True)
    root = open_group(input_path)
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

    write("cos.tif", cos_label)
    write("grad_mag.tif", grad_mag_label)
    write("dir_z.tif", np.stack(_encode_dir(nx, ny), axis=-1))
    write("dir_y.tif", np.stack(_encode_dir(nx, nz), axis=-1))
    write("dir_x.tif", np.stack(_encode_dir(ny, nz), axis=-1))
    # run_batch.sh uses this file as the completion marker.
    write("validity.tif", validity.astype(np.float32))

    print(f"[fitted_to_unet_labels] done: {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert fitted.zarr to UNet training label TIFs")
    p.add_argument("--input", required=True, help="Path to fitted.zarr")
    p.add_argument("--output-dir", required=True,
                   help="Output directory for label TIFs")
    args = p.parse_args()
    convert(args.input, args.output_dir)


if __name__ == "__main__":
    main()
