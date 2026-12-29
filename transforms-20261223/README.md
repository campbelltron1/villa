# Transforms from the Dec 23 volumes to the original volumes

One `transform.json` for each of the ten scrolls that has both a `20261223…-vctomo-pag1000-masked` volume and an original volume from the same scan. The layout and schema match `<scroll>/transforms/<new>-to-<old>-r1/fit/transform.json` in the open-data bucket: x, y, z order, level-0 voxels, `p_original = M @ [p_new, 1]`.

| scroll | new volume | original volume | z scale | z offset | points | median error | 95% | max | median error with no transform |
|---|---|---|---|---|---|---|---|---|---|
| PHerc1447 | `20261223155235` | `20250521151220` | 0.99666 | +76.8 | 24 | 0.82 | 1.50 | 1.63 | 39.5 |
| PHerc0257 | `20261223202814` | `20250821151750` | 0.99720 | +1.9 | 26 | 0.41 | 0.70 | 0.81 | 26.1 |
| PHerc1203 | `20261223201356` | `20250820131727` | 0.99736 | +1.9 | 38 | 0.39 | 1.07 | 1.32 | 24.4 |
| PHerc0125 | `20261223220532` | `20250821151825` | 0.99724 | +1.8 | 31 | 0.53 | 1.52 | 1.65 | 25.1 |
| PHerc0191 | `20261223220531` | `20250821151635` | 0.99731 | -0.2 | 32 | 0.41 | 1.33 | 2.67 | 29.8 |
| PHerc0211 | `20261223201402` | `20250821151803` | 0.99716 | +2.0 | 31 | 0.53 | 1.87 | 4.57 | 31.0 |
| PHerc0268 | `20261223214137` | `20251110183117` | 0.99683 | +44.0 | 39 | 0.80 | 1.27 | 1.33 | 21.3 |
| PHerc0358 | `20261223203033` | `20250821151737` | 0.99733 | +37.1 | 32 | 0.62 | 1.99 | 2.65 | 18.0 |
| PHerc0813 | `20261223203449` | `20250821151723` | 0.99731 | +2.4 | 33 | 0.21 | 0.60 | 1.01 | 24.8 |
| PHerc1218 | `20261223210333` | `20250521120456` | 0.99665 | +75.7 | 22 | 0.61 | 1.78 | 2.07 | 33.7 |

Errors are in voxels. They come from fitting on every other height and testing on the heights left out (12 to 20 points per scroll). The published matrix then uses all heights. "z scale" is the third diagonal term of the matrix.

Limits:

- 22 to 39 matched blocks per scroll. That is enough for a 12-number affine, but it is sparse.
- Matched points cover roughly 12% to 94% of the original height (88% for PHerc0257 and PHerc0268). Outside that range the matrix is extrapolated.
- The largest single test error is 4.6 voxels (PHerc0211).

## Side by side

![The same place in the original and Dec 23 volumes of four scrolls](dec23-transform-panels.png)

Left: original volume. Middle: Dec 23 volume at the same voxel index. Right: Dec 23 volume through the transform. For each scroll the spot is the test point whose miss is closest to that scroll's median. The correlation with the original picture is 0.01 to 0.05 at the same index and 0.91 to 0.98 through the transform. `scripts/panel.py PHerc1447 PHerc0257 PHerc0211 PHerc1218` reads the blocks and `scripts/draw.py` draws the picture.

## Check against a published transform

The bucket already has a transform for PHerc0125 from the Dec 2 reconstruction of the same scan (`20261202110721-to-20250821151825-r1`, 6,661 points). After measuring the small shift between the Dec 2 and Dec 23 volumes (0.4 voxel in x, 0.5 in y, 0.0 in z, 12 blocks), our PHerc0125 matrix and that one agree to 0.20 voxel (median) and 0.60 (largest) at our 31 points. The other nine scrolls have no published transform to compare with.

## Files

- `scripts/zfit.py`: first pass, height only. Its output is `scripts/zfit.json`.
- `scripts/wide.py`: the measurement, 16 heights x 4 positions of 128³ blocks. Its output, with every matched point, is `scripts/tf/wide.json`.
- `scripts/make.py`: writes the transform files with villa's own `transform_io.py` and reads them back.
- `scripts/check_0125.py`: compares PHerc0125 with the transform already in the bucket.
- `scripts/shard.py`: reads single blocks of the public `.vcd3d.zarr` volumes over HTTP.

Needs `numpy`, `scipy`, `vc_delta3d` and, for `make.py`, `jsonschema`.
