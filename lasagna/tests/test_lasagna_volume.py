import json

import pytest

from lasagna.lasagna_volume import LasagnaVolume


@pytest.mark.parametrize("channels", ["nx", {"nx": 0}, None, 1, [], [""], ["nx", False]])
def test_sidecar_rejects_invalid_channel_lists(tmp_path, channels):
    path = tmp_path / "vol.lasagna.json"
    group = {"zarr": "surface.zarr", "scaledown": 0, "channels": channels}
    path.write_text(json.dumps({"version": 2, "groups": {"surface": group}}))

    with pytest.raises(ValueError, match="surface.*channels"):
        LasagnaVolume.load(path)


@pytest.mark.parametrize("groups, message", [
    ([], "groups"),
    ({"surface": None}, "surface.*object"),
    ({"surface": {}}, "surface.*channels"),
])
def test_sidecar_rejects_malformed_groups(tmp_path, groups, message):
    path = tmp_path / "vol.lasagna.json"
    path.write_text(json.dumps({"groups": groups}))

    with pytest.raises(ValueError, match=message):
        LasagnaVolume.load(path)


@pytest.mark.parametrize("version", [1, 2])
def test_sidecar_preserves_legacy_channel_order(tmp_path, version):
    path = tmp_path / "vol.lasagna.json"
    group = {"zarr": "surface.zarr", "scaledown": 0, "channels": ["ny", "nx"]}
    path.write_text(json.dumps({"version": version, "groups": {"surface": group}}))

    volume = LasagnaVolume.load(path)
    assert volume.channel_group("nx") == (volume.groups["surface"], 1)
    volume.save()
    assert json.loads(path.read_text())["groups"]["surface"] == group


@pytest.mark.parametrize("scaledown", [False, True, 0.9, -0.1, -1, 31, None, "1.5", [], float("inf")])
def test_sidecar_rejects_invalid_scaledown(tmp_path, scaledown):
    path = tmp_path / "vol.lasagna.json"
    group = {"zarr": "surface.zarr", "scaledown": scaledown, "channels": ["nx"]}
    path.write_text(json.dumps({"groups": {"surface": group}}))

    with pytest.raises(ValueError, match="surface.*scaledown"):
        LasagnaVolume.load(path)


@pytest.mark.parametrize("scaledown, level", [(0, 0), (30, 30), ("1", 1), (2.0, 2)])
def test_sidecar_preserves_exact_levels(tmp_path, scaledown, level):
    path = tmp_path / "vol.lasagna.json"
    group = {"zarr": "surface.zarr", "scaledown": scaledown, "channels": ["nx"]}
    path.write_text(json.dumps({"version": 2, "groups": {"surface": group}}))

    volume = LasagnaVolume.load(path)
    assert volume.groups["surface"].sd_fac == 1 << level
    volume.save()
    stored = json.loads(path.read_text())["groups"]["surface"]["scaledown"]
    assert type(stored) is int and stored == level


@pytest.mark.parametrize("location", [
    {}, {"zarr": ""}, {"zarr": None}, {"zarr": 1}, {"zarr": False}, {"zarr": []}, {"zarr": {}},
])
def test_sidecar_rejects_invalid_zarr_paths(tmp_path, location):
    path = tmp_path / "vol.lasagna.json"
    group = {"scaledown": 0, "channels": ["nx"], **location}
    path.write_text(json.dumps({"groups": {"surface": group}}))

    with pytest.raises(ValueError, match="surface.*zarr"):
        LasagnaVolume.load(path)


@pytest.mark.parametrize("zarr", ["1", "surface data.zarr/0", "/data/surface.zarr/0"])
def test_sidecar_preserves_zarr_paths(tmp_path, zarr):
    path = tmp_path / "vol.lasagna.json"
    group = {"zarr": zarr, "scaledown": 0, "channels": ["nx"]}
    path.write_text(json.dumps({"groups": {"surface": group}}))

    volume = LasagnaVolume.load(path)
    assert volume.groups["surface"].zarr_path == zarr
    volume.save()
    assert json.loads(path.read_text())["groups"]["surface"] == group
