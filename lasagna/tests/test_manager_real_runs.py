"""Opt-in validation against existing artifacts; no inference or uploads.

LAS_MANAGER_TEST_FIBER_RUN, LAS_MANAGER_TEST_NORMAL_RUN, and
LAS_MANAGER_TEST_FIBERLET_RUN name completed manager run directories.
LAS_MANAGER_TEST_SNAPSHOT optionally supplies the Fiber run's exact checkpoint.
Only the test's temporary directory is written; large Zarr payloads are not copied.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import pytest

from lasagna.manager.config import ManagerConfig
from lasagna.manager.fiberlets import resolve_fiberlet_inputs
from lasagna.manager.open_data import resolve_model_id, validate_inference
from lasagna.manager.snapshots import import_snapshot, index_snapshots


def _run_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"set {name} to validate existing artifacts")
    path = Path(value).resolve()
    assert (path / "metadata.json").is_file(), path
    return path


def _prediction_provenance(run: Path) -> dict:
    record = json.loads((run / "metadata.json").read_text())
    # Older manager runs use the same default as resolve_fiberlet_inputs.
    path = record.get("artifacts", {}).get("provenance", "artifacts/inference.json")
    return json.loads((run / path).read_text())


def test_existing_fiber_and_normal_inputs(tmp_path: Path) -> None:
    fiber_path = _run_path("LAS_MANAGER_TEST_FIBER_RUN")
    normal_path = _run_path("LAS_MANAGER_TEST_NORMAL_RUN")
    assert fiber_path.parent == normal_path.parent
    roots = tuple(filter(None, os.environ.get("LAS_MANAGER_TEST_SNAPSHOT_DIRS", "").split(os.pathsep)))
    config = ManagerConfig(
        output_dir=str(fiber_path.parent), cache_dir=str(tmp_path), snapshot_dirs=roots,
        model_dir=str(tmp_path / "models"),
    )
    # Only unresolved inputs need a local checkpoint to obtain an Atlas ID.
    snapshots = None
    for run in (fiber_path, normal_path):
        model = _prediction_provenance(run)["model"]
        if model.get("atlas_model_id") or not model.get("model_identifier"):
            continue
        if snapshots is None:
            snapshots = index_snapshots(config, write_cache=False)
        digest = model["sha256"].lower()
        snapshot = next((item for item in snapshots if item.sha256 == digest), None)
        if snapshot is None:
            raise ValueError(f"No matching checkpoint for {run.name} in LAS_MANAGER_TEST_SNAPSHOT_DIRS")
        import_snapshot(config, snapshot.path, run=model["run"],
                        model_identifier=model["model_identifier"])
    fiber, normal = resolve_fiberlet_inputs(config, fiber_path.name, normal_path.name)
    assert fiber["source"]["sample_id"] == normal["source"]["sample_id"]
    assert fiber["source"]["volume_id"] == normal["source"]["volume_id"]
    assert fiber["manifest_sha256"] and normal["manifest_sha256"]
    assert fiber["model"]["atlas_model_id"] and normal["model"]["atlas_model_id"]


def test_existing_fiberlet_bundle_has_bounded_publication_plan(tmp_path: Path) -> None:
    run = _run_path("LAS_MANAGER_TEST_FIBERLET_RUN")
    config = ManagerConfig(
        output_dir=str(run.parent), cache_dir=str(tmp_path),
        upload_staging_s3="s3://test-only/not-uploaded",
    )
    record = json.loads((run / "metadata.json").read_text())
    metadata = (run / record["artifacts"]["dataset"] / ".zattrs").read_bytes()
    attrs = json.loads(metadata)
    if attrs.get("format_version") == 2:
        # A bad license or a mismatched run UUID must not pass as format rejection.
        assert attrs["vc_format"] == "fiberlet_dataset"
        # Format 2 construction datasets omit the state or mark it partial.
        assert attrs.get("build_state", "partial") == "partial"
        with pytest.raises(ValueError, match="not a complete self-contained Fiberlet dataset"):
            validate_inference(config, run.name)
        # The format check runs before the publication metadata checksum.
        provenance = json.loads((run / record["artifacts"]["provenance"]).read_text())
        (entry,) = (item for item in provenance["artifacts"] if item.get("kind") == "fiberlet-zarr")
        if "metadata_sha256" in entry:
            assert entry["metadata_sha256"].lower() == hashlib.sha256(metadata).hexdigest()
        return
    assert attrs.get("format_version") == 3
    plan = validate_inference(config, run.name)
    assert plan.files is None  # No materialized payload inventory.
    assert plan.model_id is None  # Derived artifact, not a new model.
    assert plan.provenance["fiberlet_dataset"]["format_version"] == 3


def test_existing_checkpoint_import_preserves_publication_identity(tmp_path: Path) -> None:
    run = _run_path("LAS_MANAGER_TEST_FIBER_RUN")
    checkpoint = os.environ.get("LAS_MANAGER_TEST_SNAPSHOT")
    if not checkpoint:
        pytest.skip("set LAS_MANAGER_TEST_SNAPSHOT to test checkpoint import")
    provenance = _prediction_provenance(run)
    config = ManagerConfig(model_dir=str(tmp_path / "models"), cache_dir=str(tmp_path / "cache"))
    model = provenance["model"]
    imported = import_snapshot(
        config, checkpoint, run=model["run"], model_identifier=model["model_identifier"],
    )
    assert imported.sha256 == model["sha256"].lower()
    assert imported.model_identifier == model["model_identifier"]
    model_id = resolve_model_id(config, provenance)
    assert model_id.endswith("-lasagna")

    # Indexing a second, byte-identical source copy must not create an ambiguity.
    with_source = replace(config, snapshot_dirs=(str(Path(checkpoint).parent),))
    copies = [item for item in index_snapshots(with_source) if item.selector == imported.selector]
    assert copies == [imported]
    assert resolve_model_id(with_source, provenance) == model_id
