"""
Versioned model registry.

Weights live on disk under models/registry/<role>/<version>/model.pt and
are tracked in the ``models`` table. Exactly one version per role is
active at a time; batches record which versions they ran with.
"""

import shutil
from pathlib import Path

from . import db
from .config import (
    BADSCAN_BASE_WEIGHTS,
    PAGETYPE_SEED_WEIGHTS,
    PROJECT_ROOT,
    REGISTRY_DIR,
)


def version_dir(role: str, version: str) -> Path:
    return REGISTRY_DIR / role / version


def store_weights(role: str, version: str, weights_src: Path) -> Path:
    """Copy a weights file into the registry layout and return the new path."""
    dest_dir = version_dir(role, version)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "model.pt"
    shutil.copy2(weights_src, dest)
    return dest


def register_version(role: str, weights_src: Path, base_model: str = "",
                     metrics: dict | None = None, notes: str = "",
                     activate: bool = True) -> dict:
    """Copy weights into the registry and record the new version in the DB."""
    version = db.next_model_version(role)
    dest = store_weights(role, version, weights_src)
    model_id = db.register_model(
        role, version, str(dest), base_model=base_model,
        metrics=metrics, notes=notes, activate=activate,
    )
    return db.get_model(model_id)


def _seed_from_hub(role: str) -> bool:
    """Register the shared starter model for *role*; False when unavailable."""
    from . import hub
    got = hub.fetch_starter(role)
    if got is None:
        return False
    path, entry = got
    metrics = dict(entry.get("metrics") or {})
    metrics["starter"] = {"repo": hub.HF_REPO_ID, "file": entry["file"],
                          "source_version": entry.get("source_version", "")}
    record = register_version(
        role, path, base_model=f"starter ({entry.get('source_version', 'shared')})",
        metrics=metrics,
        notes=f"Starter model downloaded from huggingface.co/{hub.HF_REPO_ID}. "
              "Retrain from feedback to adapt it to your scans.",
    )
    print(f"[registry] {record['version']} seeded from the shared starter model")
    return True


def _restore_missing_starters() -> None:
    """Re-download a starter whose weights file has gone missing on disk."""
    import json

    from . import hub
    for record in db.list_models():
        if Path(record["path"]).exists():
            continue
        try:
            starter = json.loads(record["metrics"] or "{}").get("starter")
        except ValueError:
            starter = None
        if not starter:
            continue
        got = hub.fetch_starter(record["role"])
        if got and got[1].get("source_version") == starter.get("source_version"):
            store_weights(record["role"], record["version"], got[0])
            print(f"[registry] restored {record['version']} from the shared starter model")


def seed_registry() -> None:
    """
    Ensure each role has at least one registered version.

    A role with no versions is seeded with the shared starter model from
    HuggingFace (see src/hub.py), so a new install starts with models that
    already work. When that cannot be reached, it falls back to:

    - badscan: the yolo26 nano classification base weights. Untrained on
      the QC task, so the pipeline reports 'unknown' until the first
      feedback retrain produces a real binary model.
    - pagetype: a local yolo11n.pt if one is present (a stock COCO
      detector — also 'unknown' until a page-type model is trained).
    """
    try:
        _restore_missing_starters()
    except Exception as e:
        print(f"[registry] could not check starter models: {e}")

    if not db.list_models("badscan") and not _seed_from_hub("badscan"):
        base = PROJECT_ROOT / BADSCAN_BASE_WEIGHTS
        if base.exists():
            register_version(
                "badscan", base, base_model=BADSCAN_BASE_WEIGHTS,
                notes="Seed: untrained yolo26n-cls base weights. "
                      "Retrain from feedback to produce the first real "
                      "bad_scan/no_bad_scan classifier.",
            )

    if not db.list_models("pagetype") and not _seed_from_hub("pagetype"):
        if PAGETYPE_SEED_WEIGHTS.exists():
            register_version(
                "pagetype", PAGETYPE_SEED_WEIGHTS,
                base_model=PAGETYPE_SEED_WEIGHTS.name,
                notes="Seed: copied from gemini-yolo/yolo11n.pt. NOTE: these "
                      "are stock COCO detection weights, not a page-type "
                      "classifier — train a pagetype model to enable page "
                      "classification.",
            )
