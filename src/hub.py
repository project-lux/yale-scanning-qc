"""
HuggingFace Hub integration.

Two directions:

  Starter models (download) — a fresh install has no trained models. The
      shared, public repo ``HF_REPO_ID`` carries one starter model per role
      under ``starter/``; :func:`fetch_starter` downloads it so the registry
      can be seeded with a model that already works.

  Your own models (upload) — each role can be linked to a HuggingFace repo
      in Settings. :func:`push_model` saves a registered version there, so
      models improved by local feedback are kept (and shareable) off the
      machine.

The access token is never stored by this app's database. It is taken from
``HF_TOKEN`` or from the machine's standard HuggingFace login, which
:func:`login` writes exactly as ``hf auth login`` would.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

from . import db
from .config import HF_REPO_ID, MODEL_ROLES

STARTER_DIR = "starter"
STARTER_MANIFEST = f"{STARTER_DIR}/manifest.json"
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

ROLE_TITLES = {"badscan": "Bad-scan classifier", "pagetype": "Page-type model"}


class HubError(RuntimeError):
    pass


def _api():
    from huggingface_hub import HfApi
    return HfApi()


def _short(e: Exception) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:240]


# ---------------------------------------------------------------------------
# Starter models
# ---------------------------------------------------------------------------

def starter_manifest() -> dict:
    """The starter manifest from the shared repo ({} when unreachable)."""
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(HF_REPO_ID, STARTER_MANIFEST, etag_timeout=10)
        return json.loads(Path(path).read_text())
    except Exception as e:
        print(f"[hub] starter manifest unavailable ({_short(e)})")
        return {}


def fetch_starter(role: str) -> tuple[Path, dict] | None:
    """
    Download the starter model for *role* from the shared repo.

    Returns (local weights path, manifest entry), or None when the repo has
    no starter for the role or cannot be reached — callers then fall back to
    untrained base weights. The repo is public, so no login is needed.
    """
    from huggingface_hub import hf_hub_download
    entry = (starter_manifest().get("models") or {}).get(role)
    if not entry or not entry.get("file"):
        return None
    try:
        print(f"[hub] downloading starter {role} model from {HF_REPO_ID} …")
        path = Path(hf_hub_download(HF_REPO_ID, entry["file"], etag_timeout=10))
    except Exception as e:
        print(f"[hub] starter {role} model unavailable ({_short(e)})")
        return None
    want = entry.get("sha256")
    if want and _sha256(path) != want:
        print(f"[hub] starter {role} model failed its checksum — ignoring it")
        return None
    return path, entry


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Account
# ---------------------------------------------------------------------------

_who_cache: dict = {"t": -1e9, "val": None}


def account(refresh: bool = False) -> dict:
    """Who the machine is logged in to HuggingFace as (cached briefly)."""
    now = time.monotonic()
    if not refresh and _who_cache["val"] is not None and now - _who_cache["t"] < 120:
        return _who_cache["val"]
    from huggingface_hub import get_token
    val: dict = {"connected": False, "source": "env" if os.environ.get("HF_TOKEN") else "login"}
    if get_token():
        try:
            w = _api().whoami()
            val.update(connected=True, user=w.get("name"),
                       orgs=sorted(o["name"] for o in w.get("orgs") or []))
        except Exception as e:
            val["error"] = _short(e)
    _who_cache.update(t=now, val=val)
    return val


def login(token: str) -> dict:
    """Validate *token* and store it as this machine's HuggingFace login."""
    token = (token or "").strip()
    if not token:
        raise HubError("Paste a HuggingFace access token")
    from huggingface_hub import HfApi
    try:
        HfApi(token=token).whoami()
    except Exception:
        raise HubError("HuggingFace did not accept that token")
    import huggingface_hub
    huggingface_hub.login(token=token, add_to_git_credential=False)
    return account(refresh=True)


def logout() -> dict:
    import huggingface_hub
    try:
        huggingface_hub.logout()
    except Exception:
        pass
    return account(refresh=True)


def linked_repo(role: str) -> str:
    return (db.get_setting(f"hf_repo_{role}") or "").strip()


def valid_repo(repo_id: str) -> bool:
    return bool(_REPO_RE.match(repo_id or ""))


def status(refresh: bool = False) -> dict:
    s = db.get_settings()
    return {
        "account": account(refresh=refresh),
        "repos": {r: (s.get(f"hf_repo_{r}") or "").strip() for r in MODEL_ROLES},
        "private": s.get("hf_private", "1") == "1",
        "auto_push": s.get("hf_auto_push", "0") == "1",
        "starter_repo": HF_REPO_ID,
    }


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

def _model_meta(record: dict) -> dict:
    """Public description of a registered version (no local paths)."""
    try:
        metrics = json.loads(record.get("metrics") or "{}")
    except ValueError:
        metrics = {}
    keep = {k: metrics[k] for k in ("top1_accuracy", "epochs", "dataset_version", "kind",
                                    "detector_classes", "class_map", "min_conf")
            if k in metrics}
    ds = metrics.get("dataset") or {}
    if ds.get("counts"):
        keep["dataset_counts"] = ds["counts"]
    meta = {"role": record["role"], "version": record["version"],
            "created_at": record["created_at"], "metrics": keep}
    base = record.get("base_model") or ""
    if base and "/" not in base:      # a name, never a local path
        meta["base_model"] = base
    try:
        from ultralytics import YOLO
        m = YOLO(record["path"])
        names = m.names
        meta["task"] = m.task
        meta["classes"] = list(names.values()) if isinstance(names, dict) else list(names)
    except Exception:
        pass
    return meta


def _card(repo_id: str, meta: dict) -> str:
    role = meta["role"]
    acc = meta["metrics"].get("top1_accuracy")
    lines = [
        "---", "license: agpl-3.0", "library_name: ultralytics",
        "tags:", "- yolo", "- yale-scanning-qc", f"- {role}", "---", "",
        f"# {ROLE_TITLES.get(role, role)} — Yale Scanning QC", "",
        "Saved from the [Yale Scanning QC](https://github.com/project-lux/yale-scanning-qc) "
        "app, which retrains its models from reviewer feedback.", "",
        f"- **Current version:** `{meta['version']}` (`model.pt`)",
        f"- **Task:** {meta.get('task', 'unknown')}",
        f"- **Classes:** {', '.join(meta.get('classes') or []) or 'unknown'}",
    ]
    if isinstance(acc, (int, float)):
        lines.append(f"- **Top-1 accuracy (validation):** {acc * 100:.1f}%")
    lines += ["", "Each saved version is tagged with its version name; `model.json` "
              "describes the current one.", "",
              "```python", "from huggingface_hub import hf_hub_download",
              "from ultralytics import YOLO", "",
              f'model = YOLO(hf_hub_download("{repo_id}", "model.pt"))', "```", ""]
    return "\n".join(lines)


def push_model(model_id: int) -> dict:
    """
    Save a registered model version to the repo linked to its role.

    Uploads ``model.pt`` + ``model.json`` in one commit (a model card is
    added when the repo has none), tags the commit with the version name,
    and records where it went on the model row. Returns that record.
    """
    record = db.get_model(model_id)
    if record is None:
        raise HubError("Model not found")
    role = record["role"]
    repo_id = linked_repo(role)
    if not repo_id:
        raise HubError(f"No HuggingFace repository is linked for {role} models — "
                       "set one in Settings → HuggingFace")
    if not valid_repo(repo_id):
        raise HubError("The linked repository must look like owner/name")
    if not Path(record["path"]).exists():
        raise HubError("This version's weights file is missing on disk")
    if not account().get("connected"):
        raise HubError("Not signed in to HuggingFace — connect in Settings → HuggingFace")

    from huggingface_hub import CommitOperationAdd
    api = _api()
    private = db.get_setting("hf_private", "1") == "1"
    try:
        api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        meta = _model_meta(record)
        ops = [CommitOperationAdd("model.pt", record["path"]),
               CommitOperationAdd("model.json", json.dumps(meta, indent=2).encode())]
        if not api.file_exists(repo_id, "README.md"):
            ops.append(CommitOperationAdd("README.md", _card(repo_id, meta).encode()))
        commit = api.create_commit(repo_id, ops, commit_message=f"Save {record['version']}")
        try:
            api.create_tag(repo_id, tag=record["version"], revision=commit.oid, exist_ok=True)
        except Exception:
            pass    # the upload itself succeeded; a tag is a convenience
    except HubError:
        raise
    except Exception as e:
        raise HubError(f"Upload to {repo_id} failed: {_short(e)}")

    saved = {"repo": repo_id, "url": f"https://huggingface.co/{repo_id}",
             "commit": commit.oid, "pushed_at": db.utcnow()}
    db.update_model_metrics(model_id, {"hf": saved})
    print(f"[hub] saved {record['version']} to {repo_id}")
    return saved


def auto_push(record: dict) -> None:
    """Best-effort upload after a training run (never fails the run)."""
    if db.get_setting("hf_auto_push", "0") != "1" or not linked_repo(record["role"]):
        return
    try:
        push_model(record["id"])
    except Exception as e:
        print(f"[hub] could not save {record['version']} to HuggingFace: {e}")


# ---------------------------------------------------------------------------
# Maintainers: publish the starter models
# ---------------------------------------------------------------------------

_STARTER_CARD = """---
license: agpl-3.0
library_name: ultralytics
tags:
- yolo
- yale-scanning-qc
- digitization
- quality-control
---

# Yale Scanning QC — models

Models for the [Yale Scanning QC](https://github.com/project-lux/yale-scanning-qc)
app: quality control for digitization scans, with models in the loop.

## Starter models

The app downloads these automatically the first time it starts, so a new
install begins with working models instead of untrained weights. Every
reviewer verdict then becomes training data, and each install retrains its
own improved versions from there.

{table}

`starter/manifest.json` lists the files, classes and checksums the app reads.

## Earlier single-purpose models

`yolo26-focus.pt`, `yolo26-obstruction.pt`, `yolo26-orientation.pt` and
`yolo26-dust.pt` are from the first version of the project (one model per
defect type). The app no longer uses them; `uv run yale-qc download-models`
still fetches them.

## License

Trained with [Ultralytics](https://github.com/ultralytics/ultralytics); the
weights are released under AGPL-3.0.
"""


def publish_starters(model_ids: dict[str, int] | None = None) -> dict:
    """
    Publish the active (or given) model of each role as the shared starter.
    Needs write access to ``HF_REPO_ID``.
    """
    from huggingface_hub import CommitOperationAdd
    api = _api()
    manifest: dict = {"updated_at": db.utcnow(), "models": {}}
    ops, rows = [], []
    for role in MODEL_ROLES:
        record = (db.get_model(model_ids[role]) if model_ids and role in model_ids
                  else db.get_active_model(role))
        if record is None or not Path(record["path"]).exists():
            continue
        meta = _model_meta(record)
        if not meta.get("classes"):
            raise HubError(f"{record['version']} could not be loaded")
        file = f"{STARTER_DIR}/{role}/model.pt"
        entry = {"file": file, "source_version": record["version"],
                 "sha256": _sha256(Path(record["path"])),
                 "task": meta.get("task"), "classes": meta["classes"],
                 "metrics": meta["metrics"]}
        manifest["models"][role] = entry
        ops.append(CommitOperationAdd(file, record["path"]))
        rows.append(f"| `{file}` | {ROLE_TITLES.get(role, role)} | {meta.get('task')} | "
                    f"{', '.join(meta['classes'])} |")
    if not ops:
        raise HubError("No models to publish")
    table = "\n".join(["| File | Model | Task | Classes |", "| --- | --- | --- | --- |", *rows])
    ops.append(CommitOperationAdd(STARTER_MANIFEST, json.dumps(manifest, indent=2).encode()))
    ops.append(CommitOperationAdd("README.md", _STARTER_CARD.format(table=table).encode()))
    commit = api.create_commit(HF_REPO_ID, ops, commit_message="Publish starter models")
    return {"repo": HF_REPO_ID, "commit": commit.oid, "manifest": manifest}
