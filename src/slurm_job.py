"""
Yale Scanning QC — one training run, executed inside a Slurm job.

SELF-CONTAINED: imports nothing from the rest of this project. The app
copies this file into the job directory on the cluster next to:

    dataset/      ultralytics classification layout (train/ val/)
    base.pt       weights to fine-tune from
    params.json   {"epochs": .., "imgsz": .., ...}

and the batch script runs `python slurm_job.py <job_dir>`. Progress is
written to <job_dir>/status.json (atomically, so the app can `cat` it at any
moment) in the same shape the companion train server reports.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path


def _write_status(job_dir: Path, status: dict) -> None:
    tmp = job_dir / "status.json.tmp"
    tmp.write_text(json.dumps(status, default=str))
    os.replace(tmp, job_dir / "status.json")


def _epoch_snapshot(trainer) -> dict:
    """Per-epoch numbers; every field is probed defensively."""
    snap: dict = {"epoch": int(getattr(trainer, "epoch", 0)) + 1}
    try:
        tloss = getattr(trainer, "tloss", None)
        if tloss is not None:
            vals = tloss.tolist() if hasattr(tloss, "tolist") else list(tloss)
            if isinstance(vals, (int, float)):
                snap["train_loss"] = float(vals)
            elif vals:
                snap["train_loss"] = float(sum(float(v) for v in vals) / len(vals))
    except Exception:
        pass
    try:
        for k, v in (getattr(trainer, "metrics", None) or {}).items():
            if not isinstance(v, (int, float)):
                continue
            key = k.split("/")[-1]
            if key == "accuracy_top1":
                snap["top1"] = float(v)
            elif key == "accuracy_top5":
                snap["top5"] = float(v)
            elif key == "fitness":
                snap["fitness"] = float(v)
            elif "loss" in key:
                snap["val_loss"] = float(v)
    except Exception:
        pass
    try:
        lrs = getattr(trainer, "lr", None) or {}
        if lrs:
            snap["lr"] = float(next(iter(lrs.values())))
    except Exception:
        pass
    return snap


def main() -> int:
    job_dir = Path(sys.argv[1]).resolve()
    params = json.loads((job_dir / "params.json").read_text())
    epochs = int(params.get("epochs", 50))
    imgsz = int(params.get("imgsz", 640))
    started = time.time()
    history: list[dict] = []
    status: dict = {"status": "running", "epoch": 0, "epochs": epochs,
                    "history": [], "started_at": started,
                    "node": os.environ.get("SLURMD_NODENAME", "")}

    def put(**fields):
        status.update(fields)
        _write_status(job_dir, status)

    try:
        put()
        try:
            import torch
            put(cuda=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        except Exception:
            pass

        from ultralytics import YOLO

        model = YOLO(str(job_dir / "base.pt"))

        def _on_epoch(trainer):
            try:
                snap = _epoch_snapshot(trainer)
                snap["elapsed"] = round(time.time() - started, 1)
                history.append(snap)
                put(epoch=snap["epoch"], history=list(history))
            except Exception:
                pass  # never let telemetry break a run

        model.add_callback("on_fit_epoch_end", _on_epoch)
        results = model.train(data=str(job_dir / "dataset"), epochs=epochs, imgsz=imgsz,
                              project=str(job_dir / "out"), name="run",
                              exist_ok=True, verbose=True)

        best = job_dir / "out" / "run" / "weights" / "best.pt"
        if not best.exists():
            raise RuntimeError("training produced no best.pt")
        metrics: dict = {"history": history,
                         "train_seconds": round(time.time() - started, 1)}
        try:
            metrics["top1_accuracy"] = float(
                results.results_dict.get("metrics/accuracy_top1", 0))
        except Exception:
            pass
        put(status="done", metrics=metrics, weights=str(best), history=history)
        return 0
    except Exception as e:
        traceback.print_exc()
        put(status="error", error=str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
