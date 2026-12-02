"""
Slurm cluster API: connection settings, status, and the login that opens
the shared SSH connection. The password is used for that one login and is
never stored or logged.
"""

from flask import Blueprint, jsonify, request

from .. import cluster, db

bp = Blueprint("api_cluster", __name__, url_prefix="/api/cluster")

FIELDS = ("enabled", "mode", "alias", "host", "user", "port", "workdir",
          "partition", "account", "gres", "time", "cpus", "mem",
          "sbatch_extra", "setup", "python")


def _payload(refresh: bool = False) -> dict:
    cfg = cluster.config()
    cfg["enabled"] = "1" if cfg["enabled"] else "0"
    return {"status": cluster.status(refresh=refresh), "config": cfg,
            "aliases": cluster.ssh_aliases(), "ssh_config": str(cluster.SSH_CONFIG)}


@bp.get("/status")
def status():
    if request.args.get("full"):
        return jsonify(_payload(refresh=bool(request.args.get("refresh"))))
    return jsonify({"status": cluster.status(refresh=bool(request.args.get("refresh")))})


@bp.post("/config")
def save_config():
    data = request.get_json(force=True, silent=True) or {}
    updates = {f"cluster_{k}": str(data[k]).strip() if k not in ("sbatch_extra", "setup")
               else str(data[k]) for k in FIELDS if k in data}
    if "cluster_enabled" in updates:
        updates["cluster_enabled"] = "1" if updates["cluster_enabled"] in ("1", "true", "True") else "0"
    before = db.get_settings()
    db.set_settings(updates)
    cfg = cluster.config()
    problem = cluster.validate(cfg)
    if problem and cfg["enabled"]:
        # Do not leave the backend switched on with an unusable target.
        db.set_settings({k: before.get(k, "") for k in updates})
        return jsonify({"error": problem}), 400
    return jsonify(_payload(refresh=True))


@bp.post("/connect")
def connect():
    data = request.get_json(force=True, silent=True) or {}
    password = data.get("password") or None
    otp = (data.get("otp") or "").strip() or None
    try:
        cluster.connect(password=password, otp=otp)
    except cluster.ClusterError as e:
        return jsonify({"error": str(e), "status": cluster.status()}), 401
    return jsonify(_payload())


@bp.post("/disconnect")
def disconnect():
    cluster.disconnect()
    return jsonify(_payload())
