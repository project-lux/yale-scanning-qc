"""
HuggingFace API: account link, per-role repositories, and saving a model
version to its linked repository. The access token is handed straight to
the HuggingFace login and is never stored in the database or echoed back.
"""

from flask import Blueprint, jsonify, request

from .. import db, hub
from ..config import MODEL_ROLES

bp = Blueprint("api_hub", __name__, url_prefix="/api/hub")


@bp.get("/status")
def status():
    return jsonify(hub.status(refresh=bool(request.args.get("refresh"))))


@bp.post("/login")
def login():
    data = request.get_json(force=True, silent=True) or {}
    try:
        hub.login(data.get("token") or "")
    except hub.HubError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(hub.status())


@bp.post("/logout")
def logout():
    hub.logout()
    return jsonify(hub.status())


@bp.post("/config")
def config():
    data = request.get_json(force=True, silent=True) or {}
    updates = {}
    for role in MODEL_ROLES:
        if role in (data.get("repos") or {}):
            repo = str(data["repos"][role] or "").strip()
            # Accept a pasted URL as well as owner/name.
            repo = repo.replace("https://huggingface.co/", "").strip("/")
            if repo and not hub.valid_repo(repo):
                return jsonify({"error": f"“{repo}” is not a repository id — "
                                         "use owner/name"}), 400
            updates[f"hf_repo_{role}"] = repo
    for key, name in (("private", "hf_private"), ("auto_push", "hf_auto_push")):
        if key in data:
            updates[name] = "1" if data[key] in (True, "1", 1) else "0"
    db.set_settings(updates)
    return jsonify(hub.status())


@bp.post("/push/<int:model_id>")
def push(model_id: int):
    try:
        saved = hub.push_model(model_id)
    except hub.HubError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"saved": saved})
