"""
Slurm cluster backend: training runs are submitted as Slurm jobs over SSH.

The app drives the system ``ssh`` client and keeps ONE authenticated master
connection open (OpenSSH connection sharing — ControlMaster). Every later
command, upload and download rides that connection, so the password is
typed once per connection and is never written to the database or to disk
beyond the few seconds a login takes.

  * Target: an alias from ``~/.ssh/config`` (so its HostName, User and
    ControlPath are honoured and a terminal `ssh <alias>` shares the same
    connection), or a manually entered host / user / port.
  * Keep-alive: a background thread checks the connection, exercises it so
    it does not idle out, and silently reopens it when keys allow. When a
    password is needed the status reports ``needs_login`` and the UI prompts.
  * Training: upload dataset + base weights + src/slurm_job.py, ``sbatch``,
    poll ``squeue`` and the job's status.json, download best.pt.

Configuration lives in the settings table (``cluster_*`` keys).
"""

import json
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import db

SSH_CONFIG = Path.home() / ".ssh" / "config"
OWN_CONTROL_PATH = "~/.ssh/qc-cm-%C"
POLL_INTERVAL = 5.0
JOB_MAX_SECONDS = 24 * 60 * 60     # queue wait + run, safety ceiling
CHECK_EVERY = 45.0                 # keep-alive loop period
EXERCISE_EVERY = 300.0             # real command through the master
RECONNECT_EVERY = 300.0            # silent (key-based) reconnect attempts

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@:-]*$")       # alias / host / user
_OPT_RE = re.compile(r"^[A-Za-z0-9._:,=/@+-]*$")               # partition, gres, time…
_PATH_RE = re.compile(r"^(~/|/)?[A-Za-z0-9._/-]+$")


class ClusterError(RuntimeError):
    pass


class ClusterDisconnected(ClusterError):
    """The master connection is gone and could not be reused."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def config() -> dict:
    s = db.get_settings()
    g = lambda k, d="": (s.get(f"cluster_{k}") or d).strip()  # noqa: E731
    return {
        "enabled": g("enabled", "0") == "1",
        "mode": g("mode", "alias") if g("mode", "alias") in ("alias", "manual") else "alias",
        "alias": g("alias"),
        "host": g("host"),
        "user": g("user"),
        "port": g("port", "22") or "22",
        "workdir": g("workdir", "~/yale-qc-slurm") or "~/yale-qc-slurm",
        "partition": g("partition"),
        "account": g("account"),
        "gres": g("gres"),
        "time": g("time"),
        "cpus": g("cpus"),
        "mem": g("mem"),
        "sbatch_extra": s.get("cluster_sbatch_extra") or "",
        "setup": s.get("cluster_setup") or "",
        "python": g("python"),
    }


def validate(cfg: dict) -> str | None:
    """Return a human-readable problem with *cfg*, or None when usable."""
    if cfg["mode"] == "alias":
        if not cfg["alias"]:
            return "Choose an SSH alias"
        if not _NAME_RE.match(cfg["alias"]):
            return "The SSH alias contains unsupported characters"
    else:
        if not cfg["host"]:
            return "Enter the cluster's host name or IP address"
        if not _NAME_RE.match(cfg["host"]):
            return "The host contains unsupported characters"
        if cfg["user"] and not _NAME_RE.match(cfg["user"]):
            return "The user name contains unsupported characters"
        if not cfg["port"].isdigit():
            return "The SSH port must be a number"
    if not _PATH_RE.match(cfg["workdir"]) or ".." in cfg["workdir"]:
        return "The working directory must be a plain path such as ~/yale-qc-slurm"
    for key in ("partition", "account", "gres", "time", "cpus", "mem"):
        if not _OPT_RE.match(cfg[key]):
            return f"The Slurm {key} value contains unsupported characters"
    return None


def enabled() -> bool:
    cfg = config()
    return cfg["enabled"] and validate(cfg) is None


def _target(cfg: dict) -> list[str]:
    if cfg["mode"] == "alias":
        return [cfg["alias"]]
    args = ["-p", cfg["port"]]
    if cfg["user"]:
        args += ["-l", cfg["user"]]
    return args + [cfg["host"]]


def _display(cfg: dict) -> str:
    if cfg["mode"] == "alias":
        return cfg["alias"]
    return (f"{cfg['user']}@" if cfg["user"] else "") + cfg["host"]


def ssh_aliases() -> list[dict]:
    """Concrete ``Host`` entries from ~/.ssh/config (no wildcard patterns)."""
    out: list[dict] = []
    try:
        lines = SSH_CONFIG.read_text().splitlines()
    except OSError:
        return out
    cur: list[dict] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[\s=]+", line, maxsplit=1)
        if len(parts) < 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        if key == "host":
            # ssh uses the first value it sees, so later blocks for an
            # alias already listed only fill in what is still missing.
            cur = []
            for a in val.split():
                if not _NAME_RE.match(a):
                    continue
                entry = next((e for e in out if e["alias"] == a), None)
                if entry is None:
                    entry = {"alias": a, "hostname": "", "user": ""}
                    out.append(entry)
                cur.append(entry)
        elif key == "match":
            cur = []
        elif key in ("hostname", "user"):
            for entry in cur:
                entry[key] = entry[key] or val
    return out


_resolved_cache: dict[tuple, dict] = {}


def _resolved(cfg: dict) -> dict:
    """What ``ssh -G`` says about the target (hostname, user, control path…)."""
    key = tuple(_target(cfg))
    hit = _resolved_cache.get(key)
    if hit and time.monotonic() - hit["_t"] < 60:
        return hit
    info: dict = {"_t": time.monotonic()}
    try:
        p = subprocess.run(["ssh", "-G", *_target(cfg)], capture_output=True, text=True,
                           timeout=10, stdin=subprocess.DEVNULL)
        for line in p.stdout.splitlines():
            k, _, v = line.partition(" ")
            if k in ("hostname", "user", "port", "controlpath", "controlpersist"):
                info[k] = v.strip()
    except Exception:
        pass
    _resolved_cache[key] = info
    return info


def _mux_opts(cfg: dict) -> list[str]:
    """Options that point every ssh call at the shared master socket."""
    cp = _resolved(cfg).get("controlpath", "")
    if not cp or cp == "none":
        cp = OWN_CONTROL_PATH
    return ["-o", f"ControlPath={cp}"]


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

_state: dict = {"connected": False, "error": "", "checked": -1e9, "info": {},
                "since": None, "last_exercise": -1e9, "last_reconnect": -1e9}
_state_lock = threading.Lock()
_connect_lock = threading.Lock()
_keeper: threading.Thread | None = None


def check(cfg: dict | None = None) -> bool:
    """True when the master connection is up (cheap; no network round trip)."""
    cfg = cfg or config()
    if validate(cfg):
        return False
    try:
        p = subprocess.run(["ssh", *_mux_opts(cfg), "-O", "check", *_target(cfg)],
                           capture_output=True, text=True, timeout=10,
                           stdin=subprocess.DEVNULL)
        ok = p.returncode == 0
    except Exception:
        ok = False
    with _state_lock:
        if ok and not _state["connected"]:
            _state["since"] = time.time()
        if not ok:
            _state["since"] = None
        _state.update(connected=ok, checked=time.monotonic())
        if ok:
            _state["error"] = ""
    return ok


_ASKPASS = """#!/bin/sh
# Answers ssh's prompts during one login attempt. The password is served at
# most once, so a rejected password fails instead of being retried.
d="$QC_ASKPASS_DIR"
printf '%s\\n' "$1" >> "$d/prompts"
case "$1" in
  *[Pp]assphrase*) exit 1 ;;
  *[Pp]assword*)
    [ -e "$d/pw_served" ] && exit 1
    : > "$d/pw_served"
    cat "$d/pw" ;;
  *)
    [ -s "$d/otp" ] || exit 1
    [ -e "$d/otp_served" ] && exit 1
    : > "$d/otp_served"
    cat "$d/otp" ;;
esac
"""


def _clean_err(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()
             and "Pseudo-terminal" not in ln and "Warning: Permanently added" not in ln]
    return " ".join(lines)[-300:]


def connect(password: str | None = None, otp: str | None = None) -> dict:
    """
    Open the master connection. With no *password* only non-interactive
    methods are tried (keys, agent, Kerberos). The password is handed to ssh
    through a private askpass helper and removed as soon as ssh returns.
    """
    cfg = config()
    problem = validate(cfg)
    if problem:
        raise ClusterError(problem)

    with _connect_lock:
        if check(cfg):
            _probe(cfg)
            return status()

        res = _resolved(cfg)
        cmd = ["ssh", "-f", "-N", *_mux_opts(cfg),
               "-o", "ControlMaster=yes",
               "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
               "-o", "ConnectTimeout=15",
               "-o", "StrictHostKeyChecking=accept-new"]
        if res.get("controlpersist", "no") in ("no", "false", "0", ""):
            cmd += ["-o", "ControlPersist=4h"]

        import os
        env = os.environ.copy()
        tmp = None
        try:
            if password:
                tmp = Path(tempfile.mkdtemp(prefix="qc-askpass-"))
                os.chmod(tmp, 0o700)
                for name, val in (("pw", password), ("otp", otp or "")):
                    f = tmp / name
                    f.touch(mode=0o600)
                    f.write_text(val + "\n" if val else "")
                helper = tmp / "askpass.sh"
                helper.write_text(_ASKPASS)
                os.chmod(helper, 0o700)
                env.update(SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE="force",
                           QC_ASKPASS_DIR=str(tmp))
                env.setdefault("DISPLAY", ":0")
                cmd += ["-o", "NumberOfPasswordPrompts=1"]
                timeout = 120   # leaves room for a phone approval
            else:
                cmd += ["-o", "BatchMode=yes"]
                timeout = 30

            try:
                p = subprocess.run(cmd + _target(cfg), capture_output=True, text=True,
                                   timeout=timeout, stdin=subprocess.DEVNULL, env=env,
                                   start_new_session=True)
                rc, err = p.returncode, _clean_err(p.stderr)
            except subprocess.TimeoutExpired:
                rc, err = 1, "Timed out waiting for the cluster to accept the login"

            prompts = []
            if tmp and (tmp / "prompts").exists():
                prompts = [ln for ln in (tmp / "prompts").read_text().splitlines() if ln.strip()]
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)

        if rc != 0 or not check(cfg):
            other = [q for q in prompts if "assword" not in q]
            if not password:
                msg = "A password is needed to open the connection"
                if "Permission denied" not in err and err:
                    msg = err
            elif "Permission denied" in err or "Authentication failed" in err:
                msg = "Login rejected — check the user name and password"
                if other and not otp:
                    msg = (f"The cluster also asked: “{other[-1].strip()}”. "
                           "Fill in the verification field and try again")
            else:
                msg = err or "Could not open the SSH connection"
            with _state_lock:
                _state.update(connected=False, error=msg)
            raise ClusterError(msg)

        _probe(cfg)
        return status()


def disconnect() -> dict:
    cfg = config()
    if not validate(cfg):
        subprocess.run(["ssh", *_mux_opts(cfg), "-O", "exit", *_target(cfg)],
                       capture_output=True, text=True, timeout=10,
                       stdin=subprocess.DEVNULL)
    check(cfg)
    return status()


def run(command: str, timeout: float = 60, input_bytes: bytes | None = None,
        cfg: dict | None = None) -> subprocess.CompletedProcess:
    """
    Run *command* in a login shell on the cluster through the master
    connection. Never prompts. Raises ClusterDisconnected when the
    connection is down; otherwise returns the completed process (bytes).
    """
    cfg = cfg or config()
    problem = validate(cfg)
    if problem:
        raise ClusterError(problem)
    cmd = ["ssh", *_mux_opts(cfg), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=10", *_target(cfg), "--",
           "bash -lc " + shlex.quote(command)]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout,
                           input=input_bytes,
                           stdin=subprocess.DEVNULL if input_bytes is None else None)
    except subprocess.TimeoutExpired as e:
        raise ClusterError(f"Cluster command timed out after {int(timeout)}s") from e
    if p.returncode == 255 and not check(cfg):
        raise ClusterDisconnected("The SSH connection to the cluster is closed")
    return p


def _text(p: subprocess.CompletedProcess) -> str:
    return (p.stdout or b"").decode("utf-8", "replace")


def _probe(cfg: dict) -> None:
    """Record what the cluster looks like (host name, Slurm partitions)."""
    info: dict = {}
    try:
        p = run("hostname; echo @@; command -v sbatch || true; echo @@; "
                "sinfo -h -o '%P|%a|%l|%D|%G' 2>/dev/null || true", timeout=30, cfg=cfg)
        parts = [s.strip() for s in _text(p).split("@@")]
        if len(parts) == 3:
            info["hostname"] = parts[0].splitlines()[-1] if parts[0] else ""
            info["sbatch"] = bool(parts[1])
            rows = []
            for line in parts[2].splitlines():
                f = line.split("|")
                if len(f) == 5:
                    rows.append({"name": f[0].rstrip("*"), "default": f[0].endswith("*"),
                                 "avail": f[1], "timelimit": f[2], "nodes": f[3],
                                 "gres": f[4]})
            info["partitions"] = rows
    except ClusterError as e:
        info["probe_error"] = str(e)
    with _state_lock:
        _state["info"] = info


def _keep_alive() -> None:
    while True:
        time.sleep(CHECK_EVERY)
        try:
            cfg = config()
            if not cfg["enabled"] or validate(cfg):
                continue
            now = time.monotonic()
            if check(cfg):
                # A real session through the master resets ControlPersist's
                # idle timer and proves the link still carries traffic.
                if now - _state["last_exercise"] > EXERCISE_EVERY:
                    _state["last_exercise"] = now
                    run("true", timeout=20, cfg=cfg)
            elif now - _state["last_reconnect"] > RECONNECT_EVERY:
                _state["last_reconnect"] = now
                try:
                    connect()       # keys / agent only; never prompts
                except ClusterError:
                    pass
        except Exception:
            pass


def _ensure_keeper() -> None:
    global _keeper
    if _keeper is None or not _keeper.is_alive():
        _keeper = threading.Thread(target=_keep_alive, daemon=True, name="cluster-keepalive")
        _keeper.start()


def status(refresh: bool = False) -> dict:
    """Connection status for the UI. Cheap enough to poll."""
    cfg = config()
    problem = validate(cfg)
    out = {"enabled": cfg["enabled"], "mode": cfg["mode"], "target": _display(cfg),
           "configured": problem is None, "problem": problem or "",
           "connected": False, "needs_login": False}
    if problem:
        return out
    if cfg["enabled"]:
        _ensure_keeper()
    if refresh or time.monotonic() - _state["checked"] > 10:
        was = _state["connected"]
        now = check(cfg)
        if now and (not was or not _state["info"]):
            _probe(cfg)
    res = _resolved(cfg)
    with _state_lock:
        out.update(connected=_state["connected"], error=_state["error"],
                   since=_state["since"],
                   info=_state["info"] if _state["connected"] else {},
                   needs_login=cfg["enabled"] and not _state["connected"])
    out["resolved"] = {k: res.get(k, "") for k in ("hostname", "user", "port")}
    return out


# ---------------------------------------------------------------------------
# Slurm training
# ---------------------------------------------------------------------------

def _remote_root(cfg: dict) -> str:
    wd = cfg["workdir"]
    expr = '"$HOME/' + wd[2:] + '"' if wd.startswith("~/") else shlex.quote(wd)
    p = run(f"mkdir -p {expr}/jobs && cd {expr} && pwd -P", timeout=30, cfg=cfg)
    root = _text(p).strip().splitlines()[-1] if _text(p).strip() else ""
    if p.returncode != 0 or not root.startswith("/"):
        raise ClusterError("Could not create the working directory on the cluster: "
                           + _clean_err((p.stderr or b"").decode("utf-8", "replace")))
    return root


def _setup_lines(cfg: dict) -> str:
    return "\n".join(ln.rstrip() for ln in cfg["setup"].splitlines() if ln.strip())


def _ensure_env(cfg: dict, root: str) -> str:
    """
    Return the Python to run the job with. A configured interpreter is used
    as-is; otherwise a virtualenv with ultralytics is created once under the
    working directory (on the login node) and reused by every later job.
    """
    if cfg["python"]:
        return cfg["python"]
    env_dir = f"{root}/env"
    script = f"""
set -e
{_setup_lines(cfg)}
ENV={shlex.quote(env_dir)}
export PATH="$HOME/.local/bin:$PATH"
if [ -x "$ENV/bin/python" ] && "$ENV/bin/python" -c 'import ultralytics, cv2' >/dev/null 2>&1; then
  echo QC_ENV_READY; exit 0
fi
if command -v uv >/dev/null 2>&1; then
  uv venv --allow-existing "$ENV"
  PIP="uv pip install --python $ENV/bin/python"
  UNPIP="uv pip uninstall --python $ENV/bin/python"
else
  python3 -m venv "$ENV"
  "$ENV/bin/pip" install -q -U pip
  PIP="$ENV/bin/pip install -q"
  UNPIP="$ENV/bin/pip uninstall -y -q"
fi
$PIP 'ultralytics>=8.4.0'
if ! "$ENV/bin/python" -c 'import cv2' >/dev/null 2>&1; then
  # Headless nodes usually lack libGL; swap in the headless OpenCV build.
  $UNPIP opencv-python || true
  $PIP --force-reinstall opencv-python-headless
fi
"$ENV/bin/python" -c 'import ultralytics, cv2'
echo QC_ENV_READY
"""
    p = run("bash -s", timeout=45 * 60, input_bytes=script.encode(), cfg=cfg)
    if p.returncode != 0 or "QC_ENV_READY" not in _text(p):
        tail = _clean_err((p.stderr or b"").decode("utf-8", "replace")) or _text(p)[-300:]
        raise ClusterError("Could not prepare the Python environment on the cluster "
                           f"(set one explicitly in Settings → Slurm cluster): {tail}")
    return f"{env_dir}/bin/python"


def job_script(cfg: dict, job_dir: str, job_name: str, python: str) -> str:
    """The sbatch script for one training run."""
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --output={job_dir}/slurm.log"]
    for flag, key in (("partition", "partition"), ("account", "account"),
                      ("gres", "gres"), ("time", "time"),
                      ("cpus-per-task", "cpus"), ("mem", "mem")):
        if cfg[key]:
            lines.append(f"#SBATCH --{flag}={cfg[key]}")
    for raw in cfg["sbatch_extra"].splitlines():
        opt = raw.strip()
        if opt.startswith("#SBATCH"):
            opt = opt[len("#SBATCH"):].strip()
        if opt:
            lines.append(f"#SBATCH {opt}")
    lines += ["",
              f"cd {shlex.quote(job_dir)} || exit 1",
              'echo "[qc] $(date) job $SLURM_JOB_ID on $(hostname)"',
              _setup_lines(cfg),
              "export YOLO_CONFIG_DIR=" + shlex.quote(job_dir + "/.ultralytics"),
              f"exec {python if cfg['python'] else shlex.quote(python)} "
              f"slurm_job.py {shlex.quote(job_dir)}",
              ""]
    return "\n".join(lines)


def _upload(cfg: dict, job_dir: str, ds_dir: Path, base_weights: Path,
            params: dict, script: str) -> None:
    """Stream the job's files to the cluster as one tar over the connection."""
    cmd = ["ssh", *_mux_opts(cfg), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=10", *_target(cfg), "--",
           "bash -lc " + shlex.quote(
               f"mkdir -p {shlex.quote(job_dir)} && tar -xf - -C {shlex.quote(job_dir)}")]
    errf = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=errf)

    def add_bytes(tf: tarfile.TarFile, name: str, data: bytes, mode: int = 0o644) -> None:
        import io
        ti = tarfile.TarInfo(name)
        ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
        tf.addfile(ti, io.BytesIO(data))

    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            tf.add(str(ds_dir), arcname="dataset")
            tf.add(str(base_weights), arcname="base.pt")
            tf.add(str(Path(__file__).with_name("slurm_job.py")), arcname="slurm_job.py")
            add_bytes(tf, "params.json", json.dumps(params).encode())
            add_bytes(tf, "job.sh", script.encode(), 0o755)
    except (BrokenPipeError, OSError):
        pass    # ssh died mid-stream; its exit status says why
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
    try:
        proc.wait(timeout=30 * 60)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise ClusterError("Upload to the cluster timed out")
    errf.seek(0)
    err = errf.read()
    errf.close()
    if proc.returncode != 0:
        if proc.returncode == 255 and not check(cfg):
            raise ClusterDisconnected("The SSH connection closed during the upload")
        raise ClusterError("Upload to the cluster failed: "
                           + _clean_err(err.decode("utf-8", "replace")))


def _log_tail(cfg: dict, job_dir: str, n: int = 25) -> str:
    try:
        p = run(f"tail -n {n} {shlex.quote(job_dir)}/slurm.log 2>/dev/null", timeout=30, cfg=cfg)
        return _text(p).strip()[-1500:]
    except ClusterError:
        return ""


def train_slurm(ds_dir: Path, base_weights: Path, params: dict,
                progress_cb=None) -> tuple[Path, dict]:
    """
    Run one training job through Slurm. Same contract as
    remote.train_remote: returns (local best.pt, metrics); raises on error.
    """
    cfg = config()
    problem = validate(cfg)
    if problem:
        raise ClusterError(problem)
    cb = progress_cb or (lambda st: None)

    cb({"status": "connecting"})
    root = _remote_root(cfg)
    safe_version = re.sub(r"[^A-Za-z0-9._-]", "-", str(params.get("version") or "run"))
    job_name = f"qc-{safe_version}-{uuid.uuid4().hex[:6]}"
    job_dir = f"{root}/jobs/{job_name}"

    cb({"status": "preparing environment"})
    python = _ensure_env(cfg, root)

    cb({"status": "uploading dataset"})
    _upload(cfg, job_dir, ds_dir, base_weights, params,
            job_script(cfg, job_dir, job_name, python))

    p = run(f"cd {shlex.quote(job_dir)} && sbatch --parsable job.sh", timeout=60, cfg=cfg)
    out = _text(p).strip()
    m = re.search(r"^(\d+)", out.splitlines()[-1]) if out else None
    if p.returncode != 0 or not m:
        raise ClusterError("sbatch rejected the job: " + (
            _clean_err((p.stderr or b"").decode("utf-8", "replace")) or out[-300:]))
    job_id = m.group(1)
    print(f"[cluster] submitted Slurm job {job_id} ({job_name})")
    cb({"status": "queued", "slurm_job": job_id})

    poll = (f"squeue -h -j {job_id} -o '%T|%r|%N' 2>/dev/null | head -n 1; echo @@; "
            f"cat {shlex.quote(job_dir)}/status.json 2>/dev/null")
    deadline = time.monotonic() + JOB_MAX_SECONDS
    st: dict = {}
    gone = 0
    try:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("Slurm job exceeded the time limit")
            time.sleep(POLL_INTERVAL)
            try:
                p = run(poll, timeout=45, cfg=cfg)
            except ClusterDisconnected:
                cb({"status": "cluster disconnected — log in to keep following the job",
                    "slurm_job": job_id, "needs_login": True})
                continue
            except ClusterError:
                continue    # a slow poll is not a failed job
            queue, _, body = _text(p).partition("@@")
            q = (queue.strip().split("|") + ["", "", ""])[:3]
            try:
                st = json.loads(body) if body.strip() else {}
            except ValueError:
                st = {}

            if st.get("status") == "done":
                break
            if st.get("status") == "error":
                raise ClusterError(f"Slurm job {job_id} failed: {st.get('error')}")

            state = q[0]
            if state == "PENDING":
                label = "queued" + (f" ({q[1]})" if q[1] and q[1] != "None" else "")
            elif state:
                label = "training" if st.get("status") == "running" else state.lower()
            else:
                # Left the queue without a final status: give the shared
                # filesystem a moment, then report what Slurm says.
                gone += 1
                if gone < 4:
                    continue
                acct = run(f"sacct -n -X -j {job_id} -o State 2>/dev/null | head -n 1",
                           timeout=30, cfg=cfg)
                tail = _log_tail(cfg, job_dir)
                raise ClusterError(
                    f"Slurm job {job_id} ended ({_text(acct).strip() or 'state unknown'}) "
                    f"without finishing training.\n{tail}")
            gone = 0
            cb({"status": label, "slurm_job": job_id, "slurm_state": state,
                "node": q[2] or st.get("node"), "epoch": st.get("epoch"),
                "epochs": st.get("epochs"), "history": st.get("history") or [],
                "gpu": st.get("gpu")})

        cb({"status": "downloading weights", "slurm_job": job_id})
        remote_best = st.get("weights") or f"{job_dir}/out/run/weights/best.pt"
        w = run(f"cat {shlex.quote(remote_best)}", timeout=600, cfg=cfg)
        if w.returncode != 0 or not w.stdout:
            raise ClusterError("Could not download the trained weights from the cluster")
        tmp = Path(tempfile.mkdtemp(prefix="qc-slurm-")) / "best.pt"
        tmp.write_bytes(w.stdout)
    except BaseException:
        try:
            run(f"scancel {job_id}", timeout=30, cfg=cfg)
        except Exception:
            pass
        raise

    if job_dir.startswith(f"{root}/jobs/qc-"):
        try:
            run(f"rm -rf {shlex.quote(job_dir)}", timeout=120, cfg=cfg)
        except ClusterError:
            pass
    metrics = dict(st.get("metrics") or {})
    metrics.update(slurm_job=job_id, slurm_node=st.get("node"), gpu=st.get("gpu"))
    return tmp, metrics
