/* Shared helpers: fetch wrappers, toasts, small DOM utilities. */

const QC = (() => {
  async function req(url, opts = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
    });
    let body = null;
    try { body = await res.json(); } catch { /* empty or non-JSON */ }
    if (!res.ok) {
      const msg = (body && body.error) || `${res.status} ${res.statusText}`;
      const err = new Error(msg);
      err.body = body;
      throw err;
    }
    return body;
  }

  const get = (url) => req(url);
  const post = (url, data) => req(url, { method: 'POST', body: JSON.stringify(data || {}) });
  const del = (url) => req(url, { method: 'DELETE' });

  let toastTimer = null;
  function toast(msg, isError = false) {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle('err', !!isError);
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 2600);
  }

  /* Escape text destined for innerHTML. */
  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  const $ = (id) => document.getElementById(id);

  /* Human-friendly class name: bad_scan -> "bad scan" */
  const pretty = (s) => String(s ?? '').replace(/_/g, ' ');

  /* ---------------- Slurm cluster connection ----------------
     One shared SSH connection is kept open by the server. This keeps a
     status chip in the top bar and asks for the password whenever that
     connection has to be (re)opened. The password goes straight to the
     login request and is never kept in the page. */
  const cluster = (() => {
    let last = null;
    let dlg = null;
    let waiters = [];
    const listeners = [];
    const PROMPTED = 'qc-cluster-prompted';

    function paint(st) {
      last = st;
      const chip = $('clusterChip');
      if (chip) {
        chip.hidden = !(st && st.enabled && st.configured);
        chip.classList.toggle('off', !st.connected);
        chip.textContent = st.connected
          ? `${st.target} connected` : `${st.target} — log in`;
        chip.title = st.connected
          ? 'Slurm cluster connection is open' : 'Click to log in to the Slurm cluster';
      }
      if (st && st.connected) sessionStorage.removeItem(PROMPTED);
      listeners.forEach((fn) => { try { fn(st); } catch { /* listener's problem */ } });
    }

    async function refresh(force = false) {
      try {
        const d = await get(`/api/cluster/status${force ? '?refresh=1' : ''}`);
        paint(d.status);
      } catch { /* logged out or server restarting */ }
      return last;
    }

    function build() {
      dlg = document.createElement('dialog');
      dlg.className = 'qcdialog';
      dlg.innerHTML = `
        <form method="dialog" autocomplete="off">
          <h2>Log in to the Slurm cluster</h2>
          <p class="sub" id="cdTarget"></p>
          <label class="field block"><span>Password</span>
            <input class="input" id="cdPass" type="password" autocomplete="off"></label>
          <label class="field block"><span>Verification code or option
            <span class="hint">— only if the cluster asks for one</span></span>
            <input class="input" id="cdOtp" autocomplete="off" inputmode="numeric"></label>
          <p class="hint" style="margin:10px 0 0">Used once to open the connection.
            It is not saved.</p>
          <div class="dlgerr" id="cdErr" hidden></div>
          <div class="dlgactions">
            <span class="spinner" id="cdSpin" style="visibility:hidden"></span>
            <span class="hint" id="cdBusy"></span><span class="grow"></span>
            <button type="button" class="btn" id="cdCancel">Not now</button>
            <button type="submit" class="btn primary" id="cdGo">Connect</button>
          </div>
        </form>`;
      document.body.appendChild(dlg);
      const settle = (ok) => { waiters.forEach((w) => w(ok)); waiters = []; };

      $('cdCancel').addEventListener('click', () => dlg.close());
      dlg.addEventListener('close', () => { $('cdPass').value = ''; $('cdOtp').value = ''; settle(!!(last && last.connected)); });
      dlg.querySelector('form').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const password = $('cdPass').value;
        if (!password) { $('cdPass').focus(); return; }
        $('cdErr').hidden = true;
        $('cdGo').disabled = true;
        $('cdSpin').style.visibility = 'visible';
        $('cdBusy').textContent = 'Connecting… approve on your phone if asked';
        try {
          const d = await post('/api/cluster/connect', { password, otp: $('cdOtp').value });
          paint(d.status);
          toast(`Connected to ${d.status.target}`);
          dlg.close();
        } catch (e) {
          $('cdErr').textContent = e.message;
          $('cdErr').hidden = false;
          $('cdPass').value = '';
          $('cdPass').focus();
          if (e.body && e.body.status) paint(e.body.status);
        } finally {
          $('cdGo').disabled = false;
          $('cdSpin').style.visibility = 'hidden';
          $('cdBusy').textContent = '';
        }
      });
    }

    /* Open the password dialog; resolves true once connected. */
    function prompt() {
      if (!dlg) build();
      const r = (last && last.resolved) || {};
      const who = r.hostname ? `${r.user ? `${r.user}@` : ''}${r.hostname}` : '';
      $('cdTarget').textContent = last
        ? `${last.target}${who && who !== last.target ? ` · ${who}` : ''}` : '';
      $('cdErr').hidden = true;
      const p = new Promise((res) => waiters.push(res));
      if (!dlg.open) { dlg.showModal(); $('cdPass').focus(); }
      return p;
    }

    /* Resolve true when the cluster is usable (or not in use at all). */
    async function ensure() {
      const st = await refresh(true);
      if (!st || !st.enabled || !st.configured || st.connected) return true;
      // Keys or an agent may be enough; only ask when they are not.
      try {
        const d = await post('/api/cluster/connect', {});
        paint(d.status);
        if (d.status.connected) return true;
      } catch { /* password needed */ }
      return prompt();
    }

    function start() {
      const chip = $('clusterChip');
      if (!chip) return;
      chip.addEventListener('click', () => {
        if (last && last.connected) window.location.href = '/settings#cluster';
        else prompt();
      });
      refresh().then((st) => {
        // Ask once per disconnect, not on every page load.
        if (st && st.enabled && st.configured && !st.connected
            && !sessionStorage.getItem(PROMPTED)) {
          sessionStorage.setItem(PROMPTED, '1');
          ensure();
        }
      });
      setInterval(refresh, 30000);
    }

    return { refresh, prompt, ensure, start, paint,
             onChange: (fn) => listeners.push(fn), get last() { return last; } };
  })();

  document.addEventListener('DOMContentLoaded', cluster.start);

  return { get, post, del, toast, esc, $, pretty, cluster };
})();
