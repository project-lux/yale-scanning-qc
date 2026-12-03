/* Settings editor. Fields are grouped so related knobs sit together, and
   anything the server accepts but we have not grouped still shows up. */

(() => {
  const { get, post, toast, esc, $ } = QC;

  const GROUPS = [
    ['Training data', [
      ['neg_sample_ratio', 'Clean pages per bad scan',
       'Every bad scan and every past model mistake is always included. Clean '
       + 'pages are sampled to this multiple of the bad count, spread evenly '
       + 'across projects.'],
      ['neg_sample_seed', 'Sampling seed',
       'Leave blank to draw a different random sample of clean pages on every '
       + 'build. Set a number to make builds reproducible.'],
      ['preserve_agreements', 'Also keep scans the model got right',
       'The watched folder is a staging area whose files move on. By default '
       + 'only scans the annotator says the model got wrong are copied into '
       + 'the app and kept as training data (0). Set 1 to keep every reviewed '
       + 'scan.'],
    ]],
    ['Training', [
      ['retrain_epochs', 'Default epochs', ''],
      ['retrain_auto_activate', 'Activate new model automatically', '1 = yes, 0 = no'],
    ]],
    ['Schedule', [
      ['schedule_enabled', 'Daily pass enabled', '1 = yes, 0 = no'],
      ['schedule_time', 'Run at (HH:MM, local)', ''],
    ]],
    ['Page types', [
      ['custom_page_types', 'Extra classes', 'Comma-separated.'],
      ['transcribe_page_types', 'Transcribe these page types', 'Comma-separated.'],
    ]],
    ['Transcription', [
      ['transcription_backend', 'Backend',
       'off | sglang | vertex | kraken (local OCR with line polygons) | '
       + 'nara (local Qwen VLM)'],
      ['kraken_model_path', 'Kraken model file',
       'Path to a kraken recognition model (.safetensors), e.g. the '
       + 'PP-OCRv6 medium model.'],
      ['kraken_device', 'Kraken device', 'mps | cpu | auto'],
      ['nara_model_id', 'NARA VLM model',
       'HuggingFace id or local directory of the page-transcription VLM.'],
      ['nara_server_url', 'NARA vLLM server',
       'Blank = run locally. "spark:8061" = vLLM on the DGX via the SSH '
       + 'tunnel. Or a full http(s) URL.'],
      ['transcribe_concurrency', 'Pages at a time',
       'Concurrent transcription requests against a server backend '
       + '(vLLM/SGLang/Vertex). Local engines always run one at a time.'],
      ['sglang_base_url', 'SGLang URL', ''],
      ['sglang_model', 'SGLang model', ''],
      ['sglang_api_key', 'SGLang API key', ''],
      ['vertex_project', 'Vertex project', ''],
      ['vertex_location', 'Vertex location', "must be 'global'"],
      ['vertex_model', 'Vertex model', ''],
    ]],
  ];

  let current = {};

  function field(key, label, help) {
    const v = current[key] ?? '';
    return `<label class="field block">
      <span>${esc(label)} <code class="hint">${esc(key)}</code></span>
      <input class="input" style="width:100%" data-key="${esc(key)}" value="${esc(v)}">
      ${help ? `<span class="hint">${esc(help)}</span>` : ''}
    </label>`;
  }

  async function load() {
    try {
      const d = await get('/api/settings');
      current = d.settings || {};
      const grouped = new Set(GROUPS.flatMap(([, fs]) => fs.map(([k]) => k)));
      let html = GROUPS.map(([title, fields]) => `
        <section class="panel">
          <h2 class="sectionh" style="margin-top:0">${esc(title)}</h2>
          ${fields.map(([k, l, h]) => field(k, l, h)).join('')}
        </section>`).join('');

      const rest = Object.keys(current)
        .filter((k) => !grouped.has(k) && !k.startsWith('cluster_')
          && !k.startsWith('hf_')).sort();
      if (rest.length) {
        html += `<section class="panel">
          <h2 class="sectionh" style="margin-top:0">Other</h2>
          ${rest.map((k) => field(k, k, '')).join('')}</section>`;
      }
      $('groups').innerHTML = html;
    } catch (e) { toast(e.message, true); }
  }

  $('saveBtn').addEventListener('click', async () => {
    const updates = {};
    document.querySelectorAll('input[data-key]').forEach((el) => {
      if (el.value !== (current[el.dataset.key] ?? '')) updates[el.dataset.key] = el.value;
    });
    if (!Object.keys(updates).length) { toast('Nothing changed'); return; }
    try {
      const d = await post('/api/settings', updates);
      current = d.settings || {};
      toast(`Saved ${Object.keys(updates).length} setting(s)`);
    } catch (e) { toast(e.message, true); }
  });

  /* ---------------- Slurm cluster ---------------- */

  let cl = null;   // { status, config, aliases, ssh_config }

  const cval = (k) => {
    const el = document.querySelector(`[data-ckey="${k}"]`);
    if (!el) return undefined;
    if (el.type === 'checkbox') return el.checked ? '1' : '0';
    if (el.type === 'radio') return document.querySelector(`[data-ckey="${k}"]:checked`)?.value;
    return el.value;
  };

  function cfield(key, label, help, attrs = '') {
    return `<label class="field block">
      <span>${esc(label)}</span>
      <input class="input" style="width:100%" data-ckey="${key}"
             value="${esc(cl.config[key] ?? '')}" ${attrs}>
      ${help ? `<span class="hint">${help}</span>` : ''}
    </label>`;
  }

  function ctext(key, label, help, placeholder) {
    return `<label class="field block">
      <span>${esc(label)}</span>
      <textarea class="input" data-ckey="${key}" spellcheck="false"
                placeholder="${esc(placeholder)}">${esc(cl.config[key] ?? '')}</textarea>
      ${help ? `<span class="hint">${help}</span>` : ''}
    </label>`;
  }

  function statusHtml() {
    const st = cl.status;
    if (!st.configured) {
      return `<span class="chip warn">Not set up</span>
        <span class="hint">${esc(st.problem || '')}</span>`;
    }
    const r = st.resolved || {};
    const who = r.hostname ? `${r.user ? `${r.user}@` : ''}${r.hostname}` : st.target;
    const info = st.info || {};
    const parts = (info.partitions || []).map((p) =>
      `<span class="chip" title="${esc(p.nodes)} node(s), limit ${esc(p.timelimit)}">${
        esc(p.name)}${p.default ? ' (default)' : ''}${
        p.gres && p.gres !== '(null)' ? ` · ${esc(p.gres)}` : ''}</span>`).join('');
    return `${st.connected
      ? `<span class="chip good">Connected${info.hostname ? ` · ${esc(info.hostname)}` : ''}</span>`
      : '<span class="chip warn">Not connected</span>'}
      <span class="hint">${esc(who)}</span>
      ${st.connected && info.sbatch === false
        ? '<span class="chip bad">sbatch not found on this host</span>' : ''}
      <span class="grow"></span>
      ${st.connected
        ? '<button class="btn sm" id="clDisconnect">Disconnect</button>'
        : '<button class="btn sm primary" id="clConnect">Connect…</button>'}
      ${parts ? `<div class="chips" style="width:100%"><span class="hint">Partitions</span>${parts}</div>` : ''}
      ${!st.connected && st.error ? `<div class="hint" style="width:100%">${esc(st.error)}</div>` : ''}`;
  }

  function renderCluster() {
    const c = cl.config;
    const known = cl.aliases.some((a) => a.alias === c.alias);
    const opts = [
      '<option value="">— choose —</option>',
      ...cl.aliases.map((a) => `<option value="${esc(a.alias)}" ${a.alias === c.alias ? 'selected' : ''}>${
        esc(a.alias)}${a.hostname ? ` — ${esc(a.user ? `${a.user}@` : '')}${esc(a.hostname)}` : ''}</option>`),
      ...(c.alias && !known ? [`<option value="${esc(c.alias)}" selected>${esc(c.alias)}</option>`] : []),
    ].join('');
    const partitions = ((cl.status.info || {}).partitions || [])
      .map((p) => `<option value="${esc(p.name)}">`).join('');

    $('cluster').innerHTML = `
      <h2 class="sectionh" style="margin-top:0">Slurm cluster</h2>
      <p class="hint">Training is submitted as a Slurm job over SSH. The app keeps one
        connection open and asks for your password only when it has to reopen it.
        The password is never saved.</p>

      <div class="cluster-row">
        <label class="pick"><input type="checkbox" data-ckey="enabled" ${c.enabled === '1' ? 'checked' : ''}>
          Submit training runs to this cluster</label>
      </div>
      <div class="cluster-row">
        <label class="pick"><input type="radio" name="clmode" data-ckey="mode" value="alias"
          ${c.mode === 'alias' ? 'checked' : ''}> SSH alias</label>
        <label class="pick"><input type="radio" name="clmode" data-ckey="mode" value="manual"
          ${c.mode === 'manual' ? 'checked' : ''}> Host and user name</label>
      </div>

      <div id="clAlias" ${c.mode === 'alias' ? '' : 'hidden'}>
        <label class="field block"><span>Alias</span>
          <select data-ckey="alias" style="width:100%">${opts}</select>
          <span class="hint">Read from <code>${esc(cl.ssh_config)}</code>. Its host, user and
            connection-sharing settings are used as written, so a terminal
            <code>ssh</code> to the same alias shares the app's connection.</span></label>
      </div>
      <div id="clManual" class="cluster-grid" ${c.mode === 'manual' ? '' : 'hidden'}>
        ${cfield('host', 'Host', 'IP address or host name', 'placeholder="cluster.example.yale.edu"')}
        ${cfield('user', 'User name', 'Your Yale login on the cluster', 'placeholder="netid@yu.yale.edu" autocomplete="off"')}
        ${cfield('port', 'SSH port', '', 'inputmode="numeric"')}
      </div>

      <div class="cluster-status" id="clStatus">${statusHtml()}</div>

      <h3 class="sectionh" style="font-size:14px">Job options</h3>
      <datalist id="clParts">${partitions}</datalist>
      <div class="cluster-grid">
        ${cfield('partition', 'Partition', 'Blank = the cluster default', 'list="clParts"')}
        ${cfield('account', 'Account', 'Blank = your default account')}
        ${cfield('gres', 'GPUs (--gres)', 'e.g. gpu:1')}
        ${cfield('time', 'Time limit', 'HH:MM:SS')}
        ${cfield('cpus', 'CPUs per task', '')}
        ${cfield('mem', 'Memory', 'e.g. 32G')}
      </div>
      ${cfield('workdir', 'Working directory on the cluster',
        'Jobs and the shared Python environment live here.')}
      ${cfield('python', 'Python command',
        'Blank = the app creates a virtualenv with ultralytics in the working directory on first use.')}
      ${ctext('setup', 'Setup commands', 'Run before Python in every job, one per line.',
        'module load CUDA')}
      ${ctext('sbatch_extra', 'Extra sbatch options', 'One per line.', '--qos=normal')}

      <div class="cluster-row">
        <button class="btn primary" id="clSave">Save cluster settings</button>
      </div>`;

    document.querySelectorAll('[data-ckey="mode"]').forEach((el) =>
      el.addEventListener('change', () => {
        $('clAlias').hidden = cval('mode') !== 'alias';
        $('clManual').hidden = cval('mode') !== 'manual';
      }));
    $('clSave').addEventListener('click', () => saveCluster(true));
    bindStatus();
  }

  function bindStatus() {
    $('clConnect')?.addEventListener('click', async () => {
      if (!(await saveCluster(false))) return;
      await QC.cluster.ensure();
    });
    $('clDisconnect')?.addEventListener('click', async () => {
      try {
        const d = await post('/api/cluster/disconnect');
        QC.cluster.paint(d.status);
      } catch (e) { toast(e.message, true); }
    });
  }

  async function saveCluster(announce) {
    const body = {};
    ['enabled', 'mode', 'alias', 'host', 'user', 'port', 'workdir', 'partition', 'account',
      'gres', 'time', 'cpus', 'mem', 'sbatch_extra', 'setup', 'python']
      .forEach((k) => { const v = cval(k); if (v !== undefined) body[k] = v; });
    try {
      cl = await post('/api/cluster/config', body);
      QC.cluster.paint(cl.status);
      if (announce) toast('Cluster settings saved');
      return true;
    } catch (e) { toast(e.message, true); return false; }
  }

  async function loadCluster() {
    try {
      cl = await get('/api/cluster/status?full=1&refresh=1');
      renderCluster();
      // Follow connects/disconnects made from the dialog or the top bar.
      QC.cluster.onChange(async (st) => {
        const changed = st.connected !== cl.status.connected
          || (st.info || {}).hostname !== (cl.status.info || {}).hostname;
        cl.status = st;
        if (!$('clStatus')) return;
        $('clStatus').innerHTML = statusHtml();
        bindStatus();
        if (changed && st.connected) {
          $('clParts').innerHTML = ((st.info || {}).partitions || [])
            .map((p) => `<option value="${esc(p.name)}">`).join('');
        }
      });
    } catch (e) { toast(e.message, true); }
  }

  /* ---------------- HuggingFace ---------------- */

  let hf = null;   // { account, repos, private, auto_push, starter_repo }
  const ROLE_LABELS = { badscan: 'Bad-scan model', pagetype: 'Page-type model' };

  function renderHub() {
    const a = hf.account || {};
    const owner = a.user || 'your-name';
    const account = a.connected
      ? `<span class="chip good">Signed in as ${esc(a.user)}</span>
         <span class="hint">${a.source === 'env' ? 'from HF_TOKEN in the environment'
           : "this machine's HuggingFace login"}</span>
         <span class="grow"></span>
         ${a.source === 'env' ? '' : '<button class="btn sm" id="hfLogout">Sign out</button>'}`
      : `<span class="chip warn">Not signed in</span>
         <input class="input" id="hfToken" type="password" autocomplete="off"
                placeholder="Access token with write permission" style="flex:1;min-width:220px">
         <button class="btn sm primary" id="hfLogin">Connect</button>
         ${a.error ? `<div class="hint" style="width:100%">${esc(a.error)}</div>` : ''}`;

    $('huggingface').innerHTML = `
      <h2 class="sectionh" style="margin-top:0">HuggingFace</h2>
      <p class="hint">A new install downloads its starter models from
        <a href="https://huggingface.co/${esc(hf.starter_repo)}" target="_blank"
           rel="noopener">${esc(hf.starter_repo)}</a>. Link a repository of your own to
        each model below and the versions you train can be saved there from the
        Training page.</p>

      <div class="cluster-status">${account}</div>
      ${a.connected ? '' : `<p class="hint" style="margin:6px 0 0">Create a token at
        <a href="https://huggingface.co/settings/tokens" target="_blank"
           rel="noopener">huggingface.co/settings/tokens</a>. It is stored as this
        machine's HuggingFace login, not in the app's database.</p>`}

      <div class="cluster-grid">
        ${Object.keys(hf.repos).map((role) => `
          <label class="field block"><span>${esc(ROLE_LABELS[role] || role)} repository</span>
            <input class="input" style="width:100%" data-hfrepo="${esc(role)}"
                   value="${esc(hf.repos[role])}" placeholder="${esc(owner)}/qc-${esc(role)}">
            <span class="hint">owner/name. Created on first save if it does not exist.</span>
          </label>`).join('')}
      </div>
      <div class="cluster-row">
        <label class="pick"><input type="checkbox" id="hfPrivate" ${hf.private ? 'checked' : ''}>
          Create new repositories as private</label>
        <label class="pick"><input type="checkbox" id="hfAuto" ${hf.auto_push ? 'checked' : ''}>
          Save every newly trained version automatically</label>
      </div>
      <div class="cluster-row">
        <button class="btn primary" id="hfSave">Save HuggingFace settings</button>
      </div>`;

    $('hfLogin')?.addEventListener('click', async () => {
      const token = $('hfToken').value.trim();
      if (!token) { $('hfToken').focus(); return; }
      $('hfLogin').disabled = true;
      try {
        hf = await post('/api/hub/login', { token });
        toast(`Signed in to HuggingFace as ${hf.account.user}`);
        renderHub();
      } catch (e) { toast(e.message, true); $('hfLogin').disabled = false; }
    });
    $('hfLogout')?.addEventListener('click', async () => {
      if (!confirm('Sign this machine out of HuggingFace? This also signs out the '
        + 'hf command-line tool for this user.')) return;
      try { hf = await post('/api/hub/logout'); renderHub(); } catch (e) { toast(e.message, true); }
    });
    $('hfSave').addEventListener('click', async () => {
      const repos = {};
      document.querySelectorAll('[data-hfrepo]').forEach((el) => {
        repos[el.dataset.hfrepo] = el.value.trim();
      });
      try {
        hf = await post('/api/hub/config', {
          repos, private: $('hfPrivate').checked, auto_push: $('hfAuto').checked,
        });
        toast('HuggingFace settings saved');
        renderHub();
      } catch (e) { toast(e.message, true); }
    });
  }

  async function loadHub() {
    try {
      hf = await get('/api/hub/status?refresh=1');
      renderHub();
    } catch (e) { toast(e.message, true); }
  }

  load();
  loadCluster();
  loadHub();
})();
