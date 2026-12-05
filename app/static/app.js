// NeuroScan AI - lightbox page
(() => {
  const $ = (id) => document.getElementById(id);
  const els = {
    drop: $('dropzone'), file: $('file-input'),
    study: $('study'), studyDot: $('study-dot'), source: $('source'), orig: $('orig'),
    ovId: $('ov-id'), ovW: $('ov-w'), ovC: $('ov-c'), ovMag: $('ov-mag'), ovCam: $('ov-cam'),
    scan: $('scan-img'), heat: $('heat-img'), zoom: $('zoom'), grid: $('grid-overlay'),
    empty: $('frame-empty'), heatSwitch: $('heat-switch'),
    brightness: $('brightness'), contrast: $('contrast'), opacity: $('opacity'), opacityPill: $('opacity-pill'),
    invert: $('tool-invert'), gridBtn: $('tool-grid'), zoomBtn: $('tool-zoom'), camBtn: $('tool-cam'),
    run: $('run'), model: $('model'), cal: $('cal'), compare: $('compare'), compareLabel: $('compare-label'),
    status: $('status'), diagnosis: $('diagnosis'), distribution: $('distribution'), legend: $('dist-legend'),
    copy: $('copy-note'), save: $('save-report'),
  };
  const {threshold: THRESHOLD, classes: CLASSES} = window.NEUROSCAN;
  const session = window.NEUROSCAN_SESSION || {};
  const modelKeys = [...els.model.options].map((o) => o.value);

  const state = {
    source: null,   // {sample: 'file.jpg'} or {file: File}
    meta: null,     // {study, id, note} for the lightbox labels
    scanned: null,  // last /api/scan response
    stale: false,   // settings changed since the last scan
    invert: false, grid: false, zoom: 1, cam: true, heatIdx: 0, compare: false,
  };

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const pct = (p) => (p * 100).toFixed(1) + '%';
  const saveSession = () => {
    try { localStorage.setItem('neuroscan.session', JSON.stringify({...session, model: els.model.value})); } catch (e) {}
  };

  function formData() {
    const fd = new FormData();
    if (state.source.sample) fd.append('sample', state.source.sample);
    else fd.append('image', state.source.file);
    return fd;
  }

  async function post(url, fd) {
    const res = await fetch(url, {method: 'POST', body: fd});
    const data = await res.json().catch(() => ({error: `Server error (${res.status}).`}));
    if (!res.ok || data.error) throw new Error(data.error || `Server error (${res.status}).`);
    return data;
  }

  // ---------- importing a study ----------
  async function setSource(source, meta) {
    try {
      state.source = source;
      const data = await post('/api/preview', formData());
      state.meta = meta;
      state.scanned = null;
      state.stale = false;
      document.querySelectorAll('.cohort-item').forEach((b) => b.classList.toggle('selected', b.dataset.file === source.sample));
      els.scan.src = data.image;
      els.scan.hidden = false;
      els.empty.hidden = true;
      els.heat.hidden = true;
      els.heatSwitch.hidden = true;
      els.study.textContent = meta.study;
      els.studyDot.classList.add('live');
      els.source.textContent = meta.note.toUpperCase();
      els.orig.textContent = data.original + ' PX';
      els.ovId.textContent = '#' + meta.id;
      els.run.disabled = modelKeys.length === 0;
      setStatus('READY');
      showEmpty('Ready for analysis', 'Adjust the lightbox illumination if needed, then click <b>Run diagnostic scan</b> to classify the slice.');
      renderDistribution(null);
      updateTools();
      applyDisplay();
    } catch (err) {
      showError(err.message);
    }
  }

  els.file.addEventListener('change', () => {
    const f = els.file.files[0];
    if (f) importFile(f);
    els.file.value = '';
  });
  ['dragenter', 'dragover'].forEach((ev) => els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.remove('over'); }));
  els.drop.addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) importFile(e.dataTransfer.files[0]); });

  function importFile(f) {
    const stem = f.name.replace(/\.[^.]+$/, '').toUpperCase().replace(/[^A-Z0-9_-]+/g, '_').slice(0, 28);
    setSource({file: f}, {study: stem || 'UPLOAD', id: 'UPLOAD', note: 'upload'});
  }

  document.querySelectorAll('.cohort-item').forEach((b) => b.addEventListener('click', () =>
    setSource({sample: b.dataset.file}, {study: b.dataset.study, id: b.dataset.id, note: b.dataset.note})));

  // ---------- lightbox display ----------
  function applyDisplay() {
    // Live preview of the sliders; the server applies the same formula before the model sees the image
    const b = els.brightness.value / 100, c = els.contrast.value / 100;
    els.scan.style.filter = `contrast(${c}) brightness(${b})${state.invert ? ' invert(1)' : ''}`;
    els.ovW.textContent = els.brightness.value;
    els.ovC.textContent = els.contrast.value;
    els.zoom.style.transform = `scale(${state.zoom})`;
    els.ovMag.textContent = state.zoom.toFixed(1);
    els.grid.hidden = !state.grid;
    const camVisible = Boolean(state.scanned) && state.cam;
    els.heat.hidden = !camVisible;
    els.heat.style.opacity = els.opacity.value / 100;
    els.ovCam.textContent = !state.scanned ? '—' : state.cam ? `ON ${els.opacity.value}%` : 'OFF';
  }

  function updateTools() {
    els.invert.setAttribute('aria-pressed', state.invert);
    els.gridBtn.setAttribute('aria-pressed', state.grid);
    els.compare.setAttribute('aria-pressed', state.compare);
    els.camBtn.setAttribute('aria-pressed', Boolean(state.scanned) && state.cam);
    els.camBtn.disabled = !state.scanned;
    els.opacity.disabled = !state.scanned || !state.cam;
    els.opacityPill.classList.toggle('disabled', els.opacity.disabled);
    els.copy.disabled = els.save.disabled = !state.scanned || state.stale;
  }

  els.invert.addEventListener('click', () => { state.invert = !state.invert; updateTools(); applyDisplay(); });
  els.gridBtn.addEventListener('click', () => { state.grid = !state.grid; updateTools(); applyDisplay(); });
  els.zoomBtn.addEventListener('click', () => { state.zoom = state.zoom >= 2 ? 1 : state.zoom + .5; applyDisplay(); });
  els.camBtn.addEventListener('click', () => { state.cam = !state.cam; updateTools(); applyDisplay(); });

  function markStale() {
    if (!state.scanned || state.stale) return;
    state.stale = true;
    els.diagnosis.classList.add('is-stale');
    els.distribution.classList.add('is-stale');
    setStatus('SETTINGS CHANGED');
    updateTools();
  }

  for (const id of ['brightness', 'contrast']) {
    els[id].addEventListener('input', () => { $(id + '-out').textContent = els[id].value + '%'; markStale(); applyDisplay(); });
  }
  els.opacity.addEventListener('input', () => { $('opacity-out').textContent = els.opacity.value + '%'; applyDisplay(); });

  function onModelChange() {
    const opt = els.model.selectedOptions[0];
    els.cal.textContent = opt && opt.dataset.clahe === '1' ? 'CLAHE' : 'NONE';
    const partner = els.model.value === 'baseline' ? 'final' : 'baseline';
    els.compare.title = `Also run the ${partner === 'final' ? 'final (05)' : 'baseline (03)'} model and compare`;
    els.compare.disabled = !modelKeys.includes(partner);
    if (els.compare.disabled) state.compare = false;
    updateTools();
  }
  els.model.addEventListener('change', () => { onModelChange(); saveSession(); markStale(); });
  els.compare.addEventListener('click', () => { state.compare = !state.compare; updateTools(); markStale(); });
  if (session.model && modelKeys.includes(session.model)) els.model.value = session.model;
  onModelChange();

  // ---------- running the scan ----------
  els.run.addEventListener('click', async () => {
    if (!state.source) return;
    const fd = formData();
    fd.append('model', els.model.value);
    fd.append('brightness', els.brightness.value);
    fd.append('contrast', els.contrast.value);
    fd.append('compare', state.compare ? '1' : '0');
    els.run.disabled = true;
    els.run.classList.add('busy');
    els.run.querySelector('.run-label').textContent = 'Analysing…';
    setStatus('ANALYSING');
    try {
      const data = await post('/api/scan', fd);
      state.scanned = data;
      state.stale = false;
      state.cam = true;
      els.diagnosis.classList.remove('is-stale');
      els.distribution.classList.remove('is-stale');
      setStatus(`COMPLETE · ${data.results.reduce((t, r) => t + r.ms, 0)} MS`);
      showHeat(0);
      renderSwitch(data.results);
      renderDiagnosis(data);
      renderDistribution(data);
      updateTools();
      applyDisplay();
    } catch (err) {
      setStatus('ERROR');
      showError(err.message);
    } finally {
      els.run.disabled = false;
      els.run.classList.remove('busy');
      els.run.querySelector('.run-label').textContent = 'Run diagnostic scan';
    }
  });

  function showHeat(i) {
    state.heatIdx = i;
    els.heat.src = state.scanned.results[i].heatmap;
    els.heatSwitch.querySelectorAll('button').forEach((b, j) => b.classList.toggle('active', i === j));
  }

  function renderSwitch(results) {
    els.heatSwitch.hidden = results.length < 2;
    els.heatSwitch.innerHTML = results.map((r) => `<button type="button">${esc(r.short)}</button>`).join('');
    els.heatSwitch.querySelectorAll('button').forEach((b, i) => b.addEventListener('click', () => showHeat(i)));
    els.heatSwitch.querySelector('button')?.classList.add('active');
  }

  // ---------- right column ----------
  function setStatus(text) { els.status.textContent = text; }

  function showEmpty(title, body) {
    els.diagnosis.classList.remove('is-stale');
    els.diagnosis.innerHTML = `<div class="empty-state">
      <span class="icon-chip icon-chip-lg"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h5V7h4v10h4v-5h5"/></svg></span>
      <div class="serif empty-title">${title}</div><div class="empty-sub">${body}</div></div>`;
  }

  function showError(msg) {
    els.diagnosis.innerHTML = `<div class="error">${esc(msg)}</div>`;
  }

  function renderDiagnosis(data) {
    const [main, other] = data.results;
    let html = `<div class="dx-label">Predicted class · ${esc(main.short)}</div>
      <div class="dx-class serif">${esc(main.top_nice)}</div>
      <div class="dx-conf"><span>Model confidence</span><b>${pct(main.confidence)}</b></div>
      <div class="meter"><div style="width:${(main.confidence * 100).toFixed(1)}%"></div></div>
      <div class="dx-chips">`;
    if (data.truth) {
      html += data.truth.cls === main.top
        ? `<span class="chip-status good">✓ Matches the true label</span>`
        : `<span class="chip-status bad">✗ True label: ${esc(data.truth.nice)}</span>`;
    }
    if (data.clahe) html += `<span class="chip-status neutral">CLAHE input</span>`;
    html += `</div>`;
    if (main.review) {
      html += `<div class="flag"><span aria-hidden="true">⚠</span><span>Confidence below ${THRESHOLD}%. In a clinical
        workflow this slice would be referred for radiologist review.</span></div>`;
    }
    if (other) {
      const agree = other.top === main.top;
      html += `<div class="dx-compare"><div><div class="who">Second opinion · ${esc(other.short)}</div>
        <div class="what">${esc(other.top_nice)} <span class="mono" style="font-size:13px;color:var(--muted)">${pct(other.confidence)}</span></div></div>
        <span class="chip-status ${agree ? 'good' : 'warn'}">${agree ? 'Models agree' : 'Models disagree'}</span></div>`;
    }
    els.diagnosis.innerHTML = html;
  }

  function renderDistribution(data) {
    const [main, other] = data ? data.results : [];
    const prob = (r, cls) => r.probs.find((p) => p.cls === cls).p;
    els.legend.innerHTML = other
      ? `<span class="legend"><span><i style="background:var(--navy)"></i>${esc(main.short.replace(/ \(.*/, ''))}</span><span><i style="background:#a9b9d0"></i>${esc(other.short.replace(/ \(.*/, ''))}</span></span>`
      : 'SOFTMAX';
    els.distribution.classList.remove('is-stale');
    els.distribution.innerHTML = CLASSES.map(({cls, nice}) => {
      if (!main) {
        return `<div class="dist-row idle"><div class="dist-top"><span>${nice}</span><b>–</b></div><div class="track-bar"><div style="width:0"></div></div></div>`;
      }
      const p = prob(main, cls);
      return `<div class="dist-row${cls === main.top ? ' top' : ''}">
        <div class="dist-top"><span>${nice}</span><b>${pct(p)}${other ? ` <span style="color:var(--faint)">/ ${pct(prob(other, cls))}</span>` : ''}</b></div>
        <div class="track-bar"><div style="width:${(p * 100).toFixed(1)}%"></div></div>
        ${other ? `<div class="track-bar secondary"><div style="width:${(prob(other, cls) * 100).toFixed(1)}%"></div></div>` : ''}
      </div>`;
    }).join('');
  }
  renderDistribution(null);

  // ---------- note + report ----------
  function noteText() {
    const d = state.scanned, [main, other] = d.results;
    const lines = [
      'NeuroScan AI · research prototype, not for clinical use',
      `Clinician: ${document.querySelector('[data-doctor]').textContent} (${document.querySelector('[data-division]').textContent})`,
      `Date: ${new Date().toLocaleString()}`,
      `Study: ${state.meta.study} (#${state.meta.id}, ${state.meta.note})`,
      `Model: ${main.name}${d.clahe ? ' · CLAHE input' : ''}`,
      `Display: backlight ${els.brightness.value}% · contrast ${els.contrast.value}%`,
      '',
      `Primary finding: ${main.top_nice} (confidence ${pct(main.confidence)})`,
      'Class probabilities: ' + CLASSES.map(({cls, nice}) => `${nice} ${pct(main.probs.find((p) => p.cls === cls).p)}`).join(', '),
    ];
    if (d.truth) lines.push(`Reference label: ${d.truth.nice} (${d.truth.cls === main.top ? 'match' : 'mismatch'})`);
    if (main.review) lines.push(`Flag: confidence below ${THRESHOLD}%, refer for radiologist review.`);
    if (other) lines.push(`Second opinion (${other.short}): ${other.top_nice} (${pct(other.confidence)}), ${other.top === main.top ? 'agrees' : 'disagrees'}.`);
    return lines.join('\n');
  }

  els.copy.addEventListener('click', async () => {
    const label = els.copy.querySelector('span');
    try {
      await navigator.clipboard.writeText(noteText());
      label.textContent = 'Copied ✓';
    } catch (e) {
      label.textContent = 'Copy failed';
    }
    setTimeout(() => { label.textContent = 'Copy clinical note'; }, 1600);
  });

  els.save.addEventListener('click', () => {
    const W = 1400, H = 760, S = 640, pad = 60;
    const cv = Object.assign(document.createElement('canvas'), {width: W, height: H});
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#fbfbfa'; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#111316'; ctx.fillRect(pad, pad, S, S);
    ctx.filter = els.scan.style.filter;
    ctx.drawImage(els.scan, pad, pad, S, S);
    ctx.filter = 'none';
    if (!els.heat.hidden) {
      ctx.globalAlpha = els.opacity.value / 100;
      ctx.drawImage(els.heat, pad, pad, S, S);
      ctx.globalAlpha = 1;
    }
    const x = pad * 2 + S;
    let y = pad + 10;
    const text = (t, font, color, gap) => { ctx.font = font; ctx.fillStyle = color; ctx.fillText(t, x, y); y += gap; };
    text('NEUROSCAN AI · DIAGNOSTIC REPORT', '600 15px Manrope, sans-serif', '#8790a0', 50);
    const main = state.scanned.results[0];
    text(main.top_nice, '600 54px Newsreader, Georgia, serif', '#152b4a', 40);
    text(`Confidence ${pct(main.confidence)}`, '500 20px Manrope, sans-serif', '#4a5465', 44);
    for (const {cls, nice} of CLASSES) {
      const p = main.probs.find((q) => q.cls === cls).p;
      text(nice, '500 17px Manrope, sans-serif', '#4a5465', 12);
      ctx.fillStyle = '#eef0f3'; ctx.fillRect(x, y, 520, 10);
      ctx.fillStyle = cls === main.top ? '#1f3a60' : '#3b5f91'; ctx.fillRect(x, y, 520 * p, 10);
      ctx.font = '500 15px JetBrains Mono, monospace'; ctx.fillStyle = '#131826'; ctx.fillText(pct(p), x + 540, y + 10);
      y += 42;
    }
    y += 10;
    noteText().split('\n').slice(1, 6).forEach((l) => text(l, '400 15px Manrope, sans-serif', '#4a5465', 24));
    y = H - pad + 10;
    text('Research prototype, not a medical device.', '400 13px Manrope, sans-serif', '#8790a0', 0);
    const a = document.createElement('a');
    a.download = `neuroscan_${state.meta.study.toLowerCase()}.png`;
    a.href = cv.toDataURL('image/png');
    a.click();
  });

  updateTools();
  applyDisplay();
})();
