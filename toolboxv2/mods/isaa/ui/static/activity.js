/**
 * Activity area beside the chat: tasks, notes, sub-agents, jobs.
 * Live data arrives through Store.emit('live', data) (app.js); jobs and sub-agent details are fetched here.
 */
(function () {
  'use strict';

  window.ISAA.texts({
    'Hier stehen die neuesten {0} von {1}.': 'Showing the newest {0} of {1}.',
    'Jobs stehen rechts neben jedem geöffneten Chat.': 'Jobs are shown to the right of every open chat.',
    'Aktivität': 'Activity',
    'Schließen': 'Close',
    'Aufgaben': 'Tasks',
    'Notizen': 'Notes',
    'Wird geladen…': 'Loading…',
    'Der Agent ist noch nicht geladen.': 'The agent is not loaded yet.',
    'Laden': 'Load',
    'Noch keine Aufgabenliste. Der Agent legt sie bei größeren Aufgaben an.': 'No task list yet. The agent creates one for larger tasks.',
    'Noch keine Notizen.': 'No notes yet.',
    'Noch keine Sub-Agents in diesem Chat.': 'No sub-agents in this chat yet.',
    'Keine Sub-Agents mit diesem Filter.': 'No sub-agents match this filter.',
    'Noch keine Jobs. Ein Job führt eine Aufgabe zeitgesteuert aus.': 'No jobs yet. A job runs a task on a schedule.',
    'Jetzt': 'Now',
    'Als Nächstes': 'Next',
    '{0} erledigt': '{0} done',
    'Fortschritt {0}': 'Progress of {0}',
    'Erkenntnisse': 'Findings',
    'Offen': 'Open',
    'Bearbeiten': 'Edit',
    'Wartet': 'Waiting',
    'Läuft': 'Running',
    'Fertig': 'Finished',
    'Fehlgeschlagen': 'Failed',
    'Schrittlimit': 'Step limit',
    'Pausiert': 'Paused',
    'Bericht an den Hauptagenten': 'Report to the main agent',
    'Von dir gestoppt': 'Stopped by you',
    'Vom Hauptagenten gestoppt': 'Stopped by the main agent',
    'Der Chat wurde zurückgesetzt': 'The chat was rolled back',
    'Ohne Antwort beendet': 'Ended without an answer',
    'Der Sub-Agent konnte die Aufgabe nach eigener Angabe nicht abschließen': 'The sub-agent reported that it could not finish the task',
    'Schrittlimit nach {0} Schritten erreicht': 'Step limit reached after {0} steps',
    'Verloren (Prozess beendet)': 'Lost (process ended)',
    'Laufend': 'Running',
    'Beendet': 'Finished',
    'Probleme': 'Problems',
    'Schritte {0}/{1}': 'Steps {0}/{1}',
    'Tokens {0}/{1}': 'Tokens {0}/{1}',
    'Stoppen': 'Stop',
    'Fortsetzen': 'Resume',
    '{0} weitere anzeigen': 'Show {0} more',
    'Zurück': 'Back',
    'Abbrechen': 'Cancel',
    'Diesen Sub-Agent stoppen? Was er bisher geschrieben hat, bleibt erhalten.': 'Stop this sub-agent? What it has written so far is kept.',
    'Hinweis für den Sub-Agent (optional). Er bekommt 20 weitere Schritte.': 'Hint for the sub-agent (optional). It gets 20 more steps.',
    'Sub-Agent wird gestoppt': 'Stopping the sub-agent',
    'Sub-Agent läuft weiter': 'Sub-agent resumed',
    'Auftrag': 'Task',
    'Grund': 'Reason',
    'Ergebnis': 'Result',
    'Zusammenfassung': 'Summary',
    'Dateien': 'Files',
    'Verlauf': 'History',
    'Noch keine Schritte.': 'No steps yet.',
    'Schritt {0}': 'Step {0}',
    'Aufruf': 'Call',
    'Antwort': 'Response',
    'Text': 'Text',
    'Fehler': 'Error',
    'Warnung': 'Warning',
    '+ Neuer Job': '+ New job',
    'Neuer Job': 'New job',
    'Nächster Lauf {0}': 'Next run {0}',
    'Kein nächster Lauf geplant': 'No next run scheduled',
    'fällig': 'due',
    'in {0}': 'in {0}',
    'Noch nie gelaufen': 'Never ran',
    'Zuletzt: {0}': 'Last: {0}',
    'erfolgreich': 'succeeded',
    'fehlgeschlagen': 'failed',
    'Zeitüberschreitung': 'timed out',
    '{0} Läufe, {1} Fehler': '{0} runs, {1} failed',
    'Aktiv': 'Active',
    'Abgeschaltet': 'Disabled',
    'Abgelaufen': 'Expired',
    'Schritt {0}, Kontext {1} %': 'Step {0}, context {1} %',
    'Jetzt starten': 'Start now',
    'Pausieren': 'Pause',
    'Löschen': 'Delete',
    'Details': 'Details',
    'Job „{0}“ wirklich löschen?': 'Really delete job “{0}”?',
    'Job gestartet': 'Job started',
    'Job pausiert': 'Job paused',
    'Job läuft wieder nach Plan': 'Job resumed',
    'Job gelöscht': 'Job deleted',
    'Job angelegt': 'Job created',
    'Auslöser': 'Trigger',
    'Sitzung': 'Session',
    'Zeitlimit': 'Time limit',
    'Tool-Aufrufe': 'Tool calls',
    'Name': 'Name',
    'Agent': 'Agent',
    'Aufgabe': 'Task',
    'Alle paar Minuten': 'Every few minutes',
    'Zu einem festen Zeitpunkt': 'At a fixed time',
    'Nach Cron-Plan': 'Cron schedule',
    'Abstand in Minuten': 'Interval in minutes',
    'Zeitpunkt': 'Date and time',
    'Cron-Ausdruck (5 Felder)': 'Cron expression (5 fields)',
    'Zeitlimit in Sekunden': 'Time limit in seconds',
    'Anlegen': 'Create',
    'Bitte einen Namen eingeben.': 'Please enter a name.',
    'Bitte einen Agenten wählen.': 'Please choose an agent.',
    'Bitte die Aufgabe beschreiben.': 'Please describe the task.',
    'Der Abstand muss eine ganze Zahl ab 1 Minute sein.': 'The interval must be a whole number of at least 1 minute.',
    'Der Zeitpunkt muss in der Zukunft liegen.': 'The date and time must be in the future.',
    'Der Cron-Ausdruck braucht genau 5 Felder, z. B. 0 8 * * 1-5.': 'The cron expression needs exactly 5 fields, e.g. 0 8 * * 1-5.',
    'Das Zeitlimit muss eine ganze Zahl ab 10 Sekunden sein.': 'The time limit must be a whole number of at least 10 seconds.',
    'Er läuft gerade nicht.': 'It is not running.',
    'Er lässt sich nicht fortsetzen.': 'It cannot be resumed.',
    'Nicht gefunden.': 'Not found.',
    'Der Job-Planer ist nicht verfügbar.': 'The job scheduler is not available.',
    'Der Job-Planer läuft nicht.': 'The job scheduler is not running.',
    'Diesen Agenten gibt es nicht.': 'There is no such agent.',
    'Diesen Auslöser kennt der Server nicht.': 'The server does not know this trigger.',
    'Cron-Pläne sind auf dem Server nicht verfügbar (croniter fehlt).': 'Cron schedules are not available on the server (croniter is missing).',
    'Der Cron-Ausdruck ist ungültig.': 'The cron expression is invalid.',
    'Der Zeitpunkt ist ungültig.': 'The date and time are invalid.',
    'Diesen Job gibt es nicht mehr.': 'This job no longer exists.',
    'Der Job ist nicht aktiv.': 'The job is not active.',
    'Der Job ist nicht pausiert.': 'The job is not paused.',
    'Der Job läuft schon.': 'The job is already running.',
    'Der Server ist nicht erreichbar.': 'The server cannot be reached.',
    'Nicht angemeldet oder kein Zugriff.': 'Not signed in or no access.',
    'Serverfehler ({0})': 'Server error ({0})',
    '{0} Sub-Agents laufen': '{0} sub-agents running',
  });

  const Store = window.ISAA.Store;
  const PAGE = 50;
  const WIDE = 1100;

  const area = document.getElementById('activity');
  const toggle = document.getElementById('activity-toggle');
  const badge = document.getElementById('activity-count');
  const body = document.querySelector('.isaa-body');

  function stored(key, def) {
    try {
      const v = localStorage.getItem('isaa.activity.' + key);
      return v === null ? def : JSON.parse(v);
    } catch (e) { console.warn('[activity] stored value unreadable', key, e); return def; }
  }
  function store(key, val) {
    try { localStorage.setItem('isaa.activity.' + key, JSON.stringify(val)); }
    catch (e) { console.warn('[activity] cannot store', key, e); }
  }

  const sections = Object.assign({ tasks: true, notes: true, agents: true, jobs: true }, stored('sections', {}));
  let wideOpen = stored('open', true);
  let narrowOpen = false;
  let chatId = Store.activeChatId;
  let live = null;          // last /live answer of this chat
  let jobs = null;
  let filter = null;        // 'running' | 'finished' | 'problem'
  let limit = PAGE;
  let detail = null;        // open sub-agent
  const folds = new Map();  // key -> opened by the user (true/false)
  const busy = new Set();   // ids with a request in flight
  const painted = {};       // section -> JSON of what it shows

  // ============================================================================
  // HELPERS
  // ============================================================================

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  }

  async function api(method, path, payload) {
    let r;
    try {
      r = await fetch(path, {
        method, credentials: 'same-origin',
        headers: payload ? { 'Content-Type': 'application/json' } : {},
        body: payload ? JSON.stringify(payload) : undefined,
      });
    } catch (e) {
      console.warn('[activity]', method, path, e);
      throw new Error(T`Der Server ist nicht erreichbar.`);
    }
    let data = null;
    try { data = await r.json(); } catch (e) { console.warn('[activity] no JSON from', path, e); }
    if (!r.ok || data === null) throw new Error(errorText(data && data.error, r.status));
    return data;
  }

  function errorText(code, status) {
    const known = {
      not_running: () => T`Er läuft gerade nicht.`,
      not_resumable: () => T`Er lässt sich nicht fortsetzen.`,
      not_found: () => T`Nicht gefunden.`,
      'Not found': () => T`Nicht gefunden.`,
      name_required: () => T`Bitte einen Namen eingeben.`,
      agent_required: () => T`Bitte einen Agenten wählen.`,
      unknown_agent: () => T`Diesen Agenten gibt es nicht.`,
      query_required: () => T`Bitte die Aufgabe beschreiben.`,
      unknown_trigger_type: () => T`Diesen Auslöser kennt der Server nicht.`,
      invalid_interval: () => T`Der Abstand muss eine ganze Zahl ab 1 Minute sein.`,
      invalid_datetime: () => T`Der Zeitpunkt ist ungültig.`,
      datetime_in_past: () => T`Der Zeitpunkt muss in der Zukunft liegen.`,
      invalid_cron: () => T`Der Cron-Ausdruck ist ungültig.`,
      cron_unavailable: () => T`Cron-Pläne sind auf dem Server nicht verfügbar (croniter fehlt).`,
      invalid_timeout: () => T`Das Zeitlimit muss eine ganze Zahl ab 10 Sekunden sein.`,
      no_scheduler: () => T`Der Job-Planer ist nicht verfügbar.`,
      scheduler_stopped: () => T`Der Job-Planer läuft nicht.`,
      no_such_job: () => T`Diesen Job gibt es nicht mehr.`,
      not_active: () => T`Der Job ist nicht aktiv.`,
      not_paused: () => T`Der Job ist nicht pausiert.`,
      already_running: () => T`Der Job läuft schon.`,
    };
    if (code && Object.prototype.hasOwnProperty.call(known, code)) return known[code]();
    if (code) return String(code);
    if (status === 401 || status === 403) return T`Nicht angemeldet oder kein Zugriff.`;
    if (status === 404) return T`Nicht gefunden.`;
    return T`Serverfehler (${status})`;
  }

  const lastPollError = {};
  function fail(e, poll) {
    // a poll that keeps failing the same way shows one toast, not one every few seconds
    if (poll && lastPollError[poll] === e.message) return;
    if (poll) lastPollError[poll] = e.message;
    window.ISAA.UI.toast(e.message, 'error');
  }

  /** Update `a` to look like `b`, keeping every node that can be kept: clicks, focus, selection and scroll survive. */
  function morph(a, b) {
    if (a.nodeType !== b.nodeType || a.nodeName !== b.nodeName) { a.replaceWith(b); return; }
    if (a.nodeType === 3) { if (a.data !== b.data) a.data = b.data; return; }
    if (a.nodeType !== 1) return;
    for (const { name } of Array.from(a.attributes)) if (!b.hasAttribute(name)) a.removeAttribute(name);
    for (const { name, value } of Array.from(b.attributes)) if (a.getAttribute(name) !== value) a.setAttribute(name, value);
    morphChildren(a, b);
  }
  function morphChildren(a, b) {
    const keyed = new Map();
    for (const el of a.children) if (el.dataset.key) keyed.set(el.dataset.key, el);
    let cur = a.firstChild;
    for (const next of Array.from(b.childNodes)) {
      const key = next.nodeType === 1 && next.dataset.key;
      const match = key ? keyed.get(key) : (cur && !(cur.dataset && cur.dataset.key) ? cur : null);
      if (!match) { a.insertBefore(next, cur); continue; }
      if (match === cur) cur = cur.nextSibling;
      else a.insertBefore(match, cur);
      morph(match, next);
    }
    while (cur) { const gone = cur; cur = cur.nextSibling; gone.remove(); }
  }
  function paint(el, html) {
    const t = document.createElement('template');
    t.innerHTML = html;
    morphChildren(el, t.content);
    tick();
  }

  // ---------- markdown from the agent: parsed, then rebuilt from an allowlist ----------
  const TAGS = new Set('P BR H1 H2 H3 H4 H5 H6 UL OL LI CODE PRE EM STRONG DEL A BLOCKQUOTE HR TABLE THEAD TBODY TR TH TD'.split(' '));
  const DROP = new Set('SCRIPT STYLE IFRAME OBJECT EMBED TEMPLATE NOSCRIPT SVG MATH LINK META BASE TITLE TEXTAREA SELECT'.split(' '));
  const mdCache = new Map();

  function safeUrl(href) {
    try { return ['http:', 'https:', 'mailto:'].includes(new URL(href, location.href).protocol); }
    catch (e) { console.warn('[activity] bad link', e); return false; }
  }
  function cleanInto(src, out) {
    for (const node of src.childNodes) {
      if (node.nodeType === 3) { out.appendChild(document.createTextNode(node.data)); continue; }
      if (node.nodeType !== 1) continue;
      const tag = node.nodeName.toUpperCase();
      if (DROP.has(tag)) continue;
      if (tag === 'IMG') { out.appendChild(document.createTextNode(node.getAttribute('alt') || '')); continue; }
      if (tag === 'INPUT') { out.appendChild(document.createTextNode(node.hasAttribute('checked') ? '☑ ' : '☐ ')); continue; }
      if (!TAGS.has(tag)) { cleanInto(node, out); continue; }
      const el = document.createElement(tag);
      const href = tag === 'A' && node.getAttribute('href');
      if (href && safeUrl(href)) {
        el.setAttribute('href', href);
        el.setAttribute('target', '_blank');
        el.setAttribute('rel', 'noopener noreferrer');
      }
      cleanInto(node, el);
      out.appendChild(el);
    }
  }
  function markdown(text) {
    if (!(window.marked && window.marked.parse)) return `<pre class="act-plain">${esc(text)}</pre>`;
    let html = mdCache.get(text);
    if (html === undefined) {
      const out = document.createElement('div');
      cleanInto(new DOMParser().parseFromString(window.marked.parse(String(text)), 'text/html').body, out);
      html = out.innerHTML;
      if (mdCache.size > 100) mdCache.clear();
      mdCache.set(text, html);
    }
    return html;
  }

  // ---------- time and numbers ----------
  const now = () => Date.now() / 1000;
  function span(sec) {
    sec = Math.max(0, Math.round(sec));
    if (sec < 60) return `${sec} s`;
    if (sec < 3600) return `${Math.floor(sec / 60)} min ${String(sec % 60).padStart(2, '0')} s`;
    if (sec < 172800) return `${Math.floor(sec / 3600)} h ${String(Math.floor(sec % 3600 / 60)).padStart(2, '0')} min`;
    return `${Math.floor(sec / 86400)} d`;
  }
  function until(ts) {
    const sec = ts - now();
    if (sec <= 0) return T`fällig`;
    const rough = sec < 90 ? `${Math.round(sec)} s` : sec < 5400 ? `${Math.round(sec / 60)} min`
      : sec < 172800 ? `${Math.round(sec / 3600)} h` : `${Math.round(sec / 86400)} d`;
    return T`in ${rough}`;
  }
  function num(n) {
    n = n || 0;
    return n < 1000 ? String(n) : `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}k`;
  }
  /** Running times change the text of their own node only. */
  function tick() {
    area.querySelectorAll('[data-since]').forEach(el => {
      const text = span(now() - el.dataset.since);
      if (el.textContent !== text) el.textContent = text;
    });
    area.querySelectorAll('[data-until]').forEach(el => {
      const text = until(+el.dataset.until);
      const full = el.dataset.wrap ? T`Nächster Lauf ${text}` : text;
      if (el.textContent !== full) el.textContent = full;
    });
  }

  // ============================================================================
  // SKELETON
  // ============================================================================

  const TITLES = { tasks: () => T`Aufgaben`, notes: () => T`Notizen`, agents: () => 'Sub-Agents', jobs: () => 'Jobs' };

  area.setAttribute('aria-label', T`Aktivität`);
  area.innerHTML = `
    <header class="act-head">
      <h2>${esc(T`Aktivität`)}</h2>
      <button type="button" class="act-close" data-act="close" aria-label="${esc(T`Schließen`)}" title="${esc(T`Schließen`)}">✕</button>
    </header>
    <div class="act-scroll">
      ${Object.keys(TITLES).map(id => `
        <section class="act-sec" data-sec="${id}">
          <h3><button type="button" class="act-sec-head" data-act="section" data-id="${id}" aria-expanded="${!!sections[id]}" aria-controls="act-body-${id}">
            <span class="act-chev" aria-hidden="true"></span><span class="act-sec-title">${esc(TITLES[id]())}</span><span class="act-count" data-count="${id}"></span>
          </button></h3>
          <div class="act-sec-body" id="act-body-${id}"${sections[id] ? '' : ' hidden'}></div>
        </section>`).join('')}
    </div>
    <div class="act-detail" hidden></div>`;
  const bodyOf = (id) => area.querySelector(`#act-body-${id}`);
  const detailBox = area.querySelector('.act-detail');

  function setCount(id, text) {
    const el = area.querySelector(`[data-count="${id}"]`);
    if (el.textContent !== text) el.textContent = text;
  }
  function section(id, data, count, html) {
    setCount(id, count);
    const sig = JSON.stringify(data);
    if (painted[id] === sig) return;
    painted[id] = sig;
    paint(bodyOf(id), html());
  }
  const empty = (text) => `<p class="act-empty">${esc(text)}</p>`;
  function notReady() {
    if (!live) return empty(T`Wird geladen…`);
    return `<div class="act-empty"><p>${esc(T`Der Agent ist noch nicht geladen.`)}</p><button type="button" class="act-btn" data-act="load" data-fkey="load">${esc(T`Laden`)}</button></div>`;
  }
  const isOpen = (key, def) => folds.has(key) ? folds.get(key) : def;
  const fold = (key, open, label, extra) => `<button type="button" class="act-fold" data-act="fold" data-id="${esc(key)}" aria-expanded="${open}"><span class="act-chev" aria-hidden="true"></span>${label}${extra || ''}</button>`;

  // ============================================================================
  // TASKS + NOTES
  // ============================================================================

  function paintTasks() {
    const all = (live && live.notes) || [];
    const notes = all.filter(n => (n.items && n.items.length) || n.active || n.next);
    const done = notes.reduce((s, n) => s + (n.done || 0), 0);
    const total = notes.reduce((s, n) => s + (n.total || 0), 0);
    const state = notes.map((n, i) => [isOpen('task:' + n.path, i === 0), isOpen('done:' + n.path, false)]);
    section('tasks', [!!live, live && live.loaded, notes, state], total ? `${done}/${total}` : '', () => {
      if (!live || (!live.loaded && !notes.length)) return notReady();
      if (!notes.length) return empty(T`Noch keine Aufgabenliste. Der Agent legt sie bei größeren Aufgaben an.`);
      return notes.map((n, i) => {
        const [open, showDone] = state[i];
        const item = (x) => `<li class="${x.done ? 'is-done' : ''}"><span class="act-box" aria-hidden="true">${x.done ? '☑' : '☐'}</span><span>${esc(x.text)}</span></li>`;
        const todo = (n.items || []).filter(x => !x.done);
        const finished = (n.items || []).filter(x => x.done);
        const pct = n.total ? Math.round(100 * n.done / n.total) : 0;
        return `<div class="act-folder" data-key="${esc(n.path)}">
          ${fold('task:' + n.path, open, `<span class="act-name">${esc(n.name)}</span>`, `<span class="act-num">${n.done || 0}/${n.total || 0}</span>`)}
          <div class="act-progress" role="progressbar" aria-label="${esc(T`Fortschritt ${n.name}`)}" aria-valuemin="0" aria-valuemax="${n.total || 0}" aria-valuenow="${n.done || 0}"><span style="width:${pct}%"></span></div>
          ${!open ? '' : `
            ${n.active ? `<p class="act-next is-now"><strong>${esc(T`Jetzt`)}</strong> ${esc(n.active)}</p>` : ''}
            ${n.next ? `<p class="act-next"><strong>${esc(T`Als Nächstes`)}</strong> ${esc(n.next)}</p>` : ''}
            <ul class="act-items">${todo.map(item).join('')}</ul>
            ${finished.length ? fold('done:' + n.path, showDone, esc(T`${finished.length} erledigt`)) : ''}
            ${showDone ? `<ul class="act-items">${finished.map(item).join('')}</ul>` : ''}`}
        </div>`;
      }).join('');
    });
  }

  function paintNotes() {
    const notes = ((live && live.notes) || []).filter(n => n.findings || n.open);
    const state = notes.map((n, i) => isOpen('note:' + n.path, i === 0));
    const texts = notes.map(n => [n.path, n.name, n.findings, n.open, n.files]);
    section('notes', [!!live, live && live.loaded, texts, state, !!window.marked], notes.length ? String(notes.length) : '', () => {
      if (!live || (!live.loaded && !notes.length)) return notReady();
      if (!notes.length) return empty(T`Noch keine Notizen.`);
      return notes.map((n, i) => {
        const block = (kind, title) => {
          if (!n[kind]) return '';
          const file = n.files && n.files[kind];
          return `<div class="act-note" data-key="${kind}">
            <div class="act-note-head"><h4>${esc(title)}</h4>${file ? `<button type="button" class="act-link" data-act="file" data-path="${esc(file)}">${esc(T`Bearbeiten`)}</button>` : ''}</div>
            <div class="act-md act-clip" tabindex="0">${markdown(n[kind])}</div>
          </div>`;
        };
        return `<div class="act-folder" data-key="${esc(n.path)}">
          ${fold('note:' + n.path, state[i], `<span class="act-name">${esc(n.name)}</span>`)}
          ${state[i] ? block('findings', T`Erkenntnisse`) + block('open', T`Offen`) : ''}
        </div>`;
      }).join('');
    });
  }

  // ============================================================================
  // SUB-AGENTS
  // ============================================================================

  const STATUS = {
    pending: ['○', () => T`Wartet`], running: ['▶', () => T`Läuft`], completed: ['✓', () => T`Fertig`],
    failed: ['✕', () => T`Fehlgeschlagen`], max_iterations: ['⚠', () => T`Schrittlimit`],
    paused: ['⏸', () => T`Pausiert`], lost: ['⚠', () => T`Verloren (Prozess beendet)`],
  };
  const GROUPS = {
    running: [['running', 'pending'], () => T`Laufend`],
    finished: [['completed'], () => T`Beendet`],
    problem: [['failed', 'max_iterations', 'paused', 'lost'], () => T`Probleme`],
  };
  // The model reads these reasons too, so the server keeps them in English.
  const REASONS = {
    'stopped by the user': () => T`Von dir gestoppt`,
    'stopped by the main agent': () => T`Vom Hauptagenten gestoppt`,
    'the chat was rolled back': () => T`Der Chat wurde zurückgesetzt`,
    'the engine ended without an answer': () => T`Ohne Antwort beendet`,
    'the sub-agent itself reported that it could not finish (success=false)': () => T`Der Sub-Agent konnte die Aufgabe nach eigener Angabe nicht abschließen`,
  };
  function reasonText(reason) {
    const limit = /^iteration limit reached after (\d+) iterations$/.exec(reason);
    if (limit) return T`Schrittlimit nach ${limit[1]} Schritten erreicht`;
    return REASONS[reason] ? REASONS[reason]() : reason;
  }
  const isRunning = (a) => GROUPS.running[0].includes(a.status);
  function statusChip(status) {
    const [icon, word] = STATUS[status] || ['•', () => status];
    return `<span class="act-status" data-status="${esc(status)}"><span aria-hidden="true">${icon}</span> ${esc(word())}</span>`;
  }
  function timeOf(a) {
    if (!a.started_at) return '';
    if (a.status === 'running') return `<span data-since="${+a.started_at}"></span>`;
    return a.completed_at ? `<span>${span(a.completed_at - a.started_at)}</span>` : '';
  }
  function metaOf(a) {
    return `<span>${esc(T`Schritte ${a.iterations_used || 0}/${a.max_iterations || '–'}`)}</span>
      <span>${esc(T`Tokens ${num(a.tokens_used)}/${a.token_budget ? num(a.token_budget) : '–'}`)}</span>${timeOf(a)}`;
  }
  function agentButtons(a) {
    const off = busy.has(a.id) ? ' disabled' : '';
    const one = (act, label, cls) => `<button type="button" class="act-btn ${cls}" data-act="${act}" data-id="${esc(a.id)}" data-fkey="${act}"${off}>${esc(label)}</button>`;
    return (a.status === 'running' ? one('stop', T`Stoppen`, 'is-danger') : '')
      + (a.resumable ? one('resume', T`Fortsetzen`, '') : '');
  }

  function paintAgents() {
    const all = (live && live.sub_agents) || [];
    const running = all.filter(a => a.status === 'running').length;
    badge.textContent = String(running);
    badge.hidden = !running;
    const base = toggle.title || T`Aktivität ein- oder ausblenden`;
    toggle.setAttribute('aria-label', running ? `${base}, ${T`${running} Sub-Agents laufen`}` : base);
    section('agents', [!!live, all, live && live.sub_agents_total, filter, limit, Array.from(busy)], all.length ? String(Math.max(all.length, live.sub_agents_total || 0)) : '', () => {
      if (!live) return empty(T`Wird geladen…`);
      if (!all.length) return empty(T`Noch keine Sub-Agents in diesem Chat.`);
      const chips = Object.entries(GROUPS).map(([id, [states, label]]) =>
        `<button type="button" class="act-chip" data-act="filter" data-id="${id}" aria-pressed="${filter === id}">${esc(label())} <span>${all.filter(a => states.includes(a.status)).length}</span></button>`).join('');
      const list = all.filter(a => !filter || GROUPS[filter][0].includes(a.status))
        .sort((a, b) => isRunning(b) - isRunning(a) || (b.started_at || 0) - (a.started_at || 0));
      const rest = list.length - limit;
      return `<div class="act-chips">${chips}</div>
        <div class="act-cards">${list.slice(0, limit).map(a => `
          <article class="act-card" data-key="${esc(a.id)}" data-status="${esc(a.status)}">
            <button type="button" class="act-card-main" data-act="agent" data-id="${esc(a.id)}" data-fkey="open">
              <span class="act-task">${esc(a.task)}</span>
              <span class="act-meta">${statusChip(a.status)}${metaOf(a)}</span>
              ${a.narrator_msg && isRunning(a) ? `<span class="act-thought">${esc(a.narrator_msg)}</span>` : ''}
            </button>
            ${agentButtons(a) ? `<div class="act-actions">${agentButtons(a)}</div>` : ''}
          </article>`).join('') || empty(T`Keine Sub-Agents mit diesem Filter.`)}</div>
        ${rest > 0 ? `<button type="button" class="act-btn act-more" data-act="more">${esc(T`${rest} weitere anzeigen`)}</button>` : ''}
        ${live.sub_agents_total > all.length ? `<p class="act-empty">${esc(T`Hier stehen die neuesten ${all.length} von ${live.sub_agents_total}.`)}</p>` : ''}`;
    });
  }

  const subUrl = (chat, id) => `/api/chats/${encodeURIComponent(chat)}/sub_agents/${encodeURIComponent(id)}`;
  const agentById = (id) => (detail && detail.id === id && detail.info) || ((live && live.sub_agents) || []).find(a => a.id === id);

  function openDetail(id) {
    closeDetail(false);
    detail = { id, chat: chatId, after: 0, info: null, sig: '', timer: null, loading: false, steps: 0 };
    detailBox.hidden = false;
    area.classList.add('has-detail');
    detailBox.innerHTML = `
      <header class="act-head">
        <button type="button" class="act-btn" data-act="back">← ${esc(T`Zurück`)}</button>
        <h2>${esc(id)}</h2>
      </header>
      <div class="act-detail-scroll">
        <div class="act-info">${empty(T`Wird geladen…`)}</div>
        <h4 class="act-label">${esc(T`Verlauf`)}</h4>
        <ol class="act-history"></ol>
        <p class="act-empty act-no-steps" hidden>${esc(T`Noch keine Schritte.`)}</p>
      </div>`;
    detailBox.querySelector('[data-act="back"]').focus();
    loadDetail();
  }
  function closeDetail(refocus) {
    if (!detail) return;
    clearTimeout(detail.timer);
    const id = detail.id;
    detail = null;
    detailBox.hidden = true;
    detailBox.innerHTML = '';
    area.classList.remove('has-detail');
    if (refocus) {
      const card = bodyOf('agents').querySelector(`[data-key="${CSS.escape(id)}"] .act-card-main`);
      if (card) card.focus();
    }
  }

  async function loadDetail() {
    const d = detail;
    if (!d || d.loading) return;
    clearTimeout(d.timer);
    d.loading = true;
    let again = false;
    try {
      if (!document.hidden && !area.hidden) {
        const data = await api('GET', `${subUrl(d.chat, d.id)}?after=${d.after}`);
        if (detail !== d) return;
        const events = data.events || [];
        appendEvents(d, events);
        const before = d.after;
        d.after = data.next_after == null ? before : data.next_after;
        const info = Object.assign({}, data);
        delete info.events;
        delete info.next_after;
        d.info = info;
        paintInfo();
        delete lastPollError.detail;
        again = d.after - before >= 200;   // the server sends at most 200 at once
      }
    } catch (e) {
      if (detail !== d) return;
      fail(e, 'detail');
    } finally {
      d.loading = false;
    }
    if (detail === d && (again || !d.info || isRunning(d.info))) d.timer = setTimeout(loadDetail, 1500);
  }

  function paintInfo() {
    const a = detail.info;
    if (!a) return;
    const sig = JSON.stringify([a, busy.has(detail.id)]);
    if (detail.sig === sig) return;
    detail.sig = sig;
    const block = (key, title, inner) => `<div class="act-block" data-key="${key}"><h4 class="act-label">${esc(title)}</h4>${inner}</div>`;
    const files = a.files_written || [];
    paint(detailBox.querySelector('.act-info'), `
      <p class="act-meta" data-key="meta">${statusChip(a.status)}${metaOf(a)}</p>
      ${a.narrator_msg && isRunning(a) ? `<p class="act-thought" data-key="thought">${esc(a.narrator_msg)}</p>` : ''}
      ${agentButtons(a) ? `<div class="act-actions" data-key="actions">${agentButtons(a)}</div>` : ''}
      ${block('task', T`Auftrag`, `<p class="act-full">${esc(a.task)}</p>`)}
      ${a.reason ? block('reason', T`Grund`, `<p class="act-full">${esc(reasonText(a.reason))}</p>`) : ''}
      ${a.result ? block('result', T`Ergebnis`, `<div class="act-md">${markdown(a.result)}</div>`) : ''}
      ${a.summary && a.summary !== a.result ? block('summary', T`Bericht an den Hauptagenten`, `<div class="act-md">${markdown(a.summary)}</div>`) : ''}
      ${files.length ? block('files', T`Dateien`, `<ul class="act-files">${files.map(f => `<li><button type="button" class="act-link" data-act="file" data-path="${esc(f)}">${esc(f)}</button></li>`).join('')}</ul>`) : ''}`);
  }

  /** History rows are only ever appended, so scroll position and opened tool calls stay. */
  function appendEvents(d, events) {
    const list = detailBox.querySelector('.act-history');
    const text = (v) => typeof v === 'string' ? v : JSON.stringify(v, null, 2);
    const el = (tag, cls, content) => {
      const node = document.createElement(tag);
      node.className = cls;
      if (content !== undefined) node.textContent = content;
      return node;
    };
    for (const ev of events) {
      const row = el('li', 'act-ev');
      row.dataset.type = ev.type;
      const step = el('span', 'act-step', T`Schritt ${ev.step == null ? '–' : ev.step}`);
      if (ev.type === 'tool_call' || ev.type === 'tool_result') {
        const fold_ = el('details', 'act-tool');
        const sum = el('summary', '');
        sum.append(step, el('strong', '', ev.type === 'tool_call' ? T`Aufruf` : T`Antwort`), el('code', '', ev.name || ''));
        const value = ev.type === 'tool_call' ? ev.args : (ev.result !== undefined ? ev.result : ev.content);
        fold_.append(sum, el('pre', '', value === undefined ? '' : text(value)));
        row.append(fold_);
      } else {
        const label = { task: T`Auftrag`, text: T`Text`, error: T`Fehler`, warning: T`Warnung` }[ev.type] || ev.type;
        const head = el('div', 'act-ev-head');
        head.append(step, el('strong', '', label));
        row.append(head, el('div', 'act-ev-text', text(ev.content !== undefined ? ev.content : (ev.message || ''))));
      }
      list.appendChild(row);
    }
    d.steps += events.length;
    detailBox.querySelector('.act-no-steps').hidden = d.steps > 0;
  }

  /** Dialogs close on Enter: without the blur the button that opened them would fire again. */
  async function ask(opener, show) {
    opener.blur();
    const answer = await show();
    if (opener.isConnected) opener.focus({ preventScroll: true });
    return answer;
  }

  async function request(id, run, done) {
    if (busy.has(id)) return false;
    busy.add(id);
    paintBusy();
    let ok = false;
    try {
      await run();
      ok = true;
      window.ISAA.UI.toast(done, 'success');
    } catch (e) {
      fail(e);
    } finally {
      busy.delete(id);
      paintBusy();
    }
    return ok;
  }
  function paintBusy() {
    paintAgents();
    paintJobs();
    if (detail) paintInfo();
  }

  function refreshLive(load) {
    if (window.ISAA.App && window.ISAA.App.refreshLive) window.ISAA.App.refreshLive(load);
    else console.warn('[activity] ISAA.App.refreshLive is missing');
  }

  async function agentAction(action, id, button) {
    const chat = chatId;
    let payload;
    if (action === 'stop') {
      const yes = await ask(button, () => window.ISAA.UI.confirm(T`Diesen Sub-Agent stoppen? Was er bisher geschrieben hat, bleibt erhalten.`,
        { danger: true, okLabel: T`Stoppen`, cancelLabel: T`Abbrechen` }));
      if (!yes) return;
    } else {
      const hint = await ask(button, () => window.ISAA.UI.prompt(T`Hinweis für den Sub-Agent (optional). Er bekommt 20 weitere Schritte.`, '',
        { multiline: true, okLabel: T`Fortsetzen` }));
      if (hint === null) return;
      payload = { iterations: 20, context: hint.trim() };
    }
    const ok = await request(id, () => api('POST', `${subUrl(chat, id)}/${action}`, payload),
      action === 'stop' ? T`Sub-Agent wird gestoppt` : T`Sub-Agent läuft weiter`);
    if (!ok) return;
    refreshLive();
    if (detail && detail.id === id) loadDetail();
  }

  // ============================================================================
  // JOBS
  // ============================================================================

  const RESULTS = { completed: ['✓', () => T`erfolgreich`], failed: ['✕', () => T`fehlgeschlagen`], timeout: ['⚠', () => T`Zeitüberschreitung`] };
  const JOB_STATUS = { active: ['●', () => T`Aktiv`], paused: ['⏸', () => T`Pausiert`], disabled: ['○', () => T`Abgeschaltet`], expired: ['○', () => T`Abgelaufen`] };
  let jobsLoading = false;

  async function loadJobs() {
    if (jobsLoading || document.hidden || area.hidden || !sections.jobs) return;
    jobsLoading = true;
    try {
      const data = await api('GET', '/api/jobs');
      jobs = Array.isArray(data) ? data : (data.jobs || []);
      delete lastPollError.jobs;
      paintJobs();
    } catch (e) {
      fail(e, 'jobs');
    } finally {
      jobsLoading = false;
    }
  }

  function paintJobs() {
    const open = (jobs || []).map(j => isOpen('job:' + j.job_id, false));
    section('jobs', [jobs, open, Array.from(busy)], jobs && jobs.length ? String(jobs.length) : '', () => {
      const add = `<button type="button" class="act-btn act-add" data-act="new-job" data-fkey="new">${esc(T`+ Neuer Job`)}</button>`;
      if (!jobs) return empty(T`Wird geladen…`) + add;
      return (jobs.map((j, i) => jobCard(j, open[i])).join('') || empty(T`Noch keine Jobs. Ein Job führt eine Aufgabe zeitgesteuert aus.`)) + add;
    });
  }

  function jobCard(j, open) {
    const [icon, word] = j.is_running ? STATUS.running : (JOB_STATUS[j.status] || ['•', () => j.status]);
    const result = RESULTS[j.last_result];
    const off = busy.has(j.job_id) ? ' disabled' : '';
    const button = (act, label, cls) => `<button type="button" class="act-btn ${cls || ''}" data-act="job-${act}" data-id="${esc(j.job_id)}" data-fkey="${act}"${off}>${esc(label)}</button>`;
    const next = j.status === 'active' && j.next_run_at ? `<span data-until="${+j.next_run_at}" data-wrap="1"></span>` : `<span>${esc(T`Kein nächster Lauf geplant`)}</span>`;
    const running = j.is_running && j.live;
    let more = '';
    if (open) {
      const row = (label, value) => value ? `<dt>${esc(label)}</dt><dd>${esc(value)}</dd>` : '';
      const calls = (j.live && j.live.tool_calls) || [];
      more = `<dl class="act-dl">
        ${row(T`Aufgabe`, j.query)}
        ${row(T`Auslöser`, j.trigger_label || (typeof j.trigger === 'string' ? j.trigger : j.trigger && j.trigger.trigger_type))}
        ${row(T`Sitzung`, j.session_id)}
        ${row(T`Zeitlimit`, j.timeout_seconds ? `${j.timeout_seconds} s` : '')}
        ${row(T`Tool-Aufrufe`, calls.join(', '))}
      </dl>`;
    }
    return `<article class="act-card act-job" data-key="${esc(j.job_id)}">
      <button type="button" class="act-card-main" data-act="fold" data-id="${esc('job:' + j.job_id)}" data-fkey="open" aria-expanded="${open}" title="${esc(T`Details`)}">
        <span class="act-task">${esc(j.name)}</span>
        <span class="act-meta">
          <span class="act-status" data-status="${j.is_running ? 'running' : esc(j.status)}"><span aria-hidden="true">${icon}</span> ${esc(word())}</span>
          <span>${esc(j.agent_name)}</span>${next}
        </span>
        <span class="act-meta">
          <span class="act-status" data-status="${esc(j.last_result || '')}">${result ? `<span aria-hidden="true">${result[0]}</span> ${esc(T`Zuletzt: ${result[1]()}`)}` : esc(j.last_result ? T`Zuletzt: ${j.last_result}` : T`Noch nie gelaufen`)}</span>
          <span>${esc(T`${j.run_count || 0} Läufe, ${j.fail_count || 0} Fehler`)}</span>
        </span>
        ${running ? `<span class="act-meta"><span>${esc(T`Schritt ${j.live.iteration || 0}, Kontext ${Math.round(j.live.context_pct || 0)} %`)}</span>${j.live.started_at ? `<span data-since="${+j.live.started_at}"></span>` : ''}</span>
          ${j.live.last_thought ? `<span class="act-thought">${esc(j.live.last_thought)}</span>` : ''}` : ''}
      </button>
      ${more}
      <div class="act-actions">
        ${button('fire', T`Jetzt starten`)}
        ${j.status === 'paused' ? button('resume', T`Fortsetzen`) : (j.status === 'active' ? button('pause', T`Pausieren`) : '')}
        ${button('delete', T`Löschen`, 'is-danger')}
      </div>
    </article>`;
  }

  async function jobAction(action, id, button) {
    const job = (jobs || []).find(j => j.job_id === id);
    if (!job) return;
    const url = `/api/jobs/${encodeURIComponent(id)}`;
    if (action === 'delete') {
      const yes = await ask(button, () => window.ISAA.UI.confirm(T`Job „${job.name}“ wirklich löschen?`,
        { danger: true, okLabel: T`Löschen`, cancelLabel: T`Abbrechen` }));
      if (!yes) return;
    }
    const done = { fire: T`Job gestartet`, pause: T`Job pausiert`, resume: T`Job läuft wieder nach Plan`, delete: T`Job gelöscht` }[action];
    const ok = await request(id, () => action === 'delete' ? api('DELETE', url) : api('POST', `${url}/${action}`), done);
    if (ok) loadJobs();
  }

  async function newJob(opener) {
    let agents = Store.agents || [];
    if (!agents.length) {
      try { agents = await api('GET', '/api/agents'); } catch (e) { fail(e); return; }
    }
    const names = agents.map(a => typeof a === 'string' ? a : a.name);
    const current = (Store.chatMeta && Store.chatMeta.agent) || Store.defaultAgent;
    const field = (label, control, cls) => `<label class="${cls || ''}"><span>${esc(label)}</span>${control}</label>`;
    const back = document.createElement('div');
    back.className = 'dlg-backdrop act-dlg-back';
    back.innerHTML = `
      <form class="dlg act-dlg" role="dialog" aria-modal="true" aria-label="${esc(T`Neuer Job`)}" novalidate>
        <h3>${esc(T`Neuer Job`)}</h3>
        ${field(T`Name`, '<input name="name" autocomplete="off">')}
        ${field(T`Agent`, `<select name="agent">${names.map(n => `<option ${n === current ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select>`)}
        ${field(T`Aufgabe`, '<textarea name="query" rows="3"></textarea>')}
        ${field(T`Auslöser`, `<select name="trigger">
          <option value="on_interval">${esc(T`Alle paar Minuten`)}</option>
          <option value="on_time">${esc(T`Zu einem festen Zeitpunkt`)}</option>
          <option value="on_cron">${esc(T`Nach Cron-Plan`)}</option></select>`)}
        ${field(T`Abstand in Minuten`, '<input name="minutes" type="number" min="1" step="1" value="60">', 'on_interval')}
        ${field(T`Zeitpunkt`, '<input name="at" type="datetime-local">', 'on_time')}
        ${field(T`Cron-Ausdruck (5 Felder)`, '<input name="cron" placeholder="0 8 * * 1-5" autocomplete="off">', 'on_cron')}
        ${field(T`Zeitlimit in Sekunden`, '<input name="timeout" type="number" min="10" step="1" value="300">')}
        <p class="act-error" role="alert" hidden></p>
        <div class="dlg-actions">
          <button type="button" class="btn-secondary" data-act="cancel">${esc(T`Abbrechen`)}</button>
          <button type="submit" class="btn-primary">${esc(T`Anlegen`)}</button>
        </div>
      </form>`;
    opener.blur();
    document.body.appendChild(back);
    const form = back.querySelector('form');
    const el = form.elements;
    const error = form.querySelector('.act-error');
    const showKind = () => ['on_interval', 'on_time', 'on_cron'].forEach(k => { form.querySelector('label.' + k).hidden = el.trigger.value !== k; });
    showKind();
    el.trigger.addEventListener('change', showKind);
    const close = () => {
      back.remove();
      document.removeEventListener('keydown', onKey, true);
      const again = bodyOf('jobs').querySelector('[data-act="new-job"]');
      if (again) again.focus({ preventScroll: true });
    };
    const onKey = (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); close(); }
    };
    document.addEventListener('keydown', onKey, true);
    back.addEventListener('click', (e) => {
      if (e.target === back || e.target.dataset.act === 'cancel') close();
    });
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const kind = el.trigger.value;
      const payload = {
        name: el.name.value.trim(), agent_name: el.agent.value, query: el.query.value.trim(),
        trigger_type: kind, timeout_seconds: Number(el.timeout.value),
      };
      let wrong = null;
      if (!payload.name) wrong = [el.name, T`Bitte einen Namen eingeben.`];
      else if (!payload.agent_name) wrong = [el.agent, T`Bitte einen Agenten wählen.`];
      else if (!payload.query) wrong = [el.query, T`Bitte die Aufgabe beschreiben.`];
      else if (kind === 'on_interval') {
        const minutes = Number(el.minutes.value);
        if (!Number.isInteger(minutes) || minutes < 1) wrong = [el.minutes, T`Der Abstand muss eine ganze Zahl ab 1 Minute sein.`];
        payload.interval_seconds = minutes * 60;
      } else if (kind === 'on_time') {
        const at = new Date(el.at.value);
        // the scheduler reads a time without zone as UTC, so send it with one
        if (!(at.getTime() > Date.now())) wrong = [el.at, T`Der Zeitpunkt muss in der Zukunft liegen.`];
        else payload.at_datetime = at.toISOString().replace('Z', '+00:00');
      } else {
        payload.cron_expression = el.cron.value.trim();
        if (payload.cron_expression.split(/\s+/).length !== 5) wrong = [el.cron, T`Der Cron-Ausdruck braucht genau 5 Felder, z. B. 0 8 * * 1-5.`];
      }
      if (!wrong && (!Number.isInteger(payload.timeout_seconds) || payload.timeout_seconds < 10)) {
        wrong = [el.timeout, T`Das Zeitlimit muss eine ganze Zahl ab 10 Sekunden sein.`];
      }
      error.hidden = !wrong;
      if (wrong) { error.textContent = wrong[1]; wrong[0].focus(); return; }
      const submit = form.querySelector('[type="submit"]');
      submit.disabled = true;
      try {
        await api('POST', '/api/jobs', payload);
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        submit.disabled = false;
        fail(err);
        return;
      }
      close();
      window.ISAA.UI.toast(T`Job angelegt`, 'success');
      loadJobs();
    });
    requestAnimationFrame(() => { back.classList.add('show'); el.name.focus(); });
  }

  // ============================================================================
  // VISIBILITY + EVENTS
  // ============================================================================

  const isWide = () => window.innerWidth >= WIDE;

  function layout() {
    const view = body.dataset.view;
    const eligible = (view === 'chat' || view === 'widgets') && !!Store.activeChatId;
    const wide = isWide();
    const show = eligible && (wide ? wideOpen : narrowOpen);
    const appeared = show && area.hidden;
    area.hidden = !show;
    area.classList.toggle('is-overlay', !wide);
    body.dataset.activity = show ? 'open' : 'closed';
    // the overlay has its own close button where the toggle is
    toggle.hidden = !eligible || (show && !wide);
    toggle.setAttribute('aria-expanded', String(show));
    if (appeared) {
      tick();
      loadJobs();
      if (detail) loadDetail();
    }
  }

  function setOpen(open) {
    if (isWide()) { wideOpen = open; store('open', open); }
    else narrowOpen = open;
    layout();
    if (!isWide()) (open ? area.querySelector('.act-close') : toggle).focus();
    else if (!open) toggle.focus();
  }

  function paintAll() {
    paintTasks();
    paintNotes();
    paintAgents();
  }

  toggle.setAttribute('aria-controls', 'activity');
  toggle.addEventListener('click', () => setOpen(area.hidden));

  area.addEventListener('click', (e) => {
    const b = e.target.closest('[data-act]');
    if (!b || !area.contains(b)) return;
    const { act, id, path } = b.dataset;
    if (act === 'close') setOpen(false);
    else if (act === 'back') closeDetail(true);
    else if (act === 'section') {
      sections[id] = !sections[id];
      store('sections', sections);
      b.setAttribute('aria-expanded', String(sections[id]));
      bodyOf(id).hidden = !sections[id];
      if (id === 'jobs') loadJobs();
    } else if (act === 'fold') {
      folds.set(id, b.getAttribute('aria-expanded') !== 'true');
      paintAll();
      paintJobs();
    } else if (act === 'load') refreshLive(true);
    else if (act === 'file') window.ISAA.Sidebar.openVfsFile(path);
    else if (act === 'filter') { filter = filter === id ? null : id; limit = PAGE; paintAgents(); }
    else if (act === 'more') { limit += PAGE; paintAgents(); }
    else if (act === 'agent') openDetail(id);
    else if (act === 'stop' || act === 'resume') { if (agentById(id)) agentAction(act, id, b); }
    else if (act === 'new-job') newJob(b);
    else if (act.startsWith('job-')) jobAction(act.slice(4), id, b);
  });

  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || area.hidden) return;
    if (document.querySelector('.dlg-backdrop, .isaa-modal-backdrop[data-open="true"], .qs-modal-backdrop[data-open="true"]')) return;
    if (detail) closeDetail(true);
    else if (!isWide()) setOpen(false);
  });

  Store.on('live', (data) => {
    live = data;
    paintAll();
    const d = detail;
    if (!d || !d.info || d.loading) return;
    // a sub-agent resumed or ended elsewhere: the detail stopped polling, look again
    const card = (data.sub_agents || []).find(a => a.id === d.id);
    if (card && card.status !== d.info.status) loadDetail();
  });

  Store.on('chat:changed', (id) => {
    if (id === chatId) return;
    chatId = id;
    live = null;
    filter = null;
    limit = PAGE;
    narrowOpen = false;
    folds.clear();
    closeDetail(false);
    paintAll();
    layout();
  });

  // a click on a job in the footer
  window.addEventListener('isaa:show-jobs', () => {
    if (toggle.hidden && area.hidden) { window.ISAA.UI.toast(T`Jobs stehen rechts neben jedem geöffneten Chat.`); return; }
    if (area.hidden) setOpen(true);
    closeDetail(false);
    const head = area.querySelector('[data-act="section"][data-id="jobs"]');
    if (!sections.jobs) head.click();
    head.scrollIntoView({ block: 'start' });
    head.focus({ preventScroll: true });
  });

  new MutationObserver(layout).observe(body, { attributes: true, attributeFilter: ['data-view'] });
  window.addEventListener('resize', layout);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) { tick(); loadJobs(); } });
  setInterval(() => { if (!document.hidden && !area.hidden) tick(); }, 1000);
  setInterval(loadJobs, 5000);

  paintAll();
  paintJobs();
  layout();
})();
