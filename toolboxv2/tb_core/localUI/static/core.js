// Gemeinsames: Elemente bauen, API, Läufe, Formulare. Texte landen nie als HTML in der Seite.
import { LANG, T } from './text.js';
export const S = { items: [], errors: [], templates: [], state: null, runs: new Map(), recent: [], triggers: [], views: {} };
export const KIND = { function: T`Funktion`, flow: T`Ablauf`, mod: 'Mod', app: 'App' };

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && !k.includes('-') && !['list', 'form'].includes(k)) el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.flat(3).filter(c => c != null && c !== false));
  return el;
}
export const button = (text, onclick, className = '', props = {}) =>
  h('button', { type: 'button', className, onclick, ...props }, text);
export const field = (label, input) => h('label', {}, label, input);
export const select = (options, value, onchange, props = {}) => {
  const el = h('select', props, options.map(([v, t]) => h('option', { value: v }, t)));
  el.value = value;
  if (onchange) el.addEventListener('change', () => onchange(el.value));
  return el;
};

let hide;
export function notice(text) {
  const el = document.getElementById('notice');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(hide);
  hide = setTimeout(() => { el.hidden = true }, 7000);
}
export const guard = fn => async (...a) => {
  try { return await fn(...a) } catch (e) { notice(e.message) }
};

/** Füllt einen Teil der Seite. Klappt das nicht, steht der Grund dort statt einer leeren Fläche. */
export const fill = (el, load) => async () => {
  try { return await load() } catch (e) {
    el.replaceChildren(h('div', { className: 'row', role: 'alert' }, h('span', { className: 'grow bad' }, T`Das lässt sich gerade nicht laden: ${e.message}`), button(T`Nochmal`, fill(el, load))));
  }
};

export async function api(path, body) {
  let r;
  try {
    r = await fetch('/api/local/' + path, body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw new Error(T`Keine Verbindung. Läuft \`tb local-ui\` noch?`);
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || T`Fehler ${r.status}`);
  return data;
}
export const setState = change => { Object.assign(S.state, change); return api('state', change) };

// ------------------------------------------------------------ Bestand

export async function loadCatalog() {
  const c = await api('catalog');
  Object.assign(S, { items: c.items, errors: c.errors, templates: c.templates });
}
export async function loadRuns() {
  [S.recent, S.triggers] = [(await api('runs?brief=1')).runs, (await api('triggers')).triggers];
}
/** Ein Lauf aus der Liste mit ganzem Ergebnis; lange Ausgaben lädt erst, wer sie ansieht. */
export const whole = async r => r.cut ? api('result?id=' + encodeURIComponent(r.id)) : r;
export const redraw = () => { for (const v of Object.values(S.views)) v.update?.() };
export async function refresh() {
  const [state] = await Promise.all([api('state'), loadCatalog(), loadRuns()]);
  S.state = state;
  redraw();
}
export const copy = text => navigator.clipboard.writeText(text).then(() => notice(T`Kopiert.`), () => notice(text));
/** Startet die App bei Bedarf. Der Tab muss beim Klick aufgehen, sonst sperrt ihn der Browser. */
export async function openApp(name, hash = '') {
  const tab = window.open('', '_blank');
  try {
    const url = (await api('run', { kind: 'app', name })).url + hash;
    if (tab) tab.location = url; else location.assign(url);
  } catch (e) { tab?.close(); notice(e.message) }
}

export const isaaOn = () => S.state.settings.isaa;
export const find = (kind, name) => S.items.find(i => i.kind === kind && i.name === name);
export const collected = i => S.state.collection.some(c => c.kind === i.kind && c.name === i.name);
export function collect(i) {
  const rest = S.state.collection.filter(c => !(c.kind === i.kind && c.name === i.name));
  return setState({ collection: collected(i) ? rest : [...rest, { kind: i.kind, name: i.name }] });
}
/** Alle Wörter müssen vorkommen. Gesammeltes zuerst, dann Treffer im Namen, dann kurze Namen. */
export function search(text, items = S.items) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  const hits = [];
  for (const i of items) {
    const name = `${i.name} ${i.title}`.toLowerCase(), desc = i.desc.toLowerCase();
    if (!words.every(w => name.includes(w) || desc.includes(w))) continue;
    hits.push([collected(i) ? 0 : 1, words.every(w => name.includes(w)) ? 0 : 1, i.name.length, i]);
  }
  return hits.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || a[3].name.localeCompare(b[3].name)).map(x => x[3]);
}

// ------------------------------------------------------------ Läufe

const known = id => S.runs.get(id) || S.runs.set(id, { log: '', end: null, steps: {}, watch: new Set() }).get(id);
const endListeners = new Set();
export const onRunEnd = fn => endListeners.add(fn);

/** Höchstens acht Mal in der Sekunde zeichnen, egal wie schnell ein Programm schreibt. */
function soon(r) {
  if (!r.end) r.later ??= setTimeout(() => { r.later = null; if (!r.end) for (const fn of r.watch) fn(r) }, 120);
}
function settle(id, e) {
  const r = known(id);
  if (r.end) return;
  r.end = e;
  clearTimeout(r.later);
  for (const fn of r.watch) fn(r);
  for (const fn of endListeners) fn(id, e);
}
export function connect() {
  let first = true;
  const es = new EventSource('/api/local/events');
  es.onmessage = async m => {
    const e = JSON.parse(m.data);
    if (e.type === 'hello') {
      if (!first) for (const r of (await api('runs?brief=1')).runs) if (r.status !== 'running' && S.runs.has(r.id)) settle(r.id, await whole(r));
      first = false;
    } else if (e.type === 'output') {
      const r = known(e.run_id);
      r.log = (r.log + e.text).slice(-60000);
      soon(r);
    } else if (e.type === 'step') {
      const r = known(e.run_id);
      r.steps[e.block] = { ...r.steps[e.block], ...e, preview: e.preview ?? r.steps[e.block]?.preview };
      soon(r);
    } else if (e.run_id) settle(e.run_id, e);
  };
}
/** Lauf verfolgen; fn(lauf) bei jeder Ausgabe und am Ende. */
export function watchRun(id, fn) {
  const r = known(id);
  r.watch.add(fn);
  return r;
}
export const ended = id => new Promise(done => {
  const r = known(id);
  if (r.end) return done(r.end);
  r.watch.add(function f(x) { if (x.end) { r.watch.delete(f); done(x.end) } });
});

// ------------------------------------------------------------ Ergebnis zeigen

const cell = v => v == null ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v);
function table(rows) {
  const cols = [...new Set(rows.flatMap(r => Object.keys(r)))];
  return h('div', { className: 'wide' }, h('table', {},
    h('thead', {}, h('tr', {}, cols.map(c => h('th', {}, c)))),
    h('tbody', {}, rows.slice(0, 500).map(r => h('tr', {}, cols.map(c => h('td', {}, cell(r[c]))))))),
    rows.length > 500 && h('small', {}, T`500 von ${rows.length} Zeilen`));
}
export function show(out, item) {
  const v = out.value;
  if (out.type === 'html') return frame(v, item);
  if (Array.isArray(v) && v.length && v.every(r => r && typeof r === 'object' && !Array.isArray(r))) return table(v);
  if (v == null) return h('p', { className: 'soft' }, T`Fertig, ohne Rückgabe.`);
  if (typeof v === 'object') return h('pre', {}, JSON.stringify(v, null, 2));
  return h('div', { className: 'result' }, String(v));
}

const frameCode = () => frameCode.text ??= fetch('/localui/frame.js').then(r => r.text());
const frames = new Map();
addEventListener('message', e => {
  const f = [...frames.keys()].find(f => f.contentWindow === e.source);
  if (!f || !e.data) return;
  if (e.data.height) f.style.height = Math.min(1600, Math.max(40, e.data.height)) + 'px';
  else if (e.data.hx) guard(answer)(f, frames.get(f), e.data);
});
/** hx-Aufruf aus fremdem HTML: nur Funktionen desselben Mods oder derselbe Ablauf (specs §6). */
async function answer(f, item, msg) {
  let end;
  try {
    const m = /^\/?api\/([^/?#]+)\/([^/?#]+)$/.exec(msg.path || '');
    let to;
    if (item.kind === 'flow' && (!msg.path || m && m[1] === 'flow' && m[2] === item.name)) to = item;
    else if (m && item.kind === 'function' && m[1] === item.mod) to = find('function', `${m[1]}.${m[2]}`);
    if (!to) throw new Error(T`Das eingebettete HTML darf ${JSON.stringify(msg.path)} nicht aufrufen.`);
    const args = Object.fromEntries(to.params.filter(p => p.name in msg.values).map(p => [p.name, msg.values[p.name]]));
    end = await ended((await api('run', { kind: to.kind, name: to.name, args })).run_id);
    if (end.status !== 'ok') throw new Error(end.error);
  } finally {
    const v = end?.output?.value;
    f.contentWindow?.postMessage({ hx: msg.hx, html: end?.output ? (end.output.type === 'html' ? v : cell(v).replace(/&/g, '&amp;').replace(/</g, '&lt;')) : null }, '*');
  }
}
function frame(html, item) {
  const css = getComputedStyle(document.documentElement);
  const f = h('iframe', { title: T`Ergebnis` });
  f.setAttribute('sandbox', 'allow-scripts allow-forms');
  frameCode().then(js => {
    frames.set(f, item);
    f.srcdoc = `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; `
      + `script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; form-action 'none'; base-uri 'none'">`
      + `<style>:root{color-scheme:${css.colorScheme}}body{margin:0;font:15px/1.5 system-ui,sans-serif;color:${css.getPropertyValue('--text-main')}}</style>`
      + `<script>${js}<\/script></head><body>${html}</body></html>`;
  });
  return f;
}

// ------------------------------------------------------------ Formular und Lauf

export const typeWords = p => new Set((p.type || '').toLowerCase().match(/\w+/g) || []);
const isBool = p => { const w = typeWords(p); return w.has('bool') && !w.has('str') };
export function input(p, value) {
  const id = { 'data-param': p.name, 'aria-label': p.name, autocomplete: 'off', spellcheck: false };
  if (isBool(p)) return h('input', { ...id, type: 'checkbox', checked: value ?? p.default ?? false });
  if (p.shape?.kind === 'enum') return select([['', p.required ? T`bitte wählen` : T`Vorgabe`], ...p.shape.options.map(o => [String(o), String(o)])], value == null ? '' : String(value), null, id);
  const w = typeWords(p), num = !w.has('str') && (w.has('int') || w.has('float'));
  return h('input', { ...id, type: p.secret ? 'password' : 'text', inputMode: num ? 'decimal' : 'text', value: value == null ? '' : cell(value),
    placeholder: p.shape ? cell(blank(p.shape)) : p.required || p.default == null ? '' : cell(p.default) });
}
/** Womit ein Wert dieser Form anfängt. undefined: Da kann nur der Mensch etwas eintragen. */
export function blank(s) {
  if (s.kind === 'object') return Object.fromEntries(s.fields.filter(f => f.required && f.shape.kind !== 'str').map(f => [f.name, blank(f.shape)]).filter(([, v]) => v !== undefined));
  return { str: '', bool: false, list: [], dict: {} }[s.kind];
}
const WORDS = { str: '', int: T`ganze Zahl`, float: T`Zahl`, bool: '', list: T`Liste als JSON`, dict: 'JSON' };
/** raw: Typ wie im Code (Profi), sonst in Worten. */
const paramField = (p, value, raw) => {
  const word = raw ? p.type : WORDS[p.type.split('[')[0]] ?? '';
  const el = input(p, value), text = [p.name, word && h('span', { className: raw ? 'mono' : '' }, raw ? ` ${word}` : ` (${word})`)];
  return isBool(p) ? h('label', { className: 'check' }, el, text) : h('label', {}, text, el);
};

/** Formular und Ergebnis. all: alle Parameter statt „Mehr“. last: Lauf aus dem Verlauf. */
export function runner(item, { all = false, last = null, before = null, onstart = null, timeout = false } = {}) {
  const box = h('div', { className: 'runner' }), out = h('div');
  const need = item.params.filter(p => p.required), rest = item.params.filter(p => !p.required);
  const given = p => last?.args?.[p.name] === '•••' ? null : last?.args?.[p.name];
  const go = h('button', { type: 'submit', className: 'main' }, T`Starten`);
  const limit = timeout && h('input', { type: 'number', min: 1, max: 86400, placeholder: String(item.timeout || 300) });
  const form = h('form', { noValidate: true, onsubmit: e => { e.preventDefault(); start() } },
    h('div', { className: 'fields' }, (all ? item.params : need).map(p => paramField(p, given(p), all)),
      !all && rest.length > 0 && h('details', {}, h('summary', {}, T`Mehr`), h('div', { className: 'fields' }, rest.map(p => paramField(p, given(p), all)))),
      limit && field(T`Zeitgrenze in Sekunden`, limit), h('div', { className: 'row' }, go)));
  const watch = (id, note) => {
    const log = h('pre', { hidden: true });
    const panel = h('div', { 'data-run': id }, h('div', { className: 'row' }, h('span', { className: 'soft grow' }, T`läuft …`),
      button(T`Stoppen`, guard(() => api('stop', { run_id: id })))), log);
    out.replaceChildren(panel);
    const draw = r => {
      if (!r.end) {
        log.hidden = !r.log;
        log.textContent = r.log;
        log.scrollTop = log.scrollHeight;
        return;
      }
      const e = r.end, [head, ...tail] = String(e.error || '').split('\n');
      panel.replaceChildren(...[note && h('small', {}, note),
        e.status === 'ok' ? show(e.output, item) : h('p', { className: 'bad' }, e.status === 'stopped' ? head : T`Fehler: ${head}`),
        tail.length > 0 && h('details', {}, h('summary', {}, T`Einzelheiten`), h('pre', {}, tail.join('\n'))),
        r.log && h('details', {}, h('summary', {}, T`Protokoll`), h('pre', {}, r.log)),
        all && e.output && h('details', {}, h('summary', {}, T`Rohausgabe`), h('pre', {}, JSON.stringify(e.output, null, 2)))].filter(Boolean));
    };
    const r = known(id);
    r.watch.add(draw);
    draw(r);
  };
  const start = guard(async () => {
    const args = {};
    for (const p of item.params) {
      const el = form.querySelector(`[data-param="${CSS.escape(p.name)}"]`);
      const wrong = p.required && el.type !== 'checkbox' && !el.value;
      el.setAttribute('aria-invalid', wrong);
      if (wrong) return el.focus();
      if (el.type === 'checkbox') { if (p.required || el.checked !== Boolean(p.default)) args[p.name] = el.checked }
      else if (el.value !== '') args[p.name] = el.value;
    }
    go.disabled = true;
    try {
      await before?.();
      const r = await api('run', { kind: item.kind, name: item.name, args, ...(limit && limit.value ? { timeout: Number(limit.value) } : {}) });
      watch(r.run_id);
      onstart?.(r.run_id);
    } finally { go.disabled = false }
  });
  if (last) {
    const r = known(last.id);
    if (last.status !== 'running') r.end ??= last;
    watch(last.id, T`Lauf ${when(last.started)}`);
  }
  box.append(form, out);
  Object.assign(box, { start, needs: need.length > 0, first: () => form.querySelector('[data-param]') });
  return box;
}

export const when = iso => {
  const d = new Date(iso), t = d.toLocaleTimeString(LANG, { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === new Date().toDateString() ? T`heute ${t}` : `${d.toLocaleDateString(LANG, { day: '2-digit', month: '2-digit' })} ${t}`;
};
export const STATUS = { ok: T`fertig`, error: T`Fehler`, stopped: T`gestoppt`, running: T`läuft` };

export function dialog(title, body, okText, onok) {
  const wrong = h('p', { className: 'bad', role: 'alert' });
  const d = h('dialog', { 'aria-label': title, onclose: () => d.remove() }, h('form', {
    onsubmit: async e => {
      e.preventDefault();
      try { await onok(); d.close() } catch (x) { wrong.textContent = x.message }
    } }, h('h2', {}, title), body, wrong, h('div', { className: 'row' }, button(T`Abbrechen`, () => d.close()),
      okText && h('button', { type: 'submit', className: 'main' }, okText))));
  document.body.append(d);
  d.showModal();
  return d;
}
