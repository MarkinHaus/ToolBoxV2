// CLI-Studio: jeder echte `tb`-Befehl als Formular. Felder, Hilfe und Sperren kommen vom Server, hier steht kein Befehl.
import { S, STATUS, api, button, copy, ended, field, find, guard, h, notice, onRunEnd, select, watchRun, when, whole } from './core.js';
import { forgetCommands, loadCommands } from './shell.js';
import { LANG, T } from './text.js';

export function view() {
  const page = document.getElementById('cli');
  const left = h('aside', { className: 'commands' }), right = h('section', { 'aria-label': T`Befehl` });
  page.replaceChildren(left, right);
  let data = { entries: [], groups: [] }, entry = null, form = null, asked = 0;
  const filter = h('input', { type: 'search', 'aria-label': T`Befehle durchsuchen`, placeholder: T`Befehle durchsuchen`, autocomplete: 'off', oninput: drawList });
  const list = h('div');
  left.append(filter, list);

  // ---- links
  const opened = new Set();
  function drawList() {
    const words = filter.value.toLowerCase().split(/\s+/).filter(Boolean);
    const hit = e => words.every(w => `${e.id} ${e.help}`.toLowerCase().includes(w));
    const mods = Map.groupBy ? Map.groupBy(S.items.filter(i => i.kind === 'function' && i.callable), i => i.mod) : new Map();
    list.replaceChildren(...data.groups.map(g => {
      const rows = data.entries.filter(e => e.group === g && hit(e));
      const fns = g === data.groups[1] ? [...mods].flatMap(([, l]) => l).filter(i => hit({ id: i.name, help: i.desc })) : [];
      if (!rows.length && !fns.length) return '';
      const d = h('details', { open: Boolean(words.length) || opened.has(g), ontoggle: () => { if (!words.length) opened[d.open ? 'add' : 'delete'](g) } }, h('summary', {}, g, h('small', {}, ` ${rows.length + fns.length}`)),
        rows.map(e => h('button', { type: 'button', className: 'item', 'data-cmd': e.id, 'aria-current': String(entry?.id === e.id), onclick: () => pick(e.id) }, h('span', {}, e.id), h('small', {}, e.danger ? T`Gefahr` : e.feature && !e.feature.on ? T`Feature aus` : ''))),
        fns.slice(0, words.length ? 60 : 200).map(i => h('button', { type: 'button', className: 'item', 'data-fn': i.name, 'aria-current': String(entry?.fn === i.name), onclick: () => pickFunction(i.name) }, h('span', {}, i.name), h('small', {}, T`Funktion`))));
      return d;
    }));
    if (!list.querySelector('.item')) list.replaceChildren(h('p', { className: 'empty' }, T`Kein Befehl gefunden.`));
  }

  // ---- rechts
  /** Befehl öffnen, wahlweise mit vorausgefüllten Feldern. */
  function pick(id, values = {}) {
    const e = data.entries.find(x => x.id === id);
    if (!e) return notice(T`Den Befehl ${id} gibt es nicht mehr.`);
    show(e, e.fields, values);
  }
  function pickFunction(name) {
    const i = find('function', name);
    if (i) show({ id: name, fn: name, help: i.desc, doc: '', danger: false }, i.params.map(p => ({ key: p.name, dest: p.name, flags: [], kind: /bool/i.test(p.type) ? 'bool' : 'text', help: p.type, default: p.default, required: p.required, secret: p.secret })), {});
  }
  const body = () => ({ ...(entry.fn ? { function: entry.fn } : { id: entry.id }), values: form.values(), ...(form.extra ? { extra: form.extra.value } : {}) });

  function control(f, value) {
    const id = { 'data-field': f.key, autocomplete: 'off', spellcheck: false };
    const start = value ?? (f.many ? '' : undefined);
    if (f.kind === 'bool') return h('input', { ...id, type: 'checkbox', checked: value ?? false });
    if (f.choices) return select([['', f.required ? T`Bitte wählen` : f.default != null ? T`Vorgabe: ${f.default}` : '–'], ...f.choices.map(c => [c, c])], start ?? '', null, id);
    if (/feature/.test(f.dest) && S.settings.features.length) return select([['', T`Bitte wählen`], ...S.settings.features.map(x => [x.name, `${x.name} (${x.enabled ? T`an` : T`aus`})`])], start ?? '', null, id);
    if (f.many) return h('textarea', { ...id, rows: 2, placeholder: T`Ein Wert je Zeile`, value: start });
    return h('input', { ...id, type: f.secret ? 'password' : 'text', inputMode: ['int', 'float'].includes(f.kind) ? 'decimal' : 'text', value: start ?? '', placeholder: f.default != null && f.default !== '' ? T`Vorgabe: ${f.default}` : '' });
  }
  function show(e, fields, values) {
    entry = e;
    const inputs = fields.map(f => [f, control(f, values[f.key])]);
    const row = ([f, el]) => {
      const name = [f.flags.length ? f.flags.at(-1) : f.dest, f.required && T` · nötig`], help = f.help && h('small', {}, f.help);
      return f.kind === 'bool' ? h('div', {}, h('label', { className: 'check' }, el, h('span', { className: 'mono' }, name)), help) : h('div', {}, h('label', {}, h('span', { className: 'mono' }, name), el), help);
    };
    const main = inputs.filter(([f]) => f.required || !f.flags.length || f.key in values), more = inputs.filter(x => !main.includes(x));
    const extra = e.free && h('input', { 'aria-label': T`Argumente`, autocomplete: 'off', spellcheck: false, placeholder: T`z. B. --help` });
    const line = h('code', { className: 'line' }), state = h('div', { role: 'status' }), typed = h('input', { 'aria-label': T`Befehl zur Bestätigung`, autocomplete: 'off', spellcheck: false, oninput: () => ready() });
    const go = h('button', { type: 'submit', className: 'main' }, T`Ausführen`), out = h('div');
    let last = null;
    const ready = () => { go.disabled = !last || !last.allowed || Boolean(last.feature) || last.danger && typed.value !== last.line };
    form = { extra, values: () => Object.fromEntries(inputs.map(([f, el]) => [f.key, f.kind === 'bool' ? el.checked : f.many ? el.value.split('\n').filter(Boolean) : el.value.trim()]).filter(([, v]) => v !== '' && v !== false && v.length !== 0)) };
    /** Der Server baut die Zeile: was hier steht, läuft auch so. */
    const check = async () => {
      const mine = ++asked;
      let r = null, wrong = '';
      try { r = await api('cli/check', body()) } catch (x) { wrong = x.message }
      if (mine !== asked) return;
      if (r?.line !== last?.line) typed.value = '';
      last = r;
      line.textContent = r ? r.line : wrong;
      line.classList.toggle('bad', !r);
      state.replaceChildren(...[r?.feature && h('div', { className: 'box warn' }, h('p', {}, T`Dieser Befehl braucht das Feature „${r.feature}“, es ist aus.`),
        h('div', { className: 'row' }, button(T`Feature aktivieren`, guard(async () => { await runLine({ id: 'manifest enable', values: { '1.feature': r.feature } }, out); forgetCommands(); data = await loadCommands(); drawList(); check() }), 'main'),
          h('small', {}, T`Fehlen danach Pakete: `, h('code', {}, `pip install "toolboxv2[${r.feature}]"`)))),
      r && !r.allowed && h('div', { className: 'box warn' }, T`Nur mit Admin-Rechten: Melde dich oben rechts an oder verknüpfe dieses Gerät mit deinem Konto.`),
      r?.danger && h('div', { className: 'box danger' }, h('p', {}, T`Löscht oder entfernt etwas und lässt sich nicht rückgängig machen. Zum Bestätigen den Befehl genau so eintippen:`), h('p', {}, h('code', {}, r.line)), typed)].filter(Boolean));
      ready();
    };
    const el = h('form', { noValidate: true, onsubmit: guard(async x => { x.preventDefault(); if (!go.disabled) await runLine({ ...body(), ...(last.danger ? { confirm: typed.value } : {}) }, out) }), oninput: x => { if (x.target !== typed) check() } },
      h('div', { className: 'fields' }, main.map(row), more.length > 0 && h('details', {}, h('summary', {}, T`Weitere Optionen (${more.length})`), h('div', { className: 'fields' }, more.map(row))),
        extra && [h('p', { className: 'soft' }, T`Dieser Befehl liest seine Argumente selbst, darum gibt es kein Formular. Menüs mit Pfeiltasten gehen nur im Terminal.`), field(T`Argumente`, extra)]),
      h('div', { className: 'preview' }, line, button(T`Kopieren`, () => copy(line.textContent))), state, h('div', { className: 'row', style: 'margin-top:12px' }, go));
    right.replaceChildren(...[h('h1', { className: 'mono' }, e.fn || (e.id === 'tb' ? 'tb' : `tb ${e.id}`)), e.help && h('p', { className: 'soft' }, e.help),
      e.doc && e.doc.trim() !== e.help && h('details', {}, h('summary', {}, T`Ausführliche Hilfe`), h('pre', {}, e.doc)), el, out].filter(Boolean));
    drawList();
    check();
    if (matchMedia('(max-width: 1000px)').matches) right.scrollIntoView();
  }

  // ---- Lauf
  async function runLine(request, out) {
    const { run_id } = await api('cli/run', request);
    out.replaceChildren(output(run_id));
    return ended(run_id);
  }
  function output(id, old = null) {
    const started = Date.now(), pill = h('span', { className: 'pill', 'data-status': 'running' }, T`läuft`), took = h('small', {}), acts = h('div', { className: 'row' });
    const find = h('input', { type: 'search', 'aria-label': T`Ausgabe filtern`, placeholder: T`Ausgabe filtern`, autocomplete: 'off', oninput: () => draw() });
    const answer = h('form', { className: 'row', onsubmit: guard(async e => { e.preventDefault(); await api('cli/input', { run_id: id, text: say.value }); say.value = '' }) });
    const say = h('input', { 'aria-label': T`Eingabe für den Befehl`, placeholder: T`Eingabe, falls der Befehl etwas fragt`, autocomplete: 'off' });
    answer.append(h('div', { className: 'grow' }, say), h('button', { type: 'submit' }, T`Senden`));
    const live = h('pre', { className: 'log' }), view = h('div', {}, live);
    const box = h('div', { 'data-run': id }, h('div', { className: 'row' }, pill, took, h('div', { className: 'grow' }, find), acts), view);
    let raw = false, run = old ? { log: '', end: old } : null, clock;
    const filtered = text => { const words = find.value.toLowerCase(); return words ? text.split('\n').filter(l => l.toLowerCase().includes(words)).join('\n') : text };
    const seconds = n => { took.textContent = `${n.toLocaleString(LANG, { maximumFractionDigits: 1 })} s` };
    /** Solange es läuft, ändern sich nur Text und Zeit: Knöpfe und Felder bleiben stehen und bedienbar. */
    function draw() {
      const end = run.end;
      if (!end) {
        const down = live.scrollTop + live.clientHeight >= live.scrollHeight - 20;
        seconds((Date.now() - started) / 1000);
        live.textContent = filtered(run.log).trim() ? filtered(run.log) : T`Noch keine Ausgabe.`;
        if (down) live.scrollTop = live.scrollHeight;
        return;
      }
      clearInterval(clock);
      answer.remove();
      const text = String(end.output?.value ?? run.log), lines = filtered(text);
      seconds(end.seconds);
      pill.className = `pill ${end.status === 'ok' ? 'good' : 'bad'}`;
      pill.dataset.status = end.status;
      pill.textContent = `${STATUS[end.status]}${end.code != null ? ` · Exit ${end.code}` : ''}`;
      acts.replaceChildren(button(raw ? T`Formatiert` : T`Roh`, () => { raw = !raw; draw() }), button(T`Kopieren`, () => copy(text)));
      view.replaceChildren(!lines.trim() ? h('p', { className: 'soft' }, find.value ? T`Keine Zeile passt.` : T`Keine Ausgabe.`) : raw ? h('pre', { className: 'log' }, lines) : pretty(lines));
    }
    if (old) { draw(); return box }
    acts.append(button(T`Stoppen`, guard(() => api('stop', { run_id: id }))));
    box.append(answer);
    run = watchRun(id, draw);
    draw();
    clock = setInterval(() => { if (!run.end && box.isConnected) seconds((Date.now() - started) / 1000); else clearInterval(clock) }, 1000);
    return box;
  }
  async function start() {
    data = await loadCommands();
    drawList();
    if (!entry) {
      const past = S.recent.filter(r => r.kind === 'cli').slice(0, 12);
      right.replaceChildren(h('h1', {}, T`CLI-Studio`), h('p', { className: 'soft' }, T`${data.entries.length} Befehle, direkt aus der installierten ToolBox gelesen. Wähle links einen aus oder drücke Strg+K.`),
        past.length ? h('div', {}, h('h3', {}, T`Zuletzt ausgeführt`), past.map(r => { const d = h('details', { ontoggle: guard(async () => { if (d.open && !d.querySelector('[data-run]')) d.append(output(r.id, await whole(r))) }) }, h('summary', {}, h('code', {}, r.name), h('small', {}, ` ${when(r.started)} · ${STATUS[r.status]}`))); return d })) : '');
    }
  }
  const loading = start();
  onRunEnd((id, e) => { if (e.code === 0) forgetCommands() });
  const after = fn => guard(async (...a) => { await loading; fn(...a) });
  return { update: guard(start), pick: after(pick), pickFunction: after(pickFunction) };
}

// ------------------------------------------------------------ Ausgabe lesbar machen

const cells = line => { const c = line.split(/[│┃]/).map(x => x.trim()); return /^\s*[│┃]/.test(line) ? c.slice(1, c.at(-1) ? undefined : -1) : c };
function tableOf(rows) {
  const width = Math.max(...rows.map(r => r.length)), [head, ...rest] = rows;
  return h('div', { className: 'wide' }, h('table', {}, h('thead', {}, h('tr', {}, head.map(c => h('th', {}, c)))), h('tbody', {}, rest.slice(0, 1000).map(r => h('tr', {}, Array.from({ length: width }, (_, n) => h('td', {}, badge(r[n] ?? ''))))))), rest.length > 1000 && h('small', {}, T`1000 von ${rest.length} Zeilen, alle unter „Roh“`));
}
const badge = t => /^(🟢|✅|ENABLED|running|online|ok|yes)(\s|$)/i.test(t) ? h('span', { className: 'pill good' }, t) : /^(🔴|❌|DISABLED|stopped|offline|error|failed)(\s|$)/i.test(t) ? h('span', { className: 'pill' }, t) : t;
/** JSON, gerahmte Tabellen und „Name: Wert“ werden zu Tabellen, alles andere bleibt Text. */
export function pretty(text) {
  const boot = /^\s*Starting ToolBox[\s\S]*?^\s*Logger .*\n/m.exec(text);  // gleich bei jedem Befehl, der die App startet
  if (boot && text.slice(boot.index + boot[0].length).trim()) return h('div', {}, h('details', {}, h('summary', {}, T`Startmeldung`), h('pre', { className: 'log' }, boot[0].trim())), pretty(text.slice(boot.index + boot[0].length)));
  const from = text.search(/^[[{]/m);
  if (from >= 0) try {
    const v = JSON.parse(text.slice(from)), rows = Array.isArray(v) ? v : null;
    if (rows?.length && rows.every(r => r && typeof r === 'object' && !Array.isArray(r))) {
      const cols = [...new Set(rows.flatMap(r => Object.keys(r)))];
      return tableOf([cols, ...rows.map(r => cols.map(c => typeof r[c] === 'object' ? JSON.stringify(r[c]) : String(r[c] ?? '')))]);
    }
    return h('pre', { className: 'log' }, JSON.stringify(v, null, 2));
  } catch { /* doch kein JSON */ }
  const out = [];
  let plain = [], box = [], pairs = [];
  const flush = () => {
    if (box.length > 1) out.push(tableOf(box)); else if (box.length) plain.push(box[0].join('  '));
    if (pairs.length > 1) { text1(); out.push(h('dl', { className: 'pairs' }, pairs.map(([k, v]) => [h('dt', {}, k), h('dd', {}, badge(v))]))) } else for (const [k, v] of pairs) plain.push(`${k}: ${v}`);
    box = []; pairs = [];
  };
  const text1 = () => { if (plain.join('').trim()) out.push(h('pre', { className: 'log' }, plain.join('\n').replace(/^\n+|\n+$/g, ''))); plain = [] };
  for (const l of text.split('\n')) {
    if (/^\s*[╭╰├┌└╔╚╠┏┗┡╞═─━┄][\s\S]*$/.test(l) && !/[A-Za-z0-9]/.test(l)) continue;  // Rahmen
    const row = /[│┃]/.test(l) && cells(l), pair = !row && /^\s*([A-Za-zÄÖÜäöü][\w .\-/]{0,28}?)\s*(?:->|→|:)\s+(\S.*)$/.exec(l);
    if (row && row.length > 1) { if (pairs.length) flush(); if (!box.length) text1(); box.push(row) }
    else if (pair) { if (box.length) flush(); pairs.push([pair[1], pair[2]]) }
    else { flush(); plain.push(l) }
  }
  flush();
  text1();
  return h('div', { className: 'pretty' }, out);
}
