// Raster: Schritte rasten untereinander ein, „Wenn“ und „Für jedes“ umschließen andere (specs E8, E10, §4).
import { S, api, blank, button, dialog, field, find, h, isaaOn, notice, search, select, typeWords } from './core.js';
import { LANG, T } from './text.js';

const OPS = [['eq', T`ist gleich`], ['ne', T`ist ungleich`], ['gt', T`ist größer als`], ['lt', T`ist kleiner als`],
  ['contains', T`enthält`], ['empty', T`ist leer`], ['not_empty', T`ist nicht leer`]];
const FORMATS = [['text', 'Text'], ['table', T`Tabelle`], ['html', 'HTML']];
const TYPES = [['str', 'Text'], ['int', T`Ganze Zahl`], ['float', T`Zahl`], ['bool', T`Ja/Nein`]];
const fixed = value => ({ value });
export const PARTS = [
  { type: 'start', title: 'Start', desc: T`Eingaben des Ablaufs`, make: () => ({ inputs: [] }) },
  { type: 'value', title: T`Wert`, desc: T`Ein fester Wert`, make: () => ({ value: '' }) },
  { type: 'text', title: 'Text', desc: T`Vorlage mit {name}`, make: () => ({ template: '', args: {} }) },
  { type: 'request', title: T`Web-Anfrage`, desc: T`Für Funktionen mit dem Feld „request“`, make: () => ({ args: {} }) },
  { type: 'if', title: T`Wenn / Sonst`, desc: T`Vergleicht und verzweigt`, make: () => ({ left: fixed(''), op: 'eq', right: fixed(''), then: [], else: [] }) },
  { type: 'each', title: T`Für jedes`, desc: T`Wiederholt für jeden Eintrag einer Liste`, make: () => ({ list: fixed([]), do: [] }) },
  { type: 'output', title: T`Ausgabe`, desc: T`Zeigt Text, Tabelle oder HTML`, make: () => ({ format: 'text', content: fixed('') }) },
];
const REQUEST = [['method', 'str', T`GET, mit Inhalt POST`], ['path', 'str', T`Adresse der Funktion`], ['query', 'dict', '{"id": 1}'], ['form', 'dict', T`{"feld": "wert"}`], ['body', 'dict', '{"a": 1}'], ['headers', 'dict', '{"accept": "text/html"}']]
  .map(([name, type, hint]) => ({ name, type, hint, required: false }));
const ICON = { request: 'WEB', start: 'IN', function: 'fn', flow: 'tb', value: '=', text: 'T', if: '?', each: '↻', output: 'OUT' };
export const icon = type => h('span', { className: `ico k-${type}`, 'aria-hidden': 'true' }, ICON[type] ?? '·');
const SIZE = { text: [T`Zeichen`, T`Zeichen`], list: [T`Eintrag`, T`Einträge`], dict: [T`Feld`, T`Felder`] };
/** Ein Schritt eines Laufs in einem Satz. */
export function ran(s) {
  if (s.status === 'running') return T`läuft …`;
  if (s.status === 'error') return T`Fehler`;
  const what = SIZE[s.kind], size = what && `${s.size.toLocaleString(LANG)} ${what[s.size === 1 ? 0 : 1]}`;
  const time = s.seconds < 1 ? `${Math.round(s.seconds * 1000)} ms` : `${s.seconds.toLocaleString(LANG, { maximumFractionDigits: 1 })} s`;
  return [s.count > 1 && `${s.count}×`, size ?? { none: T`ohne Ergebnis`, bool: T`Ja/Nein`, number: T`Zahl` }[s.kind], time].filter(Boolean).join(' · ');
}
let clipboard = null;  // gilt über Abläufe hinweg, solange die Seite offen ist
const lists = b => b.type === 'if' ? [['then', T`dann`], ['else', T`sonst`]] : b.type === 'each' ? [['do', T`für jeden Eintrag`]] : [];
const inner = b => lists(b).map(([k]) => b[k] ??= []);
const vars = t => [...new Set([...t.matchAll(/(?<!\{)\{([A-Za-z_]\w*)\}(?!\})/g)].map(m => m[1]))];

/** Text aus einem Feld in den Typ des Parameters. Wirft mit einem Satz. */
function convert(p, text) {
  const w = typeWords(p);
  if (!w.size || w.has('str') || w.has('any')) return text;
  if (w.has('int') || w.has('float')) {
    const n = Number(text.replace(',', '.'));
    if (text.trim() === '' || Number.isNaN(n) || w.has('int') && !w.has('float') && !Number.isInteger(n)) throw new Error(T`${p.name}: Zahl erwartet`);
    return n;
  }
  if (['list', 'dict', 'tuple', 'set'].some(t => w.has(t))) {
    try { return JSON.parse(text) } catch { throw new Error(T`${p.name}: JSON erwartet, z. B. [1, 2]`) }
  }
  return text;
}
const plain = v => v == null ? '' : typeof v === 'string' ? v : JSON.stringify(v);

export function editor(flow, { onselect = () => {}, onchange = () => {} } = {}) {
  const ed = { name: flow.name, title: flow.title, desc: flow.desc, timeout: flow.timeout, versions: flow.versions, blocks: flow.blocks, dirty: false, selected: null, steps: {},
    el: h('div', { className: 'stack', tabIndex: -1, 'aria-label': T`Schritte des Ablaufs` }) };
  const bad = new Map();  // Block-id -> Meldung

  function each(fn, list = ed.blocks, seen = []) {
    seen = [...seen];
    for (const [i, b] of list.entries()) {
      if (fn(b, list, i, seen) === false) return false;
      if (b.type === 'start') { seen.push(...b.inputs.map(x => [`${b.id}.${x.name}`, `Start · ${x.name}`])); continue }
      for (const l of inner(b)) if (each(fn, l, b.type === 'each' ? [...seen, [`${b.id}.item`, T`Eintrag der Liste`]] : seen) === false) return false;
      seen.push([b.id, T`${label(b)} · Ergebnis`]);
    }
  }
  const place = id => { let hit; each((b, list, i, seen) => b.id !== id || (hit = { b, list, i, seen }, false)); return hit };
  const off = b => !isaaOn() && String(b.target).toLowerCase().includes('isaa');
  function label(b) {
    if (b.title) return b.title;
    if (b.target) return off(b) ? T`Abgeschaltete Funktion` : b.type === 'flow' ? find('flow', b.target)?.title || b.target : b.target;
    return PARTS.find(p => p.type === b.type)?.title || b.type;
  }
  /** Name eines Bezugs an dieser Stelle; doppelte Namen bekommen ihre Nummer. */
  function refs(id) {
    const seen = place(id)?.seen || [], count = {};
    return seen.map(([ref, text]) => [ref, (count[text] = (count[text] || 0) + 1) > 1 ? `${text} (${count[text]})` : text]);
  }
  const refName = (id, ref) => refs(id).find(([r]) => r === ref)?.[1];

  // -------------------------------------------------------- Rückgängig

  const past = [], future = [], shot = () => JSON.stringify({ title: ed.title || '', desc: ed.desc || '', timeout: ed.timeout || null, blocks: ed.blocks });
  let now = shot(), touched = 0, where;
  /** Schnelles Tippen am selben Schritt zählt als eine Änderung, jeder Klick als eigene. */
  function changed() {
    const next = shot(), typing = document.activeElement?.matches('aside.right input, aside.right textarea');
    if (next !== now) {
      if (!typing || !past.length || Date.now() - touched > 900 || where !== ed.selected) past.push(now);
      if (past.length > 100) past.shift();
      future.length = 0;
      now = next;
      where = ed.selected;
    }
    touched = Date.now();
    ed.dirty = true;
    onchange();
  }
  function go(from, to) {
    if (!from.length) return false;
    to.push(now);
    now = from.pop();
    Object.assign(ed, JSON.parse(now), { dirty: true });
    touched = 0;
    bad.clear();
    pick(place(ed.selected) ? ed.selected : null);
    onchange();
    return true;
  }
  ed.undo = () => go(past, future);
  ed.redo = () => go(future, past);
  ed.can = () => ({ undo: past.length > 0, redo: future.length > 0 });
  /** Titel, Beschreibung oder Zeitgrenze des Ablaufs. */
  ed.set = change => { Object.assign(ed, change); changed() };
  function pick(id, focus = false) {
    ed.selected = id;
    draw();
    onselect(id && place(id)?.b);
    if (id) headOf(id)?.scrollIntoView({ block: 'nearest' });
    const side = document.querySelector('aside.right');
    if (focus) (side.querySelector('[data-param]:not([hidden])') || side.querySelector('input, select, textarea'))?.focus();
    else if (id && ed.el.contains(document.activeElement) || document.activeElement === document.body) ed.el.querySelector(`[data-block="${CSS.escape(id ?? '')}"] .title`)?.focus({ preventScroll: true });
  }
  ed.select = pick;

  // -------------------------------------------------------- Felder eines Blocks

  /** Eingabe für eine Form (shapes.py): Felder einer Klasse, Auswahl, Liste davon. set(undefined) lässt sie weg. */
  function shaped(s, value, set, name, key, need = true) {
    const own = { 'data-param': name, 'aria-label': name, autocomplete: 'off' };
    if (s.kind === 'enum') return select([['', need ? T`bitte wählen` : T`nicht angegeben`], ...s.options.map((o, i) => [String(i), String(o)])], String(s.options.indexOf(value)).replace('-1', ''),
      i => set(i === '' ? undefined : s.options[i]), own);
    if (s.kind === 'bool') return need ? h('input', { ...own, type: 'checkbox', checked: value ?? false, onchange: e => set(e.target.checked) })
      : select([['', T`nicht angegeben`], ['true', T`Ja`], ['false', T`Nein`]], String(value ?? ''), v => set(v === '' ? undefined : v === 'true'), own);
    if (s.kind === 'object' || s.kind === 'list' || s.kind === 'dict') {
      const el = h('div', { className: 'shape', role: 'group', 'aria-label': name });
      const fill = v => {
        const keep = next => { v = next; set(next) }, again = next => { keep(next); fill(next) };
        if (!v || typeof v !== 'object' || Array.isArray(v) !== (s.kind === 'list')) v = need ? blank(s) : null;
        if (v == null) return el.replaceChildren(button(T`${name} angeben`, () => again(blank(s))));
        const drop = !need && button(T`Weglassen`, () => again(undefined), 'quiet');
        if (s.kind === 'object') return el.replaceChildren(...[s.desc && h('p', { className: 'soft' }, s.desc), ...s.fields.map(f => {
          const text = [f.name, f.type && h('span', { className: 'mono' }, ` ${f.type}`), f.required && T` · nötig`];
          const box = shaped(f.shape, v[f.name], x => { const next = { ...v }; if (x === undefined) delete next[f.name]; else next[f.name] = x; keep(next) }, f.name, `${key}.${f.name}`, f.required);
          if (!f.required && f.default != null && 'placeholder' in box) box.placeholder = plain(f.default);
          return h(['object', 'list', 'dict'].includes(f.shape.kind) ? 'div' : 'label', { title: f.desc }, text, box, f.desc && h('small', {}, f.desc));
        }), drop].filter(Boolean));
        const rows = s.kind === 'list' ? v.map((x, i) => [i, x]) : Object.entries(v);
        const without = k => s.kind === 'list' ? v.filter((_, i) => i !== k) : Object.fromEntries(Object.entries(v).filter(([n]) => n !== k));
        const put = (k, x) => keep(s.kind === 'list' ? v.map((y, i) => i === k ? x ?? null : y) : { ...v, [k]: x ?? null });
        el.replaceChildren(...rows.map(([k, x], i) => h('div', { className: 'entry' },
          s.kind === 'dict' && h('input', { 'aria-label': T`${name}: Schlüssel ${i + 1}`, value: k, onchange: e => again(Object.fromEntries(Object.entries(v).map(([n, y]) => [n === k ? e.target.value : n, y]))) }),
          shaped(s.of, x, y => put(k, y), `${name} ${i + 1}`, `${key}.${k}`), button('✕', () => again(without(k)), 'quiet', { 'aria-label': T`${name} ${i + 1} entfernen` }))),
        h('div', { className: 'row' }, button(T`+ Eintrag`, () => {
          const x = blank(s.of) ?? null;
          let n = rows.length + 1;
          while (s.kind === 'dict' && `name${n}` in v) n++;
          again(s.kind === 'list' ? [...v, x] : { ...v, [`name${n}`]: x });
        }), drop || null));
      };
      fill(value);
      return el;
    }
    const type = { int: 'int', float: 'float', json: 'any' }[s.kind] || '';
    return h('input', { ...own, value: plain(value), inputMode: ['int', 'float'].includes(s.kind) ? 'decimal' : 'text', oninput: e => {
      const text = e.target.value;
      try {
        bad.delete(key);
        if (text === '' && (!need || s.kind !== 'str')) return set(undefined);
        set(s.kind === 'json' && /^\s*([[{"\d-]|true|false|null)/.test(text) ? JSON.parse(text) : convert({ name, type }, text));
      } catch (x) { bad.set(key, x instanceof SyntaxError ? T`${name}: JSON erwartet, z. B. [1, 2]` : x.message); changed(); mark() }
    } });
  }
  /** Eingänge späterer Funktionen, die das Ergebnis dieses Schritts bekommen oder noch frei sind. */
  function followers(b) {
    const out = [];
    each((x, _, i, seen) => {
      if (x.type !== 'function' && x.type !== 'flow' || !seen.some(([r]) => r === b.id)) return;
      for (const p of find(x.type, x.target)?.params || []) {
        const cur = x.args?.[p.name];
        if (p.name !== 'request' && (cur?.ref === b.id || !cur || cur.value === '')) out.push({ step: x, p, on: cur?.ref === b.id });
      }
    });
    return out;
  }
  const FORM = { str: 'str', int: 'int', float: 'float', bool: 'bool' };
  /** Form eines Parameters; einfache Typen stehen nur im Namen. */
  const formOf = p => p.shape ?? { kind: Object.keys(FORM).find(k => typeWords(p).has(k)) ?? 'json' };
  const typeName = p => p.shape?.name || p.type || T`beliebig`;
  function connect(b, step, p) {
    const s = formOf(p), old = b.value;
    step.args = { ...step.args, [p.name]: { ref: b.id } };
    const fits = s.kind === 'object' ? old && typeof old === 'object' && !Array.isArray(old) : s.kind === 'enum' ? s.options.includes(old) : s.kind === 'json' || typeof old === typeof blank(s) && Array.isArray(old) === (s.kind === 'list');
    if (!fits) b.value = p.default ?? blank(s) ?? null;
    if (!b.title) b.title = p.name;
    changed();
    pick(b.id, true);
  }
  /** Ein Wert-Schritt direkt vor diesem, schon verbunden. */
  function valueFor(b, p) {
    const { list, i } = place(b.id), cur = b.args?.[p.name], v = fresh({ id: T`neu`, type: 'value', value: cur?.value || null });
    list.splice(i, 0, v);
    connect(v, b, p);
  }

  /** Ein Eingang: fester Wert oder Ergebnis eines früheren Blocks. get/set lesen und schreiben {value} | {ref}. */
  function slot(b, p, get, set) {
    const cur = get(), options = refs(b.id), key = `${b.id}/${p.name}`;
    const w = typeWords(p), bool = w.has('bool') && !w.has('str');
    const write = x => { set(x); changed(); mark() }, deep = p.shape && p.shape.kind !== 'enum';
    const wrong = h('span', { className: 'bad' }, bad.get(key) || '');
    const clear = text => { text ? bad.set(key, text) : bad.delete(key); wrong.textContent = text || '' };
    let box;
    if (deep) box = h('div', {}, button(cur?.value ? T`Felder bearbeiten` : T`${typeName(p)} anlegen`, () => valueFor(b, p), '', { 'aria-label': `${p.name}: ${typeName(p)} ${cur?.value ? T`bearbeiten` : T`anlegen`}` }));
    else if (p.shape) box = shaped(p.shape, cur?.value, x => write(x === undefined ? undefined : fixed(x)), p.name, key, p.required);
    else if (bool) box = h('input', { type: 'checkbox', 'data-param': p.name, checked: cur?.value ?? p.default ?? false, onchange: () => write(fixed(box.checked)) });
    else box = h('input', { 'data-param': p.name, autocomplete: 'off', type: p.secret ? 'password' : 'text', value: cur && 'value' in cur ? plain(cur.value) : '',
      placeholder: p.hint ?? (!p.required && p.default != null ? plain(p.default) : ''),
      oninput: () => {
        try {
          clear();
          write(box.value === '' && !p.required ? undefined : fixed(convert(p, box.value)));
        } catch (e) { clear(e.message); changed() }
      } });
    box.hidden = Boolean(cur?.ref);
    const lost = cur?.ref && !options.some(([r]) => r === cur.ref) ? [[cur.ref, T`Quelle fehlt`]] : [];
    const from = select([['', T`Fester Wert`], ...options, ...lost], cur?.ref || '', ref => {
      box.hidden = Boolean(ref);
      clear();
      write(ref ? { ref } : p.required && !p.shape ? fixed(bool ? box.checked : '') : undefined);
      if (!ref) box.focus();
    }, { 'aria-label': T`Quelle für ${p.name}` });
    return h('div', {}, h(deep ? 'div' : 'label', {}, p.name, p.type && h('span', { className: 'mono' }, ` ${p.type}`), p.required && T` · nötig`, box),
      (options.length > 0 || lost.length > 0) && h('div', { style: 'margin-top:6px' }, from), wrong);
  }
  const arg = (b, p) => slot(b, p, () => b.args?.[p.name], x => {
    b.args ??= {};
    if (x) b.args[p.name] = x; else delete b.args[p.name];
  });
  const part = (b, key, name) => slot(b, { name, type: '', required: true }, () => b[key], x => { b[key] = x });

  function body(b) {
    if (b.type === 'function' || b.type === 'flow') {
      const i = find(b.type, b.target);
      if (!i) return [h('p', { className: 'soft' }, off(b) ? T`Diese Funktion ist abgeschaltet und läuft weiter.` : T`${b.target} gibt es nicht mehr.`)];
      return [i.desc && h('p', { className: 'soft' }, i.desc), ...i.params.map(p => arg(b, p.name === 'request' && i.request ? { ...p, hint: i.request.needed ? T`leer = einfache lokale Anfrage` : T`leer = ohne Anfrage` } : p)),
        i.request?.level > 0 && h('p', { className: 'soft' }, T`Läuft nur, wenn du angemeldet bist (ab Level ${i.request.level}).`), !i.params.length && h('p', { className: 'soft' }, T`Keine Eingaben.`)];
    }
    if (b.type === 'request') return [h('p', { className: 'soft' }, T`Alles ist freiwillig. Wähle diesen Schritt danach bei einer Funktion als Quelle für „request“. Wer angemeldet ist, steht automatisch darin.`), ...REQUEST.map(p => arg(b, p))];
    if (b.type === 'start') {
      const redraw = () => { changed(); pick(b.id) };
      return [h('p', { className: 'soft' }, T`Danach fragt der Ablauf beim Start. Mit Vorgabe läuft er auch ohne Antwort.`),
        ...b.inputs.map((x, n) => h('div', { className: 'fields' },
          field(T`Eingabe ${n + 1}`, h('input', { value: x.name, autocomplete: 'off', onchange: e => {
            const to = e.target.value.trim().replace(/\W+/g, '_');
            if (!/^[A-Za-z_]/.test(to) || b.inputs.some(y => y !== x && y.name === to)) { notice(T`Jede Eingabe braucht einen eigenen Namen, der mit einem Buchstaben beginnt.`); e.target.value = x.name; return }
            rename(`${b.id}.${x.name}`, `${b.id}.${to}`);
            x.name = to;
            redraw();
          } })),
          field(T`Art`, select(TYPES, x.type, v => { x.type = v; delete x.default; redraw() })),
          field(T`Vorgabe (leer = nötig)`, x.type === 'bool'
            ? select([['', T`keine`], ['true', T`Ja`], ['false', T`Nein`]], String(x.default ?? ''), v => { if (v) x.default = v === 'true'; else delete x.default; changed(); mark() })
            : h('input', { value: plain(x.default), autocomplete: 'off', onchange: e => {
              try { if (e.target.value === '') delete x.default; else x.default = convert({ name: x.name, type: x.type }, e.target.value); changed(); mark() } catch (err) { notice(err.message); e.target.value = plain(x.default) }
            } })),
          button(T`Eingabe entfernen`, () => { b.inputs.splice(n, 1); redraw() }, 'quiet'))),
        button(T`Eingabe hinzufügen`, () => {
          let n = b.inputs.length + 1;
          while (b.inputs.some(x => x.name === T`eingabe${n}`)) n++;
          b.inputs.push({ name: T`eingabe${n}`, type: 'str' });
          redraw();
        })];
    }
    if (b.type === 'value') {
      const kind = typeof b.value === 'number' ? 'float' : typeof b.value === 'boolean' ? 'bool' : typeof b.value === 'string' ? 'str' : 'json';
      const set = v => { b.value = v; changed(); mark() }, next = followers(b), on = next.find(f => f.on && f.p.shape) ?? next.find(f => f.on);
      const free = next.filter(f => !f.on);
      const offer = free.length > 0 && h('div', {}, h('small', {}, T`Passend für die nächsten Schritte`), h('div', { className: 'chips' }, free.map(({ step, p }) =>
        button(`${number(step.id)} · ${p.name}: ${typeName(p)}`, () => connect(b, step, p), 'chip', { title: T`Wert für „${p.name}“ in ${label(step)}` }))));
      if (on && formOf(on.p).kind !== 'json') {
        const s = formOf(on.p), box = shaped(s, b.value, v => set(v === undefined ? null : v), on.p.name, `${b.id}/value`);
        return [h('p', { className: 'soft' }, T`Für „${on.p.name}“ in Schritt ${number(on.step.id)}: `, h('span', { className: 'mono' }, typeName(on.p))),
          ['object', 'list', 'dict'].includes(s.kind) ? box : h('label', { className: s.kind === 'bool' ? 'check' : '' }, on.p.name, box), offer];
      }
      return [offer, field(T`Art`, select([['str', 'Text'], ['float', T`Zahl`], ['bool', T`Ja/Nein`], ['json', T`Liste oder JSON`]], kind,
        k => { set({ str: '', float: 0, bool: true, json: [] }[k]); pick(b.id, true) })),
      kind === 'bool' ? h('label', { className: 'check' }, h('input', { type: 'checkbox', 'data-param': 'value', checked: b.value, onchange: e => set(e.target.checked) }), T`Ja`)
        : field(T`Wert`, h('input', { 'data-param': 'value', value: plain(b.value), autocomplete: 'off', oninput: e => {
          try { bad.delete(`${b.id}/value`); set(convert({ name: T`Wert`, type: { json: 'list', float: 'float' }[kind] || '' }, e.target.value)) } catch (x) { bad.set(`${b.id}/value`, x.message); changed() }
        } }))];
    }
    if (b.type === 'text') {
      const values = h('div', { className: 'fields' });
      const fill = () => values.replaceChildren(...vars(b.template).map(name => arg(b, { name, type: '', required: true })));
      const set = t => {
        b.template = t;
        const names = vars(t), known = new Map(refs(b.id));
        b.args = Object.fromEntries(names.map(n => [n, b.args?.[n] ?? fixed('')]).filter(([, x]) => !x.ref || known.has(x.ref)));
        for (const n of names) b.args[n] ??= fixed('');
        changed();
        mark();
        fill();
      };
      const area = h('textarea', { 'data-param': 'template', value: b.template, oninput: () => set(area.value) });
      fill();
      const known = refs(b.id);
      /** Setzt {name} an die Schreibmarke und verbindet es mit dem Ergebnis. */
      const put = (ref, text) => {
        const base = text.replace(/ · Ergebnis/, '').replace(/^Start · /, '').replace(/\W+/g, '_').replace(/^(?=\d)|^_+|_+$/g, '') || T`wert`, used = b.args || {};
        let name = base, n = 2;
        while (used[name] && used[name].ref !== ref) name = `${base}_${n++}`;
        b.args = { ...used, [name]: { ref } };
        area.setRangeText(`{${name}}`, area.selectionStart, area.selectionEnd, 'end');
        b.template = area.value;
        area.focus();
        changed();
        mark();
        fill();
      };
      return [field(T`Vorlage, Werte als {name}`, area),
        known.length > 0 && h('div', {}, h('small', {}, T`Einfügen an der Schreibmarke`), h('div', { className: 'chips' }, known.map(([ref, text]) => button(text, () => put(ref, text), 'chip')))), values];
    }
    if (b.type === 'if') return [part(b, 'left', 'links'),
      field(T`Vergleich`, select(OPS, b.op, v => { b.op = v; changed(); pick(b.id) })),
      !['empty', 'not_empty'].includes(b.op) && compare(b)];
    if (b.type === 'each') return [part(b, 'list', T`Liste`), h('p', { className: 'soft' }, T`Höchstens 1000 Einträge. Das Ergebnis ist die Liste der Einzelergebnisse.`)];
    return [field(T`Form`, select(FORMATS, b.format, v => { b.format = v; changed(); mark() })), part(b, 'content', T`Inhalt`)];
  }
  /** Rechte Seite eines Vergleichs: „100“ ist eine Zahl, sobald größer/kleiner gefragt ist oder sie so aussieht. */
  const compare = b => slot(b, { name: T`rechts`, type: '', required: true }, () => b.right, x => {
    b.right = x && 'value' in x && typeof x.value === 'string' && b.op !== 'contains' && x.value.trim() !== '' && !Number.isNaN(Number(x.value)) ? fixed(Number(x.value)) : x;
  });

  ed.fields = b => {
    const at = place(b.id), run = ed.steps[b.id], item = b.target && find(b.type, b.target);
    const name = h('input', { value: b.title || '', placeholder: label({ ...b, title: '' }), autocomplete: 'off', oninput: () => { if (name.value.trim()) b.title = name.value.trim(); else delete b.title; changed(); titles() } });
    return h('div', {}, h('div', { className: 'side' }, icon(b.type), h('div', { className: 'grow' }, h('h2', {}, T`Schritt ${number(b.id)}`), h('small', { className: 'mono' }, b.target || PARTS.find(p => p.type === b.type)?.title)),
      button('✕', () => pick(null), 'quiet', { 'aria-label': T`Schritt abwählen`, title: T`Zurück zum Ablauf` })),
    h('div', { className: 'fields' }, field(T`Bezeichnung`, name), body(b)),
    run && h('div', {}, h('h3', {}, T`Letztes Ergebnis`), h('small', { className: run.status === 'error' ? 'bad' : '' }, ran(run)), run.preview != null && h('pre', { className: 'log' }, run.preview)),
    h('div', { className: 'row', style: 'margin-top:16px' },
      button(T`Kopieren`, () => ed.copy(b.id)), button(T`Ausschneiden`, () => ed.cut(b.id)), clipboard && button(T`Danach einsetzen`, () => ed.paste(b.id)),
      button(T`Löschen`, () => ed.remove(b.id)),
      item && ed.onsource && button(b.type === 'flow' ? T`Ablauf öffnen` : T`Funktion ansehen`, () => ed.onsource(item), 'quiet')));
  };
  ed.move = (id, d) => {
    const { b, list, i } = place(id);
    if (i + d < 0 || i + d >= list.length || b.type === 'start' || list[i + d].type === 'start') return;
    list.splice(i, 1);
    list.splice(i + d, 0, b);
    changed();
    pick(id);
  };
  ed.remove = id => { const { list, i } = place(id); list.splice(i, 1); changed(); pick(list[i]?.id ?? list[i - 1]?.id ?? null) };
  /** Neue Kennungen für einen Schritt samt Inhalt; Bezüge nach innen ziehen mit, nach außen bleiben sie. */
  function fresh(source) {
    const b = JSON.parse(JSON.stringify(source)), ids = new Map(), used = new Set();
    each(x => { used.add(x.id) });
    each(x => { let n = 1; while (used.has(`b${n}`)) n++; used.add(`b${n}`); ids.set(x.id, `b${n}`) }, [b]);
    each(x => {
      for (const v of slotsOf(x)) if (v?.ref) { const [id, ...rest] = v.ref.split('.'); if (ids.has(id)) v.ref = [ids.get(id), ...rest].join('.') }
    }, [b]);
    const all = [];
    each(x => { all.push(x) }, [b]);
    for (const x of all) x.id = ids.get(x.id);
    return b;
  }
  function put(source, list, at) {
    if (source.type === 'start') return notice(T`Einen Start gibt es nur einmal.`);
    const b = fresh(source);
    list.splice(at, 0, b);
    changed();
    pick(b.id);
  }
  ed.copy = id => { clipboard = JSON.parse(JSON.stringify(place(id).b)); draw(); onselect(place(id).b); notice(T`„${label(clipboard)}“ kopiert. Einsetzen mit Strg+V, auch in einem anderen Ablauf.`) };
  ed.cut = id => { ed.copy(id); ed.remove(id) };
  ed.paste = id => {
    if (!clipboard) return notice(T`Noch nichts kopiert.`);
    const at = id && place(id);
    put(clipboard, at ? at.list : ed.blocks, at ? at.i + 1 : ed.blocks.length);
  };
  ed.duplicate = id => { const { b, list, i } = place(id); put(b, list, i + 1) };
  ed.next = d => { const ids = []; each(b => { ids.push(b.id) }); const i = ids.indexOf(ed.selected); pick(ids[i < 0 ? 0 : Math.max(0, Math.min(ids.length - 1, i + d))] ?? null) };

  const slotsOf = b => [b.left, b.right, b.list, b.content, ...Object.values(b.args || {})];
  function rename(from, to) {
    each(b => {
      for (const x of slotsOf(b)) if (x?.ref === from) x.ref = to;
    });
  }

  // -------------------------------------------------------- Zeichnen

  function lines(b) {
    const val = x => x?.ref ? h('span', { className: `val ref${refName(b.id, x.ref) ? '' : ' bad'}` }, refName(b.id, x.ref) || T`Quelle fehlt`) : h('span', { className: 'val' }, plain(x?.value) || '…');
    const line = (name, x) => h('div', { className: 'line' }, h('span', {}, name), val(x));
    if (b.type === 'start') return b.inputs.map(x => line(x.name, fixed(x.default ?? T`nötig`)));
    if (b.type === 'value') return [line(T`Wert`, b)];
    if (b.type === 'text') return [h('div', { className: 'line' }, b.template || T`leere Vorlage`), ...Object.entries(b.args || {}).map(([k, x]) => line(k, x))];
    if (b.type === 'if') return [line('links', b.left), h('div', { className: 'line' }, OPS.find(o => o[0] === b.op)[1]), !['empty', 'not_empty'].includes(b.op) && line(T`rechts`, b.right)];
    if (b.type === 'each') return [line(T`Liste`, b.list)];
    if (b.type === 'output') return [line(FORMATS.find(f => f[0] === b.format)[1], b.content)];
    const params = find(b.type, b.target)?.params || [];
    const secret = new Set(params.filter(p => p.secret).map(p => p.name));
    return [...new Set([...params.filter(p => p.required).map(p => p.name), ...Object.keys(b.args || {})])]
      .map(k => line(k, secret.has(k) && b.args?.[k]?.value ? fixed('•••') : b.args?.[k]));
  }
  /** „2“ oder „2.1“ für Schritte in einem anderen. */
  function number(id, list = ed.blocks, before = '') {
    let n = 0;
    for (const b of list) {
      const own = `${before}${++n}`;
      if (b.id === id) return own;
      const deep = number(id, inner(b).flat(), own + '.');
      if (deep) return deep;
    }
    return '';
  }
  /** Schritte, die das Ergebnis dieses Schritts benutzen. */
  function users(id) {
    const out = [];
    each(b => { if (slotsOf(b).some(x => x?.ref === id || x?.ref?.startsWith(id + '.') && x.ref !== id + '.item') && b.id !== id) out.push(number(b.id)) });
    return out;
  }
  const adder = (list, main) => button(main ? T`+ Schritt` : '+', () => choose(list, list.length), 'add', { 'aria-label': T`Block hinzufügen`, title: T`Schritt am Ende hinzufügen` });
  const gap = (list, i) => h('div', { className: 'gap' }, button('+', () => choose(list, i), 'add', { 'aria-label': T`Schritt hier einfügen`, title: T`Schritt hier einfügen` }));

  function column(list, main) {
    const el = h('div', { className: 'column' }, list.map((b, i) => [b.type !== 'start' && gap(list, i), block(b, list, i)]), h('div', { className: 'gap end' }, adder(list, main)));
    el.blocks = list;
    if (main) el.dataset.main = '';
    return el;
  }
  const tool = (text, name, fn, off = false) => button(text, fn, 'quiet', { 'aria-label': name, title: name, disabled: off });
  function note(b) {
    const s = ed.steps[b.id];
    return s && (b.type !== 'start' || s.status === 'error') && h('p', { className: `ran ${s.status}` }, ran(s));
  }
  function uses(b) {
    const n = users(b.id);
    return n.length > 0 && h('p', { className: 'used' }, T`→ benutzt in Schritt ${n.join(', ')}`);
  }
  function block(b, list, i) {
    const message = [...bad].find(([k]) => k === b.id || k.startsWith(b.id + '/'))?.[1];
    const sel = ed.selected === b.id, start = b.type === 'start';
    const el = h('div', { className: `block k-${b.type}${sel ? ' sel' : ''}${message ? ' wrong' : ''}`, 'data-block': b.id },
      h('div', { className: 'head' }, h('div', { className: 'top' }, icon(b.type), h('span', { className: 'num' }, number(b.id)),
        h('button', { type: 'button', className: 'title', 'aria-expanded': String(sel) }, label(b)),
        h('div', { className: 'tools' }, tool('↑', T`Nach oben`, () => ed.move(b.id, -1), i === 0 || start || list[i - 1].type === 'start'), tool('↓', T`Nach unten`, () => ed.move(b.id, 1), i === list.length - 1 || start),
          tool('⧉', T`Duplizieren`, () => ed.duplicate(b.id), start), tool('✕', T`Entfernen`, () => ed.remove(b.id)))),
      h('div', { className: 'lines' }, lines(b)), h('div', { className: 'foot' }, uses(b), note(b)), message && h('p', { className: 'bad' }, message)),
      lists(b).length > 0 && h('div', { className: `nests n${lists(b).length}` }, lists(b).map(([k, text]) => h('div', { className: `nest in-${k}`, 'data-in': b.id }, h('small', {}, text), column(b[k])))));
    el.firstChild.addEventListener('click', e => { if (!ed.dragged && !e.target.closest('.tools')) pick(b.id) });
    drag(el.firstChild, () => ({ block: b, el }));
    return el;
  }
  const headOf = id => ed.el.querySelector(`[data-block="${CSS.escape(id)}"] > .head`);
  function titles() { each(b => { const t = headOf(b.id)?.querySelector('.title'); if (t) t.textContent = label(b) }); mark() }
  /** Zwischenstand oder Ergebnis eines Laufs an den Schritten zeigen. */
  ed.progress = steps => {
    ed.steps = steps;
    each(b => { headOf(b.id)?.querySelector('.foot').replaceChildren(...[uses(b), note(b)].filter(Boolean)); headOf(b.id)?.parentElement.classList.toggle('busy', steps[b.id]?.status === 'running') });
  };
  function draw() { ed.el.replaceChildren(column(ed.blocks, true)) }
  /** Nur die Werte in den Köpfen erneuern, damit das Feld, in dem getippt wird, stehen bleibt. */
  function mark() {
    each(b => {
      const head = headOf(b.id);
      head?.querySelector('.lines').replaceChildren(...lines(b).flat().filter(Boolean));
      head?.querySelector('.foot').replaceChildren(...[uses(b), note(b)].filter(Boolean));
    });
  }

  // -------------------------------------------------------- Hinzufügen

  /** what: Baustein aus PARTS oder Eintrag aus dem Katalog. */
  function insert(what, list, at) {
    const after = !list && ed.selected && place(ed.selected);
    list ??= after ? after.list : ed.blocks;
    at ??= after ? after.i + 1 : list.length;
    if (what.type === 'start') {
      if (ed.blocks[0]?.type === 'start') return pick(ed.blocks[0].id, true);
      list = ed.blocks;
      at = 0;
    }
    const b = fresh({ id: T`neu`, type: what.type || what.kind, ...(what.make ? what.make() : { target: what.name, args: {} }) });
    list.splice(at, 0, b);
    changed();
    pick(b.id, true);
  }
  ed.insert = insert;
  const usable = () => S.items.filter(i => i.callable && (i.kind === 'function' || i.kind === 'flow' && i.name !== ed.name));

  function choose(list, at) {
    let hits = [], on = 0;
    const out = h('div', { className: 'options', role: 'listbox', id: 'blockliste', 'aria-label': T`Treffer` });
    const count = h('small', { className: 'soft', role: 'status' });
    const box = h('input', { type: 'text', role: 'combobox', 'aria-label': T`Block suchen`, 'aria-expanded': 'true', 'aria-controls': 'blockliste',
      placeholder: T`Block suchen`, autocomplete: 'off', oninput: () => { on = 0; fill() },
      onkeydown: e => {
        const d = { ArrowDown: 1, ArrowUp: -1 }[e.key];
        if (d) { e.preventDefault(); on = Math.max(0, Math.min(hits.length - 1, on + d)); fill() }
        if (e.key === 'Enter') { e.preventDefault(); take(hits[on]) }
      } });
    const take = x => { if (x) { d.close(); insert(x, list, at) } };
    function fill() {
      const text = box.value.trim().toLowerCase();
      const parts = PARTS.filter(p => (`${p.title} ${p.desc}`).toLowerCase().includes(text) && !(p.type === 'start' && ed.blocks[0]?.type === 'start'));
      const group = x => x.type ? T`Bausteine` : x.kind === 'flow' ? T`Abläufe als Schritt` : x.mod, seen = new Set();
      const mine = i => i.source === 'home' ? 0 : 1, kind = i => i.kind === 'flow' ? 0 : 1;
      const all = text ? search(text, usable()) : usable().sort((a, b) => kind(a) - kind(b) || a.kind === 'function' && (mine(a) - mine(b) || a.mod.localeCompare(b.mod)) || a.name.localeCompare(b.name));
      const closed = text ? search(text, S.items.filter(i => i.kind === 'function' && !i.callable)) : [];
      hits = [...parts, ...all];
      count.textContent = `${all.length} ${text ? T`Treffer` : T`Funktionen und Abläufe`}`;
      out.replaceChildren(...hits.flatMap((x, i) => {
        const g = group(x), head = !text && !seen.has(g) && h('h3', { role: 'presentation' }, g);
        seen.add(g);
        return [head, h('button', { type: 'button', className: 'item', role: 'option', id: `o${i}`, tabIndex: -1, title: x.desc,
          'aria-selected': String(i === on), onclick: () => take(x) }, h('span', {}, x.type ? x.title : x.kind === 'flow' ? x.title : x.name), h('small', {}, x.type ? T`Baustein` : x.kind === 'flow' ? T`Ablauf` : T`Funktion`))].filter(Boolean);
      }), ...closed.map(x => h('button', { type: 'button', className: 'item', disabled: true }, h('span', {}, x.name), h('small', {}, x.reason))));
      if (!hits.length && !closed.length) out.append(h('p', { className: 'soft' }, T`Nichts gefunden.`));
      box.setAttribute('aria-activedescendant', hits.length ? `o${on}` : '');
      if (on) out.querySelector(`#o${on}`).scrollIntoView({ block: 'nearest' }); else out.scrollTop = 0;
    }
    const d = dialog(T`Block hinzufügen`, [h('div', { style: 'margin-top:12px' }, box, count), out]);
    fill();
    box.focus();
  }

  // -------------------------------------------------------- Ziehen

  /** Alle Stellen, an die ein Block passt: vor jedem Block und am Ende jeder Liste, nie in sich selbst. */
  function slots(moving) {
    const out = [];
    const skip = moving?.id;
    for (const col of ed.el.querySelectorAll('div')) {
      if (!col.blocks) continue;
      let inside = false;
      for (let n = col; n && n !== ed.el; n = n.parentElement) if (skip && n.dataset.in === skip) inside = true;
      if (inside) continue;
      const box = col.getBoundingClientRect(), heads = [...col.children].filter(c => c.matches('.block'));
      heads.forEach((c, i) => out.push({ list: col.blocks, at: i, x: box.left, w: box.width, y: c.getBoundingClientRect().top - 4 }));
      out.push({ list: col.blocks, at: heads.length, x: box.left, w: box.width, y: col.lastChild.getBoundingClientRect().top - 3 });
    }
    return out;
  }
  function drag(handle, source) {
    handle.addEventListener('pointerdown', down => {
      if (down.button || down.target.closest('input,select,textarea,.tools')) return;
      ed.dragged = false;
      const src = source(), line = h('div', { className: 'slot', hidden: true });
      let best = null;
      const move = e => {
        if (!ed.dragged) {
          if (Math.hypot(e.clientX - down.clientX, e.clientY - down.clientY) < 6) return;
          ed.dragged = true;
          document.body.append(line);
          src.el?.classList.add('drag');
        }
        const area = ed.el.parentElement.getBoundingClientRect(), pane = ed.el.closest('#flows > *'), edge = pane.getBoundingClientRect();
        if (e.clientY > edge.bottom - 40) pane.scrollBy(0, 14); else if (e.clientY < edge.top + 130) pane.scrollBy(0, -14);
        best = src.block || e.clientX > area.left && e.clientX < area.right
          ? slots(src.block).reduce((a, s) => { s.d = Math.abs(e.clientY - s.y) + Math.max(s.x - e.clientX, e.clientX - s.x - s.w, 0); return !a || s.d < a.d ? s : a }, null) : null;
        line.hidden = !best;
        if (best) Object.assign(line.style, { left: `${best.x}px`, top: `${best.y}px`, width: `${best.w}px` });
      };
      const done = e => {
        removeEventListener('pointermove', move);
        removeEventListener('pointerup', done);
        removeEventListener('pointercancel', done);
        line.remove();
        src.el?.classList.remove('drag');
        if (!ed.dragged) return;
        setTimeout(() => { ed.dragged = false });  // der Klick danach gehört noch zum Ziehen
        if (!best || e.type === 'pointercancel') return;
        if (src.add) return insert(src.add, best.list, best.at);
        const from = place(src.block.id);
        if (src.block.type === 'start') return notice(T`Der Start bleibt oben.`);
        from.list.splice(from.i, 1);
        if (best.list === ed.blocks && best.at === 0 && ed.blocks[0]?.type === 'start') best.at = 1;
        best.list.splice(best.at - (best.list === from.list && from.i < best.at ? 1 : 0), 0, src.block);
        changed();
        pick(src.block.id);
      };
      addEventListener('pointermove', move);
      addEventListener('pointerup', done);
      addEventListener('pointercancel', done);
    });
  }
  /** Zeile aus dem Katalog lässt sich ins Raster ziehen. */
  ed.dragFrom = (handle, what) => drag(handle, () => ({ add: what }));

  // -------------------------------------------------------- Speichern

  ed.save = async () => {
    const local = [...bad].find(([k]) => k.includes('/') && place(k.split('/')[0]));
    if (local) { pick(local[0].split('/')[0]); throw new Error(local[1]) }
    bad.clear();
    try {
      await api('flow/save', { name: ed.name, title: ed.title, desc: ed.desc || '', timeout: ed.timeout || null, blocks: ed.blocks });
    } catch (e) {
      const m = /^Block (\S+): (.*)$/s.exec(e.message);
      if (!m || !place(m[1])) throw e;
      bad.set(m[1], m[2]);
      pick(m[1]);
      throw new Error(`${label(place(m[1]).b)}: ${m[2]}`);
    }
    ed.dirty = false;
    past.length = future.length = 0;  // ab hier hilft die gespeicherte Fassung
    ed.versions++;
    draw();
    onchange();
  };
  ed.label = id => { const at = place(id); return at && `${number(id)}. ${label(at.b)}` };
  ed.mark = (id, text) => { bad.set(id, text); draw() };
  draw();
  return ed;
}
