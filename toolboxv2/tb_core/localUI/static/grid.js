// Raster: Blöcke rasten untereinander ein, „Wenn“ und „Für jedes“ umschließen andere (specs E8, E10, §4).
import { S, api, button, dialog, field, find, h, isaaOn, notice, search, select, typeWords } from './core.js';

const OPS = [['eq', 'ist gleich'], ['ne', 'ist ungleich'], ['gt', 'ist größer als'], ['lt', 'ist kleiner als'],
  ['contains', 'enthält'], ['empty', 'ist leer'], ['not_empty', 'ist nicht leer']];
const FORMATS = [['text', 'Text'], ['table', 'Tabelle'], ['html', 'HTML']];
const TYPES = [['str', 'Text'], ['int', 'Ganze Zahl'], ['float', 'Zahl'], ['bool', 'Ja/Nein']];
const fixed = value => ({ value });
export const PARTS = [
  { type: 'start', title: 'Start', desc: 'Eingaben des Ablaufs', make: () => ({ inputs: [] }) },
  { type: 'value', title: 'Wert', desc: 'Ein fester Wert', make: () => ({ value: '' }) },
  { type: 'text', title: 'Text', desc: 'Vorlage mit {name}', make: () => ({ template: '', args: {} }) },
  { type: 'if', title: 'Wenn / Sonst', desc: 'Vergleicht und verzweigt', make: () => ({ left: fixed(''), op: 'eq', right: fixed(''), then: [], else: [] }) },
  { type: 'each', title: 'Für jedes', desc: 'Wiederholt für jeden Eintrag einer Liste', make: () => ({ list: fixed([]), do: [] }) },
  { type: 'output', title: 'Ausgabe', desc: 'Zeigt Text, Tabelle oder HTML', make: () => ({ format: 'text', content: fixed('') }) },
];
const lists = b => b.type === 'if' ? [['then', 'dann'], ['else', 'sonst']] : b.type === 'each' ? [['do', 'für jeden Eintrag']] : [];
const inner = b => lists(b).map(([k]) => b[k] ??= []);
const vars = t => [...new Set([...t.matchAll(/(?<!\{)\{([A-Za-z_]\w*)\}(?!\})/g)].map(m => m[1]))];

/** Text aus einem Feld in den Typ des Parameters. Wirft mit einem Satz. */
function convert(p, text) {
  const w = typeWords(p);
  if (!w.size || w.has('str') || w.has('any')) return text;
  if (w.has('int') || w.has('float')) {
    const n = Number(text.replace(',', '.'));
    if (text.trim() === '' || Number.isNaN(n) || w.has('int') && !w.has('float') && !Number.isInteger(n)) throw new Error(`${p.name}: Zahl erwartet`);
    return n;
  }
  if (['list', 'dict', 'tuple', 'set'].some(t => w.has(t))) {
    try { return JSON.parse(text) } catch { throw new Error(`${p.name}: JSON erwartet, z. B. [1, 2]`) }
  }
  return text;
}
const plain = v => v == null ? '' : typeof v === 'string' ? v : JSON.stringify(v);

/** inline: Felder stehen im Block (einfach), sonst holt sie sich die Seite mit fields() (Profi). */
export function editor(flow, { inline = false, onselect = () => {}, onchange = () => {} } = {}) {
  const ed = { name: flow.name, title: flow.title, blocks: flow.blocks, dirty: false, selected: null, el: h('div', { className: 'stack' }) };
  const bad = new Map();  // Block-id -> Meldung

  function each(fn, list = ed.blocks, seen = []) {
    seen = [...seen];
    for (const [i, b] of list.entries()) {
      if (fn(b, list, i, seen) === false) return false;
      if (b.type === 'start') { seen.push(...b.inputs.map(x => [`${b.id}.${x.name}`, `Start · ${x.name}`])); continue }
      for (const l of inner(b)) if (each(fn, l, b.type === 'each' ? [...seen, [`${b.id}.item`, 'Eintrag der Liste']] : seen) === false) return false;
      seen.push([b.id, `${label(b)} · Ergebnis`]);
    }
  }
  const place = id => { let hit; each((b, list, i, seen) => b.id !== id || (hit = { b, list, i, seen }, false)); return hit };
  const off = b => !isaaOn() && String(b.target).toLowerCase().includes('isaa');
  function label(b) {
    if (b.target) return off(b) ? 'Abgeschaltete Funktion' : b.type === 'flow' ? find('flow', b.target)?.title || b.target : b.target;
    return PARTS.find(p => p.type === b.type)?.title || b.type;
  }
  /** Name eines Bezugs an dieser Stelle; doppelte Namen bekommen ihre Nummer. */
  function refs(id) {
    const seen = place(id)?.seen || [], count = {};
    return seen.map(([ref, text]) => [ref, (count[text] = (count[text] || 0) + 1) > 1 ? `${text} (${count[text]})` : text]);
  }
  const refName = (id, ref) => refs(id).find(([r]) => r === ref)?.[1];

  function changed() { ed.dirty = true; onchange() }
  function pick(id, focus = false) {
    ed.selected = id;
    draw();
    onselect(id && place(id)?.b);
    if (focus) (inline ? ed.el : document).querySelector(inline ? '.block.sel .edit input, .block.sel .edit select, .block.sel .edit textarea' : 'aside.right input, aside.right select, aside.right textarea')?.focus();
  }
  ed.select = pick;

  // -------------------------------------------------------- Felder eines Blocks

  /** Ein Eingang: fester Wert oder Ergebnis eines früheren Blocks. get/set lesen und schreiben {value} | {ref}. */
  function slot(b, p, get, set) {
    const cur = get(), options = refs(b.id), key = `${b.id}/${p.name}`;
    const w = typeWords(p), bool = w.has('bool') && !w.has('str');
    const write = x => { set(x); changed(); mark() };
    const wrong = h('span', { className: 'bad' }, bad.get(key) || '');
    const clear = text => { text ? bad.set(key, text) : bad.delete(key); wrong.textContent = text || '' };
    let box;
    if (bool) box = h('input', { type: 'checkbox', 'data-param': p.name, checked: cur?.value ?? p.default ?? false, onchange: () => write(fixed(box.checked)) });
    else box = h('input', { 'data-param': p.name, autocomplete: 'off', type: p.secret ? 'password' : 'text', value: cur && 'value' in cur ? plain(cur.value) : '',
      placeholder: !p.required && p.default != null ? plain(p.default) : '',
      oninput: () => {
        try {
          clear();
          write(box.value === '' && !p.required ? undefined : fixed(convert(p, box.value)));
        } catch (e) { clear(e.message); changed() }
      } });
    box.hidden = Boolean(cur?.ref);
    const lost = cur?.ref && !options.some(([r]) => r === cur.ref) ? [[cur.ref, 'Quelle fehlt']] : [];
    const from = select([['', 'Fester Wert'], ...options, ...lost], cur?.ref || '', ref => {
      box.hidden = Boolean(ref);
      clear();
      write(ref ? { ref } : p.required ? fixed(bool ? box.checked : '') : undefined);
      if (!ref) box.focus();
    }, { 'aria-label': `Quelle für ${p.name}` });
    return h('div', {}, h('label', {}, p.name, p.type && h('span', { className: 'mono' }, ` ${p.type}`), p.required && ' · nötig', box),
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
      if (!i) return [h('p', { className: 'soft' }, off(b) ? 'Diese Funktion ist abgeschaltet und läuft weiter.' : `${b.target} gibt es nicht mehr.`)];
      return [i.desc && h('p', { className: 'soft' }, i.desc), ...i.params.map(p => arg(b, p)), !i.params.length && h('p', { className: 'soft' }, 'Keine Eingaben.')];
    }
    if (b.type === 'start') {
      const redraw = () => { changed(); pick(b.id) };
      return [h('p', { className: 'soft' }, 'Danach fragt der Ablauf beim Start. Mit Vorgabe läuft er auch ohne Antwort.'),
        ...b.inputs.map((x, n) => h('div', { className: 'fields' },
          field(`Eingabe ${n + 1}`, h('input', { value: x.name, autocomplete: 'off', onchange: e => {
            const to = e.target.value.trim().replace(/\W+/g, '_');
            if (!/^[A-Za-z_]/.test(to) || b.inputs.some(y => y !== x && y.name === to)) { notice('Jede Eingabe braucht einen eigenen Namen, der mit einem Buchstaben beginnt.'); e.target.value = x.name; return }
            rename(`${b.id}.${x.name}`, `${b.id}.${to}`);
            x.name = to;
            redraw();
          } })),
          field('Art', select(TYPES, x.type, v => { x.type = v; delete x.default; redraw() })),
          field('Vorgabe (leer = nötig)', x.type === 'bool'
            ? select([['', 'keine'], ['true', 'Ja'], ['false', 'Nein']], String(x.default ?? ''), v => { if (v) x.default = v === 'true'; else delete x.default; changed(); mark() })
            : h('input', { value: plain(x.default), autocomplete: 'off', onchange: e => {
              try { if (e.target.value === '') delete x.default; else x.default = convert({ name: x.name, type: x.type }, e.target.value); changed(); mark() } catch (err) { notice(err.message); e.target.value = plain(x.default) }
            } })),
          button('Eingabe entfernen', () => { b.inputs.splice(n, 1); redraw() }, 'quiet'))),
        button('Eingabe hinzufügen', () => {
          let n = b.inputs.length + 1;
          while (b.inputs.some(x => x.name === `eingabe${n}`)) n++;
          b.inputs.push({ name: `eingabe${n}`, type: 'str' });
          redraw();
        })];
    }
    if (b.type === 'value') {
      const kind = typeof b.value === 'number' ? 'float' : typeof b.value === 'boolean' ? 'bool' : typeof b.value === 'string' ? 'str' : 'json';
      const set = v => { b.value = v; changed(); mark() };
      return [field('Art', select([['str', 'Text'], ['float', 'Zahl'], ['bool', 'Ja/Nein'], ['json', 'Liste oder JSON']], kind,
        k => { set({ str: '', float: 0, bool: true, json: [] }[k]); pick(b.id, true) })),
      kind === 'bool' ? h('label', { className: 'check' }, h('input', { type: 'checkbox', 'data-param': 'value', checked: b.value, onchange: e => set(e.target.checked) }), 'Ja')
        : field('Wert', h('input', { 'data-param': 'value', value: plain(b.value), autocomplete: 'off', oninput: e => {
          try { bad.delete(`${b.id}/value`); set(convert({ name: 'Wert', type: { json: 'list', float: 'float' }[kind] || '' }, e.target.value)) } catch (x) { bad.set(`${b.id}/value`, x.message); changed() }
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
      return [field('Vorlage, Werte als {name}', area), values];
    }
    if (b.type === 'if') return [part(b, 'left', 'links'),
      field('Vergleich', select(OPS, b.op, v => { b.op = v; changed(); pick(b.id) })),
      !['empty', 'not_empty'].includes(b.op) && compare(b)];
    if (b.type === 'each') return [part(b, 'list', 'Liste'), h('p', { className: 'soft' }, 'Höchstens 1000 Einträge. Das Ergebnis ist die Liste der Einzelergebnisse.')];
    return [field('Form', select(FORMATS, b.format, v => { b.format = v; changed(); mark() })), part(b, 'content', 'Inhalt')];
  }
  /** Rechte Seite eines Vergleichs: „100“ ist eine Zahl, sobald größer/kleiner gefragt ist oder sie so aussieht. */
  const compare = b => slot(b, { name: 'rechts', type: '', required: true }, () => b.right, x => {
    b.right = x && 'value' in x && typeof x.value === 'string' && b.op !== 'contains' && x.value.trim() !== '' && !Number.isNaN(Number(x.value)) ? fixed(Number(x.value)) : x;
  });

  ed.fields = b => {
    const at = place(b.id);
    const move = d => { at.list.splice(at.i, 1); at.list.splice(at.i + d, 0, b); changed(); pick(b.id) };
    return h('div', {}, !inline && h('h2', { className: 'mono' }, label(b)), h('div', { className: 'fields' }, body(b)),
      h('div', { className: 'row', style: 'margin-top:16px' },
        button('Nach oben', () => move(-1), '', { disabled: at.i === 0 }),
        button('Nach unten', () => move(1), '', { disabled: at.i === at.list.length - 1 }),
        button('Löschen', () => { at.list.splice(at.i, 1); changed(); pick(null) })));
  };

  function rename(from, to) {
    each(b => {
      for (const x of [b.left, b.right, b.list, b.content, ...Object.values(b.args || {})]) if (x?.ref === from) x.ref = to;
    });
  }

  // -------------------------------------------------------- Zeichnen

  function lines(b) {
    const val = x => x?.ref ? h('span', { className: 'val ref' }, refName(b.id, x.ref) || 'Quelle fehlt') : h('span', { className: 'val' }, plain(x?.value) || '…');
    const line = (name, x) => h('div', { className: 'line' }, h('span', {}, name), val(x));
    if (b.type === 'start') return b.inputs.map(x => line(x.name, fixed(x.default ?? 'nötig')));
    if (b.type === 'value') return [line('Wert', b)];
    if (b.type === 'text') return [h('div', { className: 'line' }, b.template || 'leere Vorlage'), ...Object.entries(b.args || {}).map(([k, x]) => line(k, x))];
    if (b.type === 'if') return [line('links', b.left), h('div', { className: 'line' }, OPS.find(o => o[0] === b.op)[1]), !['empty', 'not_empty'].includes(b.op) && line('rechts', b.right)];
    if (b.type === 'each') return [line('Liste', b.list)];
    if (b.type === 'output') return [line(FORMATS.find(f => f[0] === b.format)[1], b.content)];
    const params = find(b.type, b.target)?.params || [];
    const secret = new Set(params.filter(p => p.secret).map(p => p.name));
    return [...new Set([...params.filter(p => p.required).map(p => p.name), ...Object.keys(b.args || {})])]
      .map(k => line(k, secret.has(k) && b.args?.[k]?.value ? fixed('•••') : b.args?.[k]));
  }
  const adder = (list, props) => button('+', () => choose(list, list.length), 'add', { 'aria-label': 'Block hinzufügen', title: 'Block hinzufügen', ...props });

  function column(list, main) {
    const el = h('div', {}, list.map(block), adder(list));
    el.blocks = list;
    if (main) el.dataset.main = '';
    return el;
  }
  function block(b) {
    const message = [...bad].find(([k]) => k === b.id || k.startsWith(b.id + '/'))?.[1];
    const sel = ed.selected === b.id;
    const el = h('div', { className: `block k-${b.type}${sel ? ' sel' : ''}${message ? ' wrong' : ''}`, 'data-block': b.id },
      h('div', { className: 'head' },
        h('button', { type: 'button', className: 'title', 'aria-expanded': String(sel) }, label(b)), h('div', { className: 'lines' }, lines(b)),
        message && h('p', { className: 'bad' }, message)),
      inline && sel && h('div', { className: 'edit' }, ed.fields(b)));
    el.firstChild.addEventListener('click', () => { if (!ed.dragged) pick(sel && inline ? null : b.id) });
    drag(el.firstChild, () => ({ block: b, el }));
    return [el, lists(b).map(([k, text]) => h('div', { className: 'nest', 'data-in': b.id }, h('small', {}, text), column(b[k])))];
  }
  function draw() { ed.el.replaceChildren(column(ed.blocks, true)) }
  /** Nur die Werte in den Köpfen erneuern, damit das Feld, in dem getippt wird, stehen bleibt. */
  function mark() {
    each(b => {
      const el = ed.el.querySelector(`[data-block="${CSS.escape(b.id)}"]`);
      el?.querySelector('.lines').replaceChildren(...lines(b).filter(Boolean));
    });
  }

  // -------------------------------------------------------- Hinzufügen

  function newId() {
    const used = new Set();
    each(b => { used.add(b.id) });
    let n = 1;
    while (used.has(`b${n}`)) n++;
    return `b${n}`;
  }
  /** what: Baustein aus PARTS oder Eintrag aus dem Katalog. */
  function insert(what, list = ed.blocks, at = list.length) {
    if (what.type === 'start') {
      if (ed.blocks[0]?.type === 'start') return pick(ed.blocks[0].id, true);
      list = ed.blocks;
      at = 0;
    }
    const b = { id: newId(), type: what.type || what.kind };
    Object.assign(b, what.make ? what.make() : { target: what.name, args: {} });
    list.splice(at, 0, b);
    changed();
    pick(b.id, true);
  }
  ed.insert = insert;
  const usable = () => S.items.filter(i => i.callable && (i.kind === 'function' || i.kind === 'flow' && i.name !== ed.name));

  function choose(list, at) {
    let hits = [], on = 0;
    const out = h('div', { className: 'options', role: 'listbox', id: 'blockliste', 'aria-label': 'Treffer' });
    const box = h('input', { type: 'text', role: 'combobox', 'aria-label': 'Block suchen', 'aria-expanded': 'true', 'aria-controls': 'blockliste',
      placeholder: 'Block suchen', autocomplete: 'off', oninput: () => { on = 0; fill() },
      onkeydown: e => {
        const d = { ArrowDown: 1, ArrowUp: -1 }[e.key];
        if (d) { e.preventDefault(); on = Math.max(0, Math.min(hits.length - 1, on + d)); fill() }
        if (e.key === 'Enter') { e.preventDefault(); take(hits[on]) }
      } });
    const take = x => { if (x) { d.close(); insert(x, list, at) } };
    function fill() {
      const text = box.value.trim().toLowerCase();
      const parts = PARTS.filter(p => (`${p.title} ${p.desc}`).toLowerCase().includes(text) && !(p.type === 'start' && ed.blocks[0]?.type === 'start'));
      hits = [...parts, ...search(text, usable()).slice(0, 40)];
      out.replaceChildren(...hits.map((x, i) => h('button', { type: 'button', className: 'item', role: 'option', id: `o${i}`, tabIndex: -1,
        'aria-selected': String(i === on), onclick: () => take(x) }, h('span', {}, x.type ? x.title : x.kind === 'flow' ? x.title : x.name), h('small', {}, x.type ? 'Baustein' : x.kind === 'flow' ? 'Ablauf' : 'Funktion'))));
      if (!hits.length) out.append(h('p', { className: 'soft' }, 'Nichts gefunden.'));
      box.setAttribute('aria-activedescendant', hits.length ? `o${on}` : '');
      out.children[on]?.scrollIntoView({ block: 'nearest' });
    }
    const d = dialog('Block hinzufügen', [h('div', { style: 'margin-top:12px' }, box), out]);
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
      if (down.button || down.target.closest('input,select,textarea')) return;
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
        const area = ed.el.parentElement.getBoundingClientRect();
        best = src.block || e.clientX > area.left && e.clientX < area.right
          ? slots(src.block).reduce((a, s) => { s.d = Math.abs(e.clientY - s.y) + .3 * Math.abs(e.clientX - s.x); return !a || s.d < a.d ? s : a }, null) : null;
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
        if (src.block.type === 'start') return notice('Der Start bleibt oben.');
        from.list.splice(from.i, 1);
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
      await api('flow/save', { name: ed.name, title: ed.title, blocks: ed.blocks });
    } catch (e) {
      const m = /^Block (\S+): (.*)$/s.exec(e.message);
      if (!m || !place(m[1])) throw e;
      bad.set(m[1], m[2]);
      pick(m[1]);
      throw new Error(`${label(place(m[1]).b)}: ${m[2]}`);
    }
    ed.dirty = false;
    draw();
    onchange();
  };
  ed.mark = (id, text) => { bad.set(id, text); draw() };
  draw();
  return ed;
}
