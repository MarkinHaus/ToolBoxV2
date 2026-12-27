// Werkstatt: Mods verstehen, Funktionen anlegen, Abläufe bauen, ausführen und einsehen. Lädt erst, wenn der Reiter aufgeht.
import { KIND, S, STATUS, api, button, collect, collected, copy, dialog, field, find, guard, h, isaaOn, loadCatalog, loadRuns, notice, openApp, redraw,
  refresh, runner, search, select, watchRun, when, whole } from './core.js';
import { codeView } from './code.js';
import { PARTS, editor, icon } from './grid.js';

const $ = id => document.getElementById(id);
const DAYS = ['Mo', 'Di', 'Mi', 'Do', 'Fr', 'Sa', 'So'];

function rhythm(t) {
  if (t.type === 'every') return t.minutes === 1 ? 'Jede Minute' : `Alle ${t.minutes} Minuten`;
  if (t.type === 'daily') return `${t.days?.length ? t.days.map(d => DAYS[d]).join(', ') : 'Täglich'} ${t.time}`;
  return `Nach „${find('flow', t.after)?.title || t.after}“${{ ok: ', bei Erfolg', error: ', bei Fehler', always: '' }[t.on]}`;
}


const slug = t => t.trim().replace(/[äöüß]/gi, c => ({ ä: 'ae', ö: 'oe', ü: 'ue', ß: 'ss' }[c.toLowerCase()])).replace(/\W+/g, '_').replace(/^_+|_+$/g, '');

/** Neuen Ablauf oder Mod anlegen, wahlweise als Kopie eines Ablaufs; done(kind, name). */
function create(kind, done, copyOf = null) {
  const title = h('input', { autocomplete: 'off', required: true }), file = h('small', {});
  title.addEventListener('input', () => { file.textContent = title.value && slug(title.value) !== title.value ? `Gespeichert als ${slug(title.value)}` : '' });
  const about = h('input', { autocomplete: 'off' });
  const how = kind === 'flow' ? select([['blocks', 'Blöcke'], ['code', 'Python-Code']], 'blocks')
    : select(S.templates.map(t => [t.name, `${t.name}: ${t.desc}`]), 'basic');
  dialog(copyOf ? `„${copyOf.title}“ duplizieren` : kind === 'flow' ? 'Neuer Ablauf' : 'Neuer Mod', h('div', { className: 'fields' }, field('Name', title), file,
    !copyOf && field(kind === 'flow' ? 'Aus' : 'Vorlage', how), kind === 'mod' && field('Beschreibung', about)), 'Anlegen', async () => {
    const id = slug(title.value);
    if (kind === 'flow') await api('flow', { name: id, title: id === title.value ? '' : title.value.trim(), code: how.value === 'code', ...(copyOf ? { copy: copyOf.name } : {}) });
    else await api('mod', { name: id, template: how.value, description: about.value });
    await loadCatalog();
    if (kind === 'flow') await collect(find('flow', id));
    redraw();
    await done(kind, id);
  });
}

const TYPES = [['str', 'Text'], ['int', 'Ganze Zahl'], ['float', 'Zahl'], ['bool', 'Ja/Nein'], ['list', 'Liste'], ['dict', 'JSON-Objekt']];
/** Neue Funktion in einem eigenen Mod; done(name). Der Server prüft den Code, bevor er etwas schreibt. */
function createFunction(mod, done) {
  const own = S.items.filter(i => i.kind === 'mod' && i.editable && i.callable).map(i => i.name).sort((a, b) => a.localeCompare(b));
  const where = select([...own.map(m => [m, m]), ['', 'Neuer Mod …']], own.includes(mod) ? mod : own[0] ?? '', v => { fresh.hidden = Boolean(v) });
  const newMod = h('input', { autocomplete: 'off', value: own.includes('Werkstatt') ? '' : 'Werkstatt' }), fresh = field('Mod-Ordner heißt', newMod);
  fresh.hidden = Boolean(where.value);
  const name = h('input', { autocomplete: 'off', spellcheck: false }), about = h('input', { autocomplete: 'off', placeholder: 'Was sie tut, steht dann überall dabei' });
  const inputs = h('div', { className: 'fields' }), rows = [];
  const code = codeView('return "fertig"', { editable: true, label: 'Code' });
  const add = () => {
    const n = rows.length + 1, id = h('input', { 'aria-label': `Eingabe ${n}`, autocomplete: 'off', spellcheck: false, placeholder: 'name' });
    const type = select(TYPES, 'str', null, { 'aria-label': `Art ${n}` }), given = h('input', { 'aria-label': `Vorgabe ${n}`, autocomplete: 'off', placeholder: 'Vorgabe (leer = nötig)' });
    const row = { id, type, given }, el = h('div', { className: 'param' }, id, type, given, button('✕', () => { rows.splice(rows.indexOf(row), 1); el.remove() }, 'quiet', { 'aria-label': `${n}. Eingabe entfernen` }));
    rows.push(row);
    inputs.append(el);
    id.focus();
  };
  const d = dialog('Neue Funktion', h('div', { className: 'fields' }, h('div', { className: 'two' }, field('Name', name), field('Mod', where)), fresh, field('Beschreibung', about),
    h('div', {}, h('div', { className: 'row' }, h('span', { className: 'grow soft' }, 'Eingaben'), button('Eingabe hinzufügen', add)), inputs),
    h('div', {}, h('small', {}, 'Python-Code. Die Eingaben stehen als Variablen bereit, return gibt das Ergebnis zurück.'), code.el)), 'Anlegen', async () => {
    const { name: full } = await api('function', { mod: where.value || newMod.value.trim(), name: name.value.trim(), desc: about.value, code: code.value,
      params: rows.map(r => ({ name: r.id.value.trim(), type: r.type.value, ...(r.given.value ? { default: r.given.value } : {}) })) });
    await loadCatalog();
    redraw();
    await done(full);
  });
  d.classList.add('large');
  name.focus();
}

export function view() {
  let tab = 'flow', item = null, ed = null, runBox = null, mode = 'lib', spot = null;
  const f = { text: '', kind: '', source: '', mod: '', state: '' };
  const left = h('aside', { className: 'left' }), mid = h('section', { 'aria-label': 'Arbeitsfläche' }), right = h('aside', { className: 'right', 'aria-label': 'Einzelheiten' });
  const tabs = h('div', { className: 'tabs', role: 'tablist' }), pane = h('div', { className: 'pane', role: 'tabpanel' });
  const bar = h('div', { className: 'toolbar' });
  mid.append(tabs, bar, pane);
  $('flows').replaceChildren(left, mid, right);

  // ---- links: „Abläufe & Mods“ zum Öffnen, „Bausteine“ zum Einfügen
  const catalog = h('div', { className: 'catalog' }), filters = h('div', { className: 'fields' }), problems = h('div', { className: 'problems' }), modes = h('div', { className: 'switch', role: 'group', 'aria-label': 'Katalog' });
  const opened = new Set(['Meine Abläufe', 'Apps', 'Eigene Mods']);
  const box = h('input', { type: 'search', 'aria-label': 'Katalog durchsuchen', placeholder: 'Abläufe, Mods, Funktionen', autocomplete: 'off', oninput: e => { f.text = e.target.value; drawCatalog() } });
  left.append(h('div', { className: 'stay' }, modes, box), h('details', { className: 'filter' }, h('summary', {}, 'Filter'), filters), catalog, problems,
    h('div', { className: 'make' }, button('Neuer Ablauf', () => create('flow', made), 'main'), button('Neue Funktion', () => createFunction(item?.mod, builtFunction)), button('Neuer Mod', () => create('mod', made))));
  const made = async (kind, id) => { const i = find(kind, id); await open(i, i.blocks ? 'flow' : 'source') };
  /** Neue Funktion: im offenen Ablauf gleich als Schritt, sonst zum Ansehen und Starten. */
  const builtFunction = async name => {
    const i = find('function', name);
    if (ed && tab === 'flow') ed.insert(i); else await open(i, 'about');
    notice(`${name} ist angelegt.`);
  };
  const building = () => ed && tab === 'flow';
  function drawModes() {
    modes.replaceChildren(...[['lib', 'Abläufe & Mods'], ['add', 'Bausteine']].map(([id, text]) => h('button', { type: 'button', 'aria-pressed': String(mode === id), disabled: id === 'add' && !building(),
      title: id === 'add' && !building() ? 'Öffne zuerst einen Ablauf' : '', onclick: () => { mode = id; drawModes(); drawCatalog() } }, text)));
  }

  function drawFilters() {
    const set = k => v => { f[k] = v; drawCatalog() };
    const mods = [...new Set(S.items.map(i => i.mod).filter(Boolean))].sort((a, b) => a.localeCompare(b));
    filters.replaceChildren(
      field('Art', select([['', 'Alles'], ['function', 'Funktionen'], ['flow', 'Abläufe'], ['mod', 'Mods'], ['app', 'Apps']], f.kind, set('kind'))),
      field('Quelle', select([['', 'Alle'], ['home', 'Eigene'], ['package', 'Paket'], ['extern', 'Extern']], f.source, set('source'))),
      field('Mod', select([['', 'Alle'], ...mods.map(m => [m, m])], f.mod, set('mod'))),
      field('Zustand', select([['', 'Alle'], ['ok', 'Startbar'], ['request', 'Nur über Web-Anfrage'], ['inner', 'Nur intern'], ['terminal', 'Braucht ein Terminal'], ['broken', 'Lädt nicht']], f.state, set('state'))));
  }
  const status = i => i.callable ? 'ok' : i.terminal ? 'terminal' : i.kind !== 'function' ? 'broken' : i.reason?.includes('Web-Anfrage') ? 'request' : 'inner';
  const usable = i => building() && i.callable && ['function', 'flow'].includes(i.kind) && i.name !== ed.name;
  const planned = i => i.kind === 'flow' && S.triggers.some(t => t.flow === i.name && !t.paused);
  function row(i, insert = false) {
    const sub = i.kind === 'flow' && i.blocks ? [`${i.steps} ${i.steps === 1 ? 'Schritt' : 'Schritte'}`, collected(i) && 'auf der Übersicht', i.by_isaa && 'von isaa'].filter(Boolean).join(' · ') : i.desc;
    const el = h('button', { type: 'button', className: 'item', 'data-kind': i.kind, 'data-name': i.name, 'aria-current': String(item === i || !item && ed?.name === i.name && i.kind === 'flow'),
      disabled: insert && !i.callable, title: !i.callable && i.reason ? `${i.desc}\n${i.reason}` : insert ? `${i.desc}\nKlicken fügt ein, Ziehen legt es an die gewünschte Stelle.` : i.desc, onclick: guard(() => !ed?.dragged && (insert ? ed.insert(i) : open(i))) },
    h('span', {}, h('span', { className: 'mono' }, insert ? i.name : i.title), sub && h('small', { className: 'sub' }, sub)),
    h('small', { className: status(i) === 'broken' ? 'bad' : '' }, { ok: planned(i) ? '⏱' : i.kind === 'function' ? '' : i.kind === 'mod' && !i.editable ? 'Paket' : '', request: 'Web', inner: 'intern', terminal: 'Terminal', broken: 'Fehler' }[status(i)]));
    if (usable(i)) ed.dragFrom(el, i);
    return el;
  }
  function partRow(p) {
    const el = h('button', { type: 'button', className: 'item part', title: p.desc, 'aria-label': p.title, onclick: () => ed.dragged || ed.insert(p) }, icon(p.type), h('span', {}, p.title, h('small', { className: 'sub' }, p.desc)));
    ed.dragFrom(el, p);
    return el;
  }
  const GROUP = { flow: i => i.source === 'home' ? 'Meine Abläufe' : 'Abläufe des Pakets', app: () => 'Apps', mod: i => i.source === 'home' ? 'Eigene Mods' : 'Mods des Pakets' };
  const ORDER = ['Meine Abläufe', 'Eigene Mods', 'Apps', 'Abläufe des Pakets', 'Mods des Pakets'];
  function drawCatalog() {
    const active = f.kind || f.source || f.mod || f.state, insert = mode === 'add' && building();
    const items = S.items.filter(i => (!f.kind || i.kind === f.kind) && (!f.source || i.source === f.source) && (!f.mod || i.mod === f.mod) && (!f.state || status(i) === f.state) && (!insert || usable(i) || i.kind === 'function' && !i.callable));
    box.placeholder = insert ? 'Baustein oder Funktion suchen' : 'Abläufe, Mods, Funktionen';
    if (f.text.trim()) {
      const hits = search(f.text, items), text = f.text.trim().toLowerCase();
      const parts = building() && !active ? PARTS.filter(p => `${p.title} ${p.desc}`.toLowerCase().includes(text)) : [];
      return catalog.replaceChildren(h('h3', {}, `${hits.length + parts.length} Treffer`), ...parts.map(partRow), ...hits.slice(0, 100).map(i => row(i, insert)), hits.length > 100 ? h('small', {}, 'Tippe genauer, um mehr zu sehen.') : '');
    }
    const groups = new Map();
    for (const i of items) {
      if (!insert && i.kind === 'function' && !active) continue;  // stehen im Überblick ihres Mods
      const g = insert ? i.kind === 'flow' ? 'Abläufe als Schritt' : i.mod : (GROUP[i.kind] ?? (x => x.mod))(i);
      groups.get(g)?.push(i) ?? groups.set(g, [i]);
    }
    const own = g => groups.get(g).some(i => i.source === 'home'), rank = g => ORDER.includes(g) ? ORDER.indexOf(g) : 9;
    const sorted = [...groups.keys()].sort((a, b) => insert ? own(b) - own(a) || a.localeCompare(b) : rank(a) - rank(b) || a.localeCompare(b));
    const order = (a, b) => (b.source === 'home') - (a.source === 'home') || insert && b.callable - a.callable || a.title.localeCompare(b.title);
    catalog.replaceChildren(...[
      insert && h('p', { className: 'soft' }, ed.selected ? `Einfügen nach Schritt ${ed.label(ed.selected)}` : 'Einfügen am Ende'),
      insert && !active && h('details', { open: true }, h('summary', {}, 'Bausteine'), PARTS.map(partRow)),
      ...sorted.map(g => {
        const fill = () => d.append(...groups.get(g).sort(order).map(i => row(i, insert)));
        const d = h('details', { ontoggle: () => { opened[d.open ? 'add' : 'delete'](g); if (d.open && d.children.length === 1) fill() } }, h('summary', {}, g, h('small', {}, ` ${groups.get(g).length}`)));
        if (opened.has(g) || active) { fill(); d.open = true }
        return d;
      })].filter(Boolean));
    if (!sorted.length) catalog.append(h('p', { className: 'soft' }, 'Nichts mit diesem Filter.'));
  }
  function drawProblems() {
    problems.replaceChildren(S.errors.length ? h('details', {}, h('summary', {}, `Nicht geladen (${S.errors.length})`),
      S.errors.map(e => h('p', { style: 'margin:8px 0' }, h('small', { className: 'mono' }, e.path), h('br'), e.message))) : '');
  }

  // ---- Auswahl
  const tabsOf = i => !i ? [['flow', 'Ablauf'], ['runs', 'Verlauf'], ['triggers', 'Auslöser']]
    : i.kind === 'flow' ? [i.blocks && ['flow', 'Ablauf'], ['source', 'Quelltext'], ['runs', 'Verlauf'], ['triggers', 'Auslöser']].filter(Boolean)
      : [['about', 'Überblick'], i.path && ['source', 'Quelltext'], i.kind === 'function' && ['runs', 'Verlauf']].filter(Boolean);
  async function open(i, to, at = null) {
    if (!i) return;
    if (ed?.dirty && ed.name !== i.name && i.blocks && !confirm('Änderungen am offenen Ablauf verwerfen?')) return;
    if (i.blocks && (ed?.name !== i.name || !ed.dirty)) await load(i);
    if (!i.blocks) ed?.select(null);
    item = i;
    runBox = null;
    spot = at;
    tab = tabsOf(i).some(([t]) => t === to) ? to : tabsOf(i)[0][0];
    if (i.blocks) localStorage.setItem('localui_flow', i.name);
    draw();
  }
  async function load(i) {
    const steps = ed?.name === i.name ? ed.steps : {};
    ed = editor(await api('flow?details=1&name=' + encodeURIComponent(i.name)), { onselect: b => { drawRight(b); if (mode === 'add') drawCatalog() }, onchange: () => drawBar() });
    ed.onsource = x => open(x);
    ed.progress(steps);
  }
  const guardUnload = e => { if (ed?.dirty) e.preventDefault() };
  addEventListener('beforeunload', guardUnload);

  function drawTabs() {
    const away = ed && item && !(item.kind === 'flow' && item.name === ed.name);
    tabs.replaceChildren(...[away && button(`← Zurück zu „${ed.title || ed.name}“${ed.dirty ? ' ●' : ''}`, () => { item = find('flow', ed.name); runBox = null; tab = 'flow'; draw() }, 'back'),
      ...tabsOf(item).map(([id, text]) => h('button', { type: 'button', role: 'tab', 'aria-selected': String(tab === id), onclick: () => { tab = id; spot = null; draw() } }, text))].filter(Boolean));
  }
  const saveFlow = async () => { await ed.save(); await loadCatalog(); item = find('flow', ed.name); drawCatalog(); drawBar() };
  /** Erst die offenen Änderungen zurücknehmen, danach gespeicherte Fassungen. */
  const undo = guard(async () => {
    if (ed.undo()) return drawBar();
    if (!ed.versions) return notice('Es gibt nichts rückgängig zu machen.');
    await api('flow/undo', { name: ed.name });
    await load(find('flow', ed.name));
    await loadCatalog();
    draw();
    notice('Vorige Fassung geladen.');
  });
  const save = guard(async () => { await saveFlow(); notice('Gespeichert.') });
  const run = guard(async () => {
    if (ed.dirty) await saveFlow();
    item = find('flow', ed.name);
    ed.select(null);
    runBox = detailRunner(item);
    drawRight();
    if (runBox.needs) runBox.first().focus(); else runBox.start();
    if (matchMedia('(max-width: 1000px)').matches) right.scrollIntoView({ block: 'nearest' });
  });
  function drawBar() {
    bar.hidden = !building();
    if (bar.hidden) return;
    const can = ed.can();
    bar.replaceChildren(h('h2', {}, ed.title || ed.name), button('↶', undo, 'quiet', { 'aria-label': 'Rückgängig', title: can.undo ? 'Rückgängig (Strg+Z)' : 'Vorige gespeicherte Fassung', disabled: !can.undo && !ed.versions }),
      button('↷', () => { ed.redo(); drawBar() }, 'quiet', { 'aria-label': 'Wiederholen', title: 'Wiederholen (Strg+Umschalt+Z)', disabled: !can.redo }),
      button(ed.dirty ? 'Speichern' : 'Gesichert', save, '', { title: 'Strg+S', disabled: !ed.dirty }), button('Ausführen', run, 'main', { title: 'Strg+Eingabe' }));
  }
  /** Tasten gelten den Schritten, außer jemand schreibt gerade oder markiert Text. */
  addEventListener('keydown', e => {
    if (document.documentElement.dataset.view !== 'flows' || document.querySelector('dialog') || !building()) return;
    const key = e.key.toLowerCase(), cmd = e.ctrlKey || e.metaKey, take = fn => { e.preventDefault(); fn() };
    if (cmd && key === 's') return take(() => { if (ed.dirty) save() });
    if (cmd && key === 'enter') return take(run);
    if (e.target.closest?.('input, select, textarea') || left.contains(e.target)) return;
    if (cmd && key === 'z') return take(() => { if (e.shiftKey) ed.redo(); else ed.undo(); drawBar() });
    if (cmd && key === 'y') return take(() => { ed.redo(); drawBar() });
    if (cmd && key === 'v') return take(() => ed.paste(ed.selected));
    const id = ed.selected;
    if (!cmd && !e.altKey && ['arrowdown', 'arrowup'].includes(key) && pane.contains(e.target)) return take(() => ed.next(key === 'arrowdown' ? 1 : -1));
    if (!id) return;
    if (e.altKey && ['arrowdown', 'arrowup'].includes(key)) return take(() => ed.move(id, key === 'arrowdown' ? 1 : -1));
    if (cmd && ['c', 'x'].includes(key) && !String(getSelection())) return take(() => key === 'c' ? ed.copy(id) : ed.cut(id));
    if (cmd && key === 'd') return take(() => ed.duplicate(id));
    if (!cmd && ['delete', 'backspace'].includes(key)) return take(() => ed.remove(id));
    if (!cmd && key === 'escape') return take(() => ed.select(null));
  });

  // ---- Überblick: was ein Mod kann, in Worten statt im Code
  const PY = { null: 'None', true: 'True', false: 'False' };
  const signature = (i, more) => `${more?.is_async ? 'async ' : ''}${i.title}(${i.params.map(p => p.name + (p.type ? `: ${p.type}` : '') + (p.required ? '' : ` = ${PY[JSON.stringify(p.default)] ?? JSON.stringify(p.default)}`)).join(', ')})${more?.returns ? ` → ${more.returns}` : ''}`;
  const usedBy = i => S.items.filter(x => x.uses?.includes(i.name));
  function functionCard(i, more, big = false) {
    const users = usedBy(i);
    return h('article', { className: 'fn', 'data-fn': i.name }, h('div', { className: 'row' }, h('h3', { className: 'mono grow' }, i.title), i.reason && h('small', {}, i.reason)),
      h('code', { className: 'sig' }, signature(i, more)), (more?.doc || i.desc) && h('p', { className: 'doc' }, big ? more?.doc || i.desc : (more?.doc || i.desc).split(/\n\s*\n/)[0]),
      users.length > 0 && h('p', { className: 'used' }, 'Benutzt in ', users.map((x, n) => [n > 0 && ', ', button(x.title, guard(() => open(x)), 'link')])),
      h('div', { className: 'row' }, !big && button('Ansehen und testen', guard(() => open(i, 'about'))), more && button('Quelltext', guard(() => open(find('mod', i.mod) ?? i, 'source', { file: more.file, from: more.line, to: more.end })), big ? '' : 'quiet'),
        ed && i.callable && button('Einfügen', () => { item = find('flow', ed.name); runBox = null; tab = 'flow'; draw(); ed.insert(i) }, big ? 'main' : 'quiet', { title: `Als Schritt in „${ed.title || ed.name}“` })));
  }
  async function drawAbout() {
    const i = item, mod = find('mod', i.mod), more = mod?.callable ? await api('mod?name=' + encodeURIComponent(mod.name)) : { doc: '', files: [], functions: [] };
    if (tab !== 'about' || item?.name !== i.name || item.kind !== i.kind) return;
    const by = new Map(more.functions.map(x => [x.name, x]));
    if (i.kind === 'function') return pane.replaceChildren(h('div', { className: 'about' }, functionCard(i, by.get(i.name), true),
      h('p', { className: 'soft' }, 'Gehört zu ', button(i.mod, guard(() => open(mod)), 'link'))));
    const fns = S.items.filter(x => x.kind === 'function' && x.mod === i.mod && (i.kind === 'mod' || by.has(x.name)));
    const list = h('div', { className: 'fns' }), draw = text => list.replaceChildren(...(text ? search(text, fns) : fns).map(x => functionCard(x, by.get(x.name))));
    draw('');
    pane.replaceChildren(h('div', { className: 'about' }, h('h2', {}, i.title), h('p', { className: 'doc' }, more.doc || i.desc || 'Dieser Mod hat keine Beschreibung.'),
      i.reason && h('p', { className: 'bad' }, i.reason),
      h('p', { className: 'soft' }, `${fns.length} ${fns.length === 1 ? 'Funktion' : 'Funktionen'}, davon ${fns.filter(x => x.callable).length} startbar · ${more.files.length} ${more.files.length === 1 ? 'Datei' : 'Dateien'} · ${i.editable ? 'eigener Mod' : 'gehört zum Paket'}`),
      fns.length > 6 && h('input', { type: 'search', 'aria-label': 'Funktionen dieses Mods durchsuchen', placeholder: 'Funktionen durchsuchen', autocomplete: 'off', oninput: e => draw(e.target.value.trim()) }), list));
  }

  // ---- Quelltext
  async function drawSource() {
    const i = item, { kind, name: id } = i, files = kind === 'mod' && i.callable ? (await api('mod?name=' + encodeURIComponent(id))).files : [];
    const file = spot?.file && files.includes(spot.file) ? spot.file : files[0] ?? '';
    const src = await api(`source?kind=${kind}&name=${encodeURIComponent(id)}${files.length ? '&file=' + encodeURIComponent(file) : ''}`);
    if (tab !== 'source' || item?.name !== id || item.kind !== kind) return;
    const steps = i.blocks, code = codeView(src.text, { editable: src.editable && !steps });
    const read = steps ? 'Entsteht aus den Schritten, geändert wird im Ablauf' : 'Gehört zum Paket, nur lesbar';
    const isaa = isaaOn() && find('app', 'isaa');
    pane.replaceChildren(h('div', { className: 'toolbar' }, files.length > 1 ? select(files.map(x => [x, x]), file, v => { spot = { file: v }; guard(drawSource)() }, { 'aria-label': 'Datei' }) : '',
      h('small', { className: 'mono path' }, src.path), button('Kopieren', () => copy(code.value)),
      isaa && button('An ISAA übergeben ↗', () => openApp('isaa', '#draft=' + encodeURIComponent(`Schau dir ${src.path} an: `))),
      src.editable && !steps ? button('Quelltext sichern', guard(async () => {
        await api('source', { kind, name: id, text: code.value, ...(files.length ? { file } : {}) });
        await loadCatalog();
        item = find(kind, id) || null;
        drawCatalog();
        drawRight();
        notice('Gespeichert.');
      }), 'main') : h('small', {}, read)), code.el);
    const id2 = spot?.block && src.text.split('\n').findIndex(l => l.includes(`'id': '${spot.block}'`)) + 1;
    if (spot?.from) code.mark(spot.from, spot.to); else if (id2) code.mark(id2);
  }

  async function drawPane() {
    const now = tab;
    drawBar();
    pane.dataset.tab = tab;
    pane.className = `pane${building() ? ' dots' : ''}`;
    if (tab === 'flow') return ed ? pane.replaceChildren(ed.el) : drawStart();
    if (tab === 'about') return drawAbout();
    if (tab === 'source') return drawSource();
    await loadRuns();
    if (tab !== now) return;
    if (tab === 'runs') {
      const rows = S.recent.filter(r => r.kind !== 'cli' && (!item || r.kind === item.kind && r.name === item.name));
      return pane.replaceChildren(h('div', { className: 'toolbar' }, h('h2', {}, item ? `Verlauf: ${item.title}` : 'Verlauf'), item && button('Alle zeigen', () => { item = null; runBox = null; draw() })),
        rows.length ? h('div', { className: 'wide' }, h('table', {}, h('thead', {}, h('tr', {}, ['Wann', 'Was', 'Durch', 'Zustand', 'Dauer', ''].map(t => h('th', {}, t)))),
          h('tbody', {}, rows.map(r => h('tr', {}, h('td', {}, when(r.started)), h('td', {}, r.kind === 'ask' ? 'Frage' : find(r.kind, r.name)?.title || r.name),
            h('td', {}, { button: 'Knopf', schedule: 'Zeitplan', after: 'Ablauf', ask: 'Frage' }[r.trigger]), h('td', { className: r.status === 'error' ? 'bad' : '' }, STATUS[r.status]),
            h('td', {}, r.status === 'running' ? '' : `${r.seconds.toLocaleString('de')} s`), h('td', {}, button('Ansehen', guard(async () => showRun(await whole(r)))))))))) : h('p', { className: 'empty' }, 'Noch nichts gelaufen.'));
    }
    drawTriggers();
  }
  function drawStart() {
    const last = find('flow', localStorage.getItem('localui_flow'));
    pane.replaceChildren(h('div', { className: 'about' }, h('h2', {}, 'Werkstatt'), h('p', { className: 'soft' }, 'Links einen Ablauf öffnen oder anlegen. Ein Mod zeigt, was er kann; jede Funktion lässt sich hier testen und als Schritt in einen Ablauf setzen.'),
      last?.blocks && h('div', { className: 'row' }, button(`Weiter mit „${last.title}“`, guard(() => open(last)), 'main'))));
  }
  function showRun(r) {
    const i = find(r.kind, r.name) || { kind: r.kind, name: r.name, title: r.kind === 'ask' ? 'Frage' : r.name, desc: '', params: [], callable: false, gone: true };
    item = i.gone ? null : i;
    ed?.select(null);
    runBox = runner(i, { all: true, last: r });
    if (i.gone) {
      runBox.querySelector('form').hidden = true;
      runBox.prepend(...Object.entries(r.args).map(([k, v]) => h('p', {}, h('small', {}, `${k}: `), String(v))));
    }
    drawRight();
    if (ed?.name !== r.name || r.kind !== 'flow') return;
    ed.progress(r.steps || {});
    if (r.block) ed.mark(r.block, r.error);
  }

  // ---- Auslöser
  function drawTriggers() {
    const flows = S.items.filter(i => i.kind === 'flow' && i.callable), of = item?.kind === 'flow' ? item.name : '';
    const rows = S.triggers.filter(t => !of || t.flow === of);
    const act = (action, t) => guard(async () => { await api('trigger', { action, id: t.id }); await loadRuns(); draw() });
    pane.replaceChildren(h('div', { className: 'toolbar' }, h('h2', {}, of ? `Auslöser: ${item.title}` : 'Auslöser'), of && button('Alle zeigen', () => { item = null; draw() }), button('Auslöser hinzufügen', () => newTrigger(flows, of), 'main')),
      rows.length ? h('div', { className: 'wide' }, h('table', {}, h('thead', {}, h('tr', {}, ['Ablauf', 'Wann', 'Nächster Lauf', ''].map(t => h('th', {}, t)))),
        h('tbody', {}, rows.map(t => h('tr', {}, h('td', {}, find('flow', t.flow)?.title || t.flow), h('td', {}, rhythm(t)),
          h('td', {}, t.paused ? 'pausiert' : t.next ? when(t.next) : t.type === 'after' ? 'danach' : 'läuft in einem anderen Fenster', t.missed > 0 && h('div', { className: 'soft' }, `${t.missed} verpasst, wird nicht nachgeholt`)),
          h('td', {}, h('div', { className: 'row' }, button(t.paused ? 'Fortsetzen' : 'Pausieren', act(t.paused ? 'resume' : 'pause', t)), button('Löschen', act('delete', t))))))))) : h('p', { className: 'empty' }, 'Noch keine. Ein Auslöser startet einen Ablauf nach Zeitplan oder nach einem anderen Ablauf.'),
      h('p', { className: 'soft', style: 'margin-top:16px' }, 'Zeitpläne laufen, solange ToolBox auf diesem Rechner offen ist.'));
  }
  function newTrigger(flows, of) {
    if (!flows.length) return notice('Lege zuerst einen Ablauf an.');
    const flow = select(flows.map(i => [i.name, i.title]), of && flows.some(i => i.name === of) ? of : flows[0].name);
    const minutes = h('input', { type: 'number', min: 1, value: '60' }), time = h('input', { type: 'time', value: '08:00' });
    const days = DAYS.map((d, n) => h('label', { className: 'check' }, h('input', { type: 'checkbox', value: String(n) }), d));
    const after = select(flows.map(i => [i.name, i.title]), flows[0].name), on = select([['ok', 'bei Erfolg'], ['error', 'bei Fehler'], ['always', 'immer']], 'ok');
    const more = h('div', { className: 'fields' });
    const kind = select([['daily', 'Zu einer Uhrzeit'], ['every', 'Alle paar Minuten'], ['after', 'Nach einem anderen Ablauf']], 'daily', v => fill(v));
    const fill = v => more.replaceChildren(...{ every: [field('Minuten', minutes)], after: [field('Nach', after), field('Bedingung', on)],
      daily: [field('Uhrzeit', time), h('div', {}, h('small', {}, 'Tage (keiner gewählt = täglich)'), h('div', { className: 'row' }, days))] }[v]);
    fill('daily');
    dialog('Auslöser hinzufügen', h('div', { className: 'fields' }, field('Ablauf', flow), field('Wann', kind), more), 'Einschalten', async () => {
      const t = { action: 'set', flow: flow.value, type: kind.value };
      if (t.type === 'every') t.minutes = Number(minutes.value);
      if (t.type === 'daily') Object.assign(t, { time: time.value, days: days.map(d => d.firstChild).filter(x => x.checked).map(x => Number(x.value)) });
      if (t.type === 'after') Object.assign(t, { after: after.value, on: on.value });
      await api('trigger', t);
      await loadRuns();
      draw();
    });
  }

  // ---- rechts: Schritt, Ablauf oder Eintrag
  /** Formular und Ergebnis; ein Lauf des offenen Ablaufs zeigt sich zugleich an jedem Schritt. */
  const detailRunner = i => runner(i, { all: true, timeout: i.kind === 'flow' && !i.blocks, before: async () => { if (ed?.dirty && ed.name === i.name) await saveFlow() },
    onstart: id => {
      if (i.kind !== 'flow' || ed?.name !== i.name) return;
      const mine = ed, show = r => { if (ed?.name === mine.name) { ed.progress(r.end?.steps ? merge(r) : r.steps); if (r.end?.block) ed.mark(r.end.block, r.end.error) } };
      ed.progress({});
      show(watchRun(id, show));
    } });
  const merge = r => Object.fromEntries(Object.entries(r.end.steps).map(([k, s]) => [k, { ...s, preview: r.steps[k]?.preview }]));
  const remove = i => guard(async () => {
    if (!confirm(`„${i.title}“ mit allen Fassungen und Auslösern löschen?`)) return;
    await api('flow/delete', { name: i.name });
    if (ed?.name === i.name) ed = null;
    item = runBox = null;
    tab = 'flow';
    mode = 'lib';
    await refresh();
    draw();
  });
  function flowFields() {
    const title = h('input', { value: ed.title || '', placeholder: ed.name, autocomplete: 'off', oninput: () => { ed.set({ title: title.value }); bar.querySelector('h2').textContent = title.value || ed.name } });
    const about = h('textarea', { rows: 2, value: ed.desc || '', oninput: () => ed.set({ desc: about.value }) });
    const limit = h('input', { type: 'number', min: 1, max: 86400, value: ed.timeout || 300, oninput: () => { if (limit.checkValidity() && limit.value) ed.set({ timeout: Number(limit.value) }) } });
    return h('details', { open: true }, h('summary', {}, 'Eigenschaften'), h('div', { className: 'fields' }, field('Titel', title), field('Beschreibung', about), field('Zeitgrenze in Sekunden', limit)));
  }
  function drawRight(block = null) {
    if (block && tab === 'flow') return right.replaceChildren(ed.fields(block), h('div', { style: 'margin-top:8px' }, button('Im Quelltext zeigen', guard(async () => { if (ed.dirty) return notice('Speichere zuerst, dann steht der Schritt im Quelltext.'); await open(find('flow', ed.name), 'source', { block: block.id }) }), 'quiet')));
    const i = item || !runBox && tab === 'flow' && ed && find('flow', ed.name);
    if (!i) return right.replaceChildren(runBox || h('p', { className: 'empty' }, 'Hier stehen Einzelheiten zu dem, was du auswählst.'));
    if (i.callable && ['function', 'flow'].includes(i.kind)) runBox ??= detailRunner(i);
    const mine = S.triggers.filter(t => t.flow === i.name && i.kind === 'flow'), edits = building() && ed.name === i.name;
    right.replaceChildren(...[h('h2', { className: 'mono' }, i.name), i.title !== i.name && !i.name.endsWith(`.${i.title}`) && h('p', {}, i.title), i.desc && !edits && h('p', { className: 'soft' }, i.desc),
      h('small', {}, [KIND[i.kind], { home: 'eigen', package: 'Paket', extern: 'extern' }[i.source], i.by_isaa && 'Von isaa'].filter(Boolean).join(' · ')),
      i.reason && h('p', { className: status(i) === 'broken' ? 'bad' : 'soft' }, i.reason),
      h('div', { className: 'row', style: 'margin-top:12px' }, (['function', 'flow'].includes(i.kind) && i.callable || collected(i)) && button(collected(i) ? 'Aus Sammlung nehmen' : 'Sammeln', guard(async () => { const on = !collected(i); await collect(i); redraw(); drawRight(); notice(on ? `„${i.title}“ liegt jetzt als Karte auf der Übersicht.` : 'Von der Übersicht genommen.') }), '', { title: 'Als Karte auf der Übersicht' }),
        i.kind === 'app' && button('Öffnen', () => openApp(i.name), 'main'),
        i.kind === 'mod' && i.editable && button('Funktion hinzufügen', () => createFunction(i.name, async name => open(find('function', name), 'about'))),
        i.terminal && button('Befehl kopieren', () => copy(i.command)),
        i.blocks && button('Duplizieren', () => create('flow', made, i)),
        i.blocks && i.editable && button('Löschen', remove(i))),
      runBox, edits && flowFields(),
      i.kind === 'flow' && i.command && h('div', {}, h('h3', {}, 'Im Terminal'), h('div', { className: 'row' }, h('code', { className: 'grow' }, i.command), button('Kopieren', () => copy(i.command)))),
      i.kind === 'flow' && mine.length > 0 && h('div', {}, h('h3', {}, 'Auslöser'), mine.map(t => h('p', { className: 'soft' }, `${rhythm(t)}${t.paused ? ', pausiert' : ''}`))),
      i.kind === 'mod' && h('div', {}, h('h3', {}, 'Funktionen'), S.items.filter(x => x.kind === 'function' && x.mod === i.name).map(x => row(x)))].filter(Boolean));
  }

  function draw() { mid.scrollTop = 0; if (!building()) mode = 'lib'; drawTabs(); drawModes(); drawCatalog(); guard(drawPane)(); drawRight() }
  /** Nach neuen Daten: offene Felder und Ergebnisse bleiben stehen. */
  function update() {
    if (item && !(item = find(item.kind, item.name) || null)) tab = 'flow';
    if (ed && !find('flow', ed.name)) { ed = null; draw() }
    drawFilters();
    drawCatalog();
    drawProblems();
    if (tab === 'runs' || tab === 'triggers') guard(drawPane)();
    if (tab === 'flow' && ed && !pane.contains(document.activeElement) && !right.contains(document.activeElement)) ed.select(ed.selected);
    if (!right.contains(document.activeElement) && !ed?.selected) drawRight();
  }
  drawFilters();
  drawProblems();
  draw();
  return { update, open: guard(open), focus: () => {} };
}
