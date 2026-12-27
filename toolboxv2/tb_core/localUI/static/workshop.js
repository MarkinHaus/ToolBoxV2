// Werkstatt: Katalog, Abläufe aus Blöcken, Quelltext, Verlauf und Auslöser. Lädt erst, wenn der Reiter aufgeht.
import { KIND, S, STATUS, api, button, collect, collected, copy, dialog, field, find, guard, h, loadCatalog, loadRuns, notice, openApp, redraw,
  refresh, runner, search, select, when } from './core.js';
import { PARTS, editor } from './grid.js';

const $ = id => document.getElementById(id);
const DAYS = ['Mo', 'Di', 'Mi', 'Do', 'Fr', 'Sa', 'So'];

function rhythm(t) {
  if (t.type === 'every') return t.minutes === 1 ? 'Jede Minute' : `Alle ${t.minutes} Minuten`;
  if (t.type === 'daily') return `${t.days?.length ? t.days.map(d => DAYS[d]).join(', ') : 'Täglich'} ${t.time}`;
  return `Nach „${find('flow', t.after)?.title || t.after}“${{ ok: ', bei Erfolg', error: ', bei Fehler', always: '' }[t.on]}`;
}


const slug = t => t.trim().replace(/[äöüß]/gi, c => ({ ä: 'ae', ö: 'oe', ü: 'ue', ß: 'ss' }[c.toLowerCase()])).replace(/\W+/g, '_').replace(/^_+|_+$/g, '');

/** Neuen Ablauf oder Mod anlegen; done(kind, name). */
function create(kind, done) {
  const title = h('input', { autocomplete: 'off', required: true }), file = h('small', {});
  title.addEventListener('input', () => { file.textContent = title.value && slug(title.value) !== title.value ? `Gespeichert als ${slug(title.value)}` : '' });
  const about = h('input', { autocomplete: 'off' });
  const how = kind === 'flow' ? select([['blocks', 'Blöcke'], ['code', 'Python-Code']], 'blocks')
    : select(S.templates.map(t => [t.name, `${t.name}: ${t.desc}`]), 'basic');
  dialog(kind === 'flow' ? 'Neuer Ablauf' : 'Neuer Mod', h('div', { className: 'fields' }, field('Name', title), file,
    field(kind === 'flow' ? 'Aus' : 'Vorlage', how), kind === 'mod' && field('Beschreibung', about)), 'Anlegen', async () => {
    const id = slug(title.value);
    if (kind === 'flow') await api('flow', { name: id, title: id === title.value ? '' : title.value.trim(), code: how.value === 'code' });
    else await api('mod', { name: id, template: how.value, description: about.value });
    await loadCatalog();
    if (kind === 'flow') await collect(find('flow', id));
    redraw();
    await done(kind, id);
  });
}

export function view() {
  const TABS = [['flow', 'Ablauf'], ['source', 'Quelltext'], ['runs', 'Verlauf'], ['triggers', 'Auslöser']];
  let tab = 'flow', item = null, ed = null, runBox = null;
  const f = { text: '', kind: '', source: '', mod: '', state: '' };
  const left = h('aside', { className: 'left' }), mid = h('section', { 'aria-label': 'Arbeitsfläche' }), right = h('aside', { className: 'right', 'aria-label': 'Einzelheiten' });
  const tabs = h('div', { className: 'tabs', role: 'tablist' }), pane = h('div', { className: 'pane', role: 'tabpanel' });
  mid.append(tabs, pane);
  $('flows').replaceChildren(left, mid, right);

  // ---- links: Katalog, Neu
  const catalog = h('div', { className: 'catalog' }), filters = h('div', { className: 'fields' }), problems = h('div');
  const opened = new Set(['Abläufe', 'Apps']);
  left.append(h('input', { type: 'search', 'aria-label': 'Katalog durchsuchen', placeholder: 'Suchen', autocomplete: 'off', oninput: e => { f.text = e.target.value; drawCatalog() } }),
    h('details', {}, h('summary', {}, 'Filter'), filters), catalog, problems,
    h('div', { className: 'row', style: 'margin-top:14px' }, button('Neuer Ablauf', () => create('flow', made)), button('Neuer Mod', () => create('mod', made))));
  const made = async (kind, id) => { const i = find(kind, id); await open(i, i.blocks ? 'flow' : 'source') };

  function drawFilters() {
    const set = k => v => { f[k] = v; drawCatalog() };
    const mods = [...new Set(S.items.map(i => i.mod).filter(Boolean))].sort((a, b) => a.localeCompare(b));
    filters.replaceChildren(
      field('Art', select([['', 'Alles'], ['function', 'Funktionen'], ['flow', 'Abläufe'], ['mod', 'Mods'], ['app', 'Apps']], f.kind, set('kind'))),
      field('Quelle', select([['', 'Alle'], ['home', 'Eigene'], ['package', 'Paket'], ['extern', 'Extern']], f.source, set('source'))),
      field('Mod', select([['', 'Alle'], ...mods.map(m => [m, m])], f.mod, set('mod'))),
      field('Zustand', select([['', 'Alle'], ['ok', 'Startbar'], ['request', 'Nur über Web-Anfrage'], ['terminal', 'Braucht ein Terminal'], ['broken', 'Lädt nicht']], f.state, set('state'))));
  }
  const status = i => i.callable ? 'ok' : i.terminal ? 'terminal' : i.kind === 'function' ? 'request' : 'broken';
  function row(i) {
    const el = h('button', { type: 'button', className: 'item', 'data-kind': i.kind, 'data-name': i.name, 'aria-current': String(item === i), onclick: guard(() => !ed?.dragged && open(i)) },
      h('span', {}, i.title), h('small', { className: status(i) === 'broken' ? 'bad' : '' }, { ok: i.kind === 'function' ? '' : i.kind === 'mod' ? 'Mod' : i.by_isaa ? 'Von isaa' : '', request: 'Web', terminal: 'Terminal', broken: 'Fehler' }[status(i)]));
    if (ed && tab === 'flow' && i.callable && ['function', 'flow'].includes(i.kind) && i.name !== ed.name) ed.dragFrom(el, i);
    return el;
  }
  function partRow(p) {
    const el = h('button', { type: 'button', className: 'item', title: p.desc, onclick: () => ed.dragged || ed.insert(p) }, h('span', {}, p.title));
    ed.dragFrom(el, p);
    return el;
  }
  function drawCatalog() {
    const active = f.kind || f.source || f.mod || f.state, items = S.items.filter(i => (!f.kind || i.kind === f.kind) && (!f.source || i.source === f.source)
      && (!f.mod || i.mod === f.mod) && (!f.state || status(i) === f.state));
    if (f.text.trim()) {
      const hits = search(f.text, items);
      const parts = ed && tab === 'flow' && !active ? PARTS.filter(p => `${p.title} ${p.desc}`.toLowerCase().includes(f.text.trim().toLowerCase())) : [];
      return catalog.replaceChildren(h('h3', {}, `${hits.length} Treffer`), ...parts.map(partRow), ...hits.slice(0, 100).map(row), hits.length > 100 ? h('small', {}, 'Tippe genauer, um mehr zu sehen.') : '');
    }
    const groups = new Map([['Abläufe', []], ['Apps', []]]);
    for (const i of items) {
      const g = i.kind === 'flow' ? 'Abläufe' : i.kind === 'app' ? 'Apps' : i.mod;
      groups.get(g)?.push(i) ?? groups.set(g, [i]);
    }
    const order = (a, b) => (b.source === 'home') - (a.source === 'home') || (a.kind === 'mod' ? -1 : b.kind === 'mod' ? 1 : 0) || a.title.localeCompare(b.title);
    const names = [...groups.keys()], own = g => groups.get(g).some(i => i.source === 'home');
    const sorted = [...names.slice(0, 2), ...names.slice(2).sort((a, b) => own(b) - own(a) || a.localeCompare(b))].filter(g => groups.get(g).length);
    catalog.replaceChildren(...[
      ed && tab === 'flow' && !active && h('details', { open: true }, h('summary', {}, 'Bausteine'), PARTS.map(partRow)),
      ...sorted.map(g => {
        const d = h('details', { ontoggle: () => { opened[d.open ? 'add' : 'delete'](g); if (d.open && d.children.length === 1) d.append(...groups.get(g).sort(order).map(row)) } }, h('summary', {}, g, h('small', {}, ` ${groups.get(g).length}`)));
        if (opened.has(g)) { d.append(...groups.get(g).sort(order).map(row)); d.open = true }
        return d;
      })].filter(Boolean));
    if (!sorted.length) catalog.append(h('p', { className: 'soft' }, 'Nichts mit diesem Filter.'));
  }
  function drawProblems() {
    problems.replaceChildren(S.errors.length ? h('details', {}, h('summary', {}, `Nicht geladen (${S.errors.length})`),
      S.errors.map(e => h('p', { style: 'margin:8px 0' }, h('small', { className: 'mono' }, e.path), h('br'), e.message))) : '');
  }

  // ---- Auswahl
  async function open(i, to) {
    if (!i) return;
    if (ed?.dirty && item !== i && i.blocks && !confirm('Änderungen am offenen Ablauf verwerfen?')) return;
    if (i.blocks) {
      if (ed?.name !== i.name || !ed.dirty) await load(i);
      to ??= 'flow';
    }
    item = i;
    runBox = null;
    ed?.select(null);
    tab = to || (i.blocks || tab !== 'flow' || ed ? tab : 'source');
    if (tab === 'flow' && !ed) tab = 'source';
    if (tab === 'source' && !i.path) tab = 'runs';
    draw();
  }
  async function load(i) {
    ed = editor(await api('flow?name=' + encodeURIComponent(i.name)), { onselect: b => drawRight(b), onchange: () => { const s = pane.querySelector('[data-save]'); if (s) s.disabled = !ed.dirty } });
  }
  const guardUnload = e => { if (ed?.dirty) e.preventDefault() };
  addEventListener('beforeunload', guardUnload);

  function drawTabs() {
    tabs.replaceChildren(...TABS.map(([id, text]) => h('button', { type: 'button', role: 'tab', 'aria-selected': String(tab === id), onclick: () => { tab = id; draw() } }, text)));
  }
  const saveFlow = async () => { await ed.save(); await loadCatalog(); item = find('flow', ed.name); drawCatalog() };
  const run = guard(async () => {
    if (ed.dirty) await saveFlow();
    item = find('flow', ed.name);
    ed.select(null);
    runBox = detailRunner(item);
    drawRight();
    if (runBox.needs) runBox.first().focus(); else runBox.start();
    right.scrollIntoView({ block: 'nearest' });
  });

  async function drawPane() {
    const now = tab;
    pane.className = `pane${tab === 'flow' && ed ? ' dots' : ''}`;
    if (tab === 'flow') {
      if (!ed) return pane.replaceChildren(h('p', { className: 'empty' }, 'Wähle im Katalog einen Ablauf oder lege einen neuen an. Funktionen aus dem Katalog lassen sich auch einzeln starten.'));
      return pane.replaceChildren(h('div', { className: 'toolbar' }, h('h2', {}, ed.title || ed.name),
        button('Rückgängig', guard(async () => { await api('flow/undo', { name: ed.name }); await load(find('flow', ed.name)); await loadCatalog(); draw(); notice('Vorige Fassung geladen.') }), 'quiet'),
        button('Speichern', guard(async () => { await saveFlow(); notice('Gespeichert.') }), '', { 'data-save': '', disabled: !ed.dirty }), button('Ausführen', run, 'main')), ed.el);
    }
    if (tab === 'source') {
      if (!item?.path) return pane.replaceChildren(h('p', { className: 'empty' }, 'Wähle im Katalog etwas aus, dann steht hier der Quelltext.'));
      const kind = item.kind, id = item.name, src = await api(`source?kind=${kind}&name=${encodeURIComponent(id)}`);
      if (tab !== now || item?.name !== id) return;
      const area = h('textarea', { className: 'code', value: src.text, readOnly: !src.editable, spellcheck: false, 'aria-label': 'Quelltext', wrap: 'off' });
      return pane.replaceChildren(h('div', { className: 'toolbar' }, h('small', { className: 'mono grow' }, src.path),
        src.editable ? button('Quelltext sichern', guard(async () => {
          await api('source', { kind, name: id, text: area.value });
          await loadCatalog();
          item = find(kind, id) || null;
          if (ed?.name === id && item?.blocks) await load(item); else if (ed?.name === id) ed = null;
          drawCatalog();
          drawRight();
          notice('Gespeichert.');
        }), 'main') : h('small', {}, 'Gehört zum Paket, nur lesbar')), area);
    }
    await loadRuns();
    if (tab !== now) return;
    if (tab === 'runs') {
      const rows = S.recent.filter(r => !item || r.kind === item.kind && r.name === item.name);
      return pane.replaceChildren(h('div', { className: 'toolbar' }, h('h2', {}, item ? `Verlauf: ${item.title}` : 'Verlauf'), item && button('Alle zeigen', () => { item = null; runBox = null; draw() })),
        rows.length ? h('div', { className: 'wide' }, h('table', {}, h('thead', {}, h('tr', {}, ['Wann', 'Was', 'Durch', 'Zustand', 'Dauer', ''].map(t => h('th', {}, t)))),
          h('tbody', {}, rows.map(r => h('tr', {}, h('td', {}, when(r.started)), h('td', {}, r.kind === 'ask' ? 'Frage' : find(r.kind, r.name)?.title || r.name),
            h('td', {}, { button: 'Knopf', schedule: 'Zeitplan', after: 'Ablauf', ask: 'Frage' }[r.trigger]), h('td', { className: r.status === 'error' ? 'bad' : '' }, STATUS[r.status]),
            h('td', {}, r.status === 'running' ? '' : `${r.seconds.toLocaleString('de')} s`), h('td', {}, button('Ansehen', () => showRun(r)))))))) : h('p', { className: 'empty' }, 'Noch nichts gelaufen.'));
    }
    drawTriggers();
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
    if (r.block && ed?.name === r.name) ed.mark(r.block, r.error);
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

  // ---- rechts: Block oder Eintrag
  const detailRunner = i => runner(i, { all: true, timeout: i.kind === 'flow', before: async () => { if (ed?.dirty && ed.name === i.name) await saveFlow() } });
  function drawRight(block = null) {
    if (block && tab === 'flow') return right.replaceChildren(ed.fields(block));
    const i = item || !runBox && tab === 'flow' && ed && find('flow', ed.name);
    if (!i) return right.replaceChildren(runBox || h('p', { className: 'empty' }, 'Hier stehen Einzelheiten zu dem, was du auswählst.'));
    if (i.callable && ['function', 'flow'].includes(i.kind)) runBox ??= detailRunner(i);
    const mine = S.triggers.filter(t => t.flow === i.name && i.kind === 'flow');
    right.replaceChildren(...[h('h2', { className: 'mono' }, i.name), i.title !== i.name && !i.name.endsWith(`.${i.title}`) && h('p', {}, i.title), i.desc && h('p', { className: 'soft' }, i.desc),
      h('small', {}, [KIND[i.kind], { home: 'eigen', package: 'Paket', extern: 'extern' }[i.source], i.by_isaa && 'Von isaa'].filter(Boolean).join(' · ')),
      i.reason && h('p', { className: status(i) === 'broken' ? 'bad' : 'soft' }, i.reason),
      h('div', { className: 'row', style: 'margin-top:12px' }, button(collected(i) ? 'Aus Sammlung nehmen' : 'Sammeln', guard(async () => { await collect(i); redraw() })),
        i.kind === 'app' && button('Öffnen', () => openApp(i.name), 'main'),
        i.terminal && button('Befehl kopieren', () => copy(i.command)),
        ed && ed.name !== i.name && i.callable && ['function', 'flow'].includes(i.kind) && button('Einfügen', () => { tab = 'flow'; draw(); ed.insert(i) }),
        i.blocks && i.editable && button('Löschen', guard(async () => {
          if (!confirm(`„${i.title}“ mit allen Fassungen und Auslösern löschen?`)) return;
          await api('flow/delete', { name: i.name });
          if (ed?.name === i.name) ed = null;
          item = runBox = null;
          await refresh();
          draw();
        }))),
      i.command && h('p', { style: 'margin-top:12px' }, h('code', {}, i.command)),
      i.kind === 'mod' && h('div', { style: 'margin-top:14px' }, S.items.filter(x => x.kind === 'function' && x.mod === i.name).map(row)),
      runBox, i.kind === 'flow' && mine.length > 0 && h('div', {}, h('h3', {}, 'Auslöser'), mine.map(t => h('p', { className: 'soft' }, `${rhythm(t)}${t.paused ? ', pausiert' : ''}`)))].filter(Boolean));
  }

  function draw() { drawTabs(); drawCatalog(); guard(drawPane)(); drawRight() }
  /** Nach neuen Daten: offene Felder und Ergebnisse bleiben stehen. */
  function update() {
    if (item && !(item = find(item.kind, item.name) || null)) ed = null;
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
