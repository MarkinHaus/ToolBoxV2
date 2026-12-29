// Übersicht: ein Impuls, ein Fokus, die Apps. Mehr erst, wenn die Profi-Werkzeuge an sind.
import { S, api, button, collect, dialog, fill, find, guard, h, loadCatalog, notice, openApp, redraw, runner } from './core.js';
import { T } from './text.js';

const MODES = [['star', 'North Star (P1)'], ['quick', T`10-Min-Win`], ['system', T`Blocker / System`]];

export function view({ go }) {
  const page = document.getElementById('home');
  const impulse = h('section', { className: 'panel impulse', 'aria-label': T`Impuls` }), compass = h('section', { className: 'panel compass', 'aria-label': T`Fokus` });
  const apps = h('section', { 'aria-label': 'Apps' }), mine = h('section', { 'aria-label': T`Gesammelt` }), parts = h('section', { 'aria-label': T`Komponenten` });
  page.replaceChildren(impulse, compass, apps, mine, parts);

  // ---- Impuls
  const text = h('input', { 'aria-label': T`Impuls`, autocomplete: 'off', placeholder: T`Was geht dir durch den Kopf? (Alt+N)` });
  const place = h('select', { 'aria-label': T`Ziel im Vault` }), done = h('div', { role: 'status' });
  const form = h('form', { className: 'row', onsubmit: guard(async e => {
    e.preventDefault();
    const said = text.value.trim();
    if (!said) return text.focus();
    const { note } = await api('dump', { text: said, place: place.value });
    text.value = '';
    done.replaceChildren(h('div', { className: 'row' }, h('span', { className: 'grow' }, T`Abgelegt in `, h('code', {}, note)),
      S.items.some(i => i.kind === 'app' && i.name === 'isaa') && button(T`An ISAA übergeben ↗`, () => handOver(said))));
    text.focus();
  }) }, h('div', { className: 'grow' }, text), place, h('button', { type: 'submit', className: 'main' }, T`Ablegen`));
  const noVault = h('div', { className: 'row' }, h('span', { className: 'grow' }, T`Wähle deinen Vault-Ordner, dann landen Gedanken hier mit einer Zeile in deinen Notizen.`),
    button(T`Ordner wählen`, guard(() => go('settings')), 'main'));
  /** Der Text steht hinter dem #, er verlässt den Browser also nicht. */
  const handOver = said => openApp('isaa', '#draft=' + encodeURIComponent(said));
  function drawImpulse() {
    const s = S.settings;
    if (!s.vault) return impulse.replaceChildren(noVault);
    const keep = place.value;
    place.replaceChildren(...s.places.map(p => h('option', { value: p.path }, p.path + (p.exists ? '' : T` (neu)`))));
    if (keep) place.value = keep;
    if (!impulse.contains(form)) impulse.replaceChildren(form, done);
  }

  // ---- Kompass: genau eine Karte
  let mode = localStorage.getItem('localui_mode') || 'star', skip = [];
  const openChooser = async () => {
    const { name } = await api('compass/flow', {});
    await loadCatalog();
    await (await go('flows')).open(find('flow', name));
  };
  const loadCard = fill(compass, async () => {
    const r = await api(`compass?mode=${mode}&skip=${skip.join(',')}`);
    if (r.round_over) skip = [];
    const chooser = r.chooser ?? {}, c = r.card, act = (action, after) => guard(async () => { const a = await api('compass/do', { action, id: c.id }); await after?.(a); await loadCard() });
    compass.replaceChildren(...[h('div', { className: 'row' }, h('h2', { className: 'grow' }, T`Jetzt dran`),
      h('div', { className: 'switch', role: 'group', 'aria-label': T`Auswahl` }, MODES.map(([id, t]) => h('button', { type: 'button', 'data-mode': id, 'aria-pressed': String(id === mode), onclick: () => {
        mode = id; skip = []; localStorage.setItem('localui_mode', id); loadCard() } }, t)))),
      c ? h('div', { 'data-card': c.id }, h('p', { className: 'focus' }, c.text), h('small', {}, c.source, c.line && T`, Zeile ${c.line}`, c.started && T` · angefangen`),
        h('div', { className: 'row', style: 'margin-top:14px' },
          c.command && S.settings.advanced ? button(T`Starten`, act('start', async () => (await go('cli')).pick(c.command.id, c.command.values)), 'main') : !c.started && button(T`Starten`, act('start'), 'main'),
          button(T`Erledigt`, act('done', a => notice(T`Notiert in ${a.note}${a.ticked ? T` und abgehakt` : ''}.`)), c.started ? 'main' : ''),
          r.total > 1 && button(T`Anderer Vorschlag`, () => { skip = [...skip, c.id]; loadCard() }),
          c.started && S.items.some(i => i.kind === 'app' && i.name === 'isaa') && button(T`An ISAA übergeben ↗`, () => handOver(c.text)),
          button(T`Verwerfen`, act('drop'), 'quiet')))
        : h('p', { className: 'soft' }, !r.vault && mode !== 'system' ? T`Wähle zuerst deinen Vault-Ordner. Offene Aufgaben („- [ ] …“) aus deinen Notizen erscheinen dann hier.`
          : { star: T`Keine offene Aufgabe in Roadmap oder North Star und nichts mit „P1“.`, quick: T`Keine kleine offene Aufgabe gefunden. „#quick“ hinter einer Aufgabe macht sie zum 10-Min-Win.`, system: T`Kein Blocker, keine Störung.` }[mode]),
      chooser.error && h('p', { className: 'bad' }, T`Deine Auswahl geht gerade nicht, die mitgelieferte springt ein: ${chooser.error}`),
      S.settings.advanced && h('div', { className: 'row' }, h('small', { className: 'grow' }, chooser.own ? T`Gewählt von deinem Ablauf „Aufgabe des Tages“.` : T`Gewählt von der mitgelieferten Auswahl.`), button(T`Auswahl als Ablauf öffnen`, guard(openChooser), 'quiet'))].filter(Boolean));
  });

  // ---- Apps, Dienste, Mods
  const lamp = (on, yes = T`läuft`, no = T`aus`) => h('span', { className: `pill ${on ? 'good' : ''}` }, on ? yes : no);
  const yaml = guard(async name => { const f = await api('feature?name=' + encodeURIComponent(name)); dialog('feature.yaml', h('div', {}, h('small', { className: 'mono' }, f.path), h('pre', { className: 'yaml' }, f.text))) });
  const command = (id, values) => guard(async () => (await go('cli')).pick(id, values));
  const drawHub = fill(apps, async () => {
    const hub = await api('hub'), pro = S.settings.advanced;
    apps.replaceChildren(h('h2', {}, 'Apps'), h('div', { className: 'cards' }, hub.apps.filter(a => pro || a.installed).map(a =>
      h('div', { className: 'card', 'data-app': a.name }, h('div', { className: 'row' }, h('h2', { className: 'grow' }, a.title), a.installed ? lamp(a.running, T`läuft`, T`startet beim Öffnen`) : lamp(false, '', T`nicht installiert`)),
        a.desc && h('p', {}, a.desc), pro && h('small', { className: 'mono' }, a.path),
        h('div', { className: 'foot' }, h('div', { className: 'row' },
          pro && a.yaml && button('feature.yaml', () => yaml(a.yaml), 'quiet'),
          pro && a.running && button(T`Aushängen`, guard(async () => { await api('unmount', { source: a.source }); drawHub() }), 'quiet'),
          a.installed ? button(T`Öffnen`, async () => { if (a.can_mount) await openApp(a.name); else window.open(a.path); drawHub() }, 'main') : button(T`Feature aktivieren`, command('manifest enable', { '1.feature': a.feature }))))))));
    parts.replaceChildren(...(pro ? [h('details', { open: parts.querySelector('details')?.open ?? false }, h('summary', {}, T`Dienste und Worker (${hub.services.filter(s => s.running).length} von ${hub.services.length} laufen)`),
      h('div', { className: 'wide' }, h('table', {}, h('tbody', {}, hub.services.map(s => h('tr', { 'data-service': s.name }, h('td', { className: 'mono' }, s.name), h('td', {}, lamp(s.running, s.pid ? `PID ${s.pid}` : T`läuft`)), h('td', {}, s.description, s.auto_start && h('small', {}, T` · startet mit`)),
        h('td', {}, h('div', { className: 'row' }, s.running ? [button(T`Neu starten`, command('services restart', { '1.name': s.name })), button(T`Stoppen`, command('services stop', { '1.name': s.name }))]
          : button(T`Starten`, command('services start', { '1.name': s.name }))))))))))
      , h('details', {}, h('summary', {}, `Mods (${hub.mods.length})`), h('div', { className: 'wide' }, h('table', {}, h('tbody', {}, hub.mods.map(m => h('tr', { 'data-mod': m.name }, h('td', { className: 'mono' }, m.name), h('td', {}, m.desc),
        h('td', {}, button(T`Quelltext`, guard(async () => (await go('flows')).open(find('mod', m.name), 'source')))))))))) ] : [h('p', { className: 'soft' }, T`Dienste, Befehle und Werkstatt sind ausgeblendet. `,
      button(T`Profi-Werkzeuge einschalten`, guard(() => go('settings')), 'quiet'))]));
  });

  // ---- Gesammelt: eigene Funktionen und Abläufe mit einem Klick
  const open = new Map();
  let shown = '';
  function drawMine() {
    const items = S.state.collection.map(c => find(c.kind, c.name)).filter(i => i && ['function', 'flow'].includes(i.kind) && i.callable);
    const now = JSON.stringify([items, [...open.keys()]]);
    if (now === shown) return;
    shown = now;
    mine.replaceChildren(...(items.length ? [h('h2', {}, T`Gesammelt`), h('div', { className: 'cards' }, items.map(i => {
      const key = `${i.kind}/${i.name}`, form = open.get(key);
      return h('div', { className: `card${form ? ' open' : ''}`, 'data-kind': i.kind, 'data-name': i.name }, h('h2', {}, i.title), i.desc && h('p', {}, i.desc), form,
        h('div', { className: 'foot' }, h('div', { className: 'row' }, button(T`Entfernen`, guard(async () => { await collect(i); redraw() }), 'quiet', { title: T`Aus der Sammlung nehmen` }),
          form ? button(T`Schließen`, () => { open.delete(key); drawMine() }) : button(T`Starten`, () => { const r = runner(i); open.set(key, r); drawMine(); if (r.needs) r.first().focus(); else r.start() }, 'main'))));
    }))] : []));
  }
  function update() { drawImpulse(); drawMine(); drawHub(); if (!compass.contains(document.activeElement)) loadCard() }
  update();
  return { update, focus: () => (S.settings.vault ? text : noVault.querySelector('button')).focus() };
}
