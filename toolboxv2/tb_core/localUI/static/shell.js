// Hülle: Reiter, Konto, Strg+K, Herzschlag. Was ein Bereich zeigt, steht in seiner eigenen Datei.
import { S, api, button, connect, dialog, find, guard, h, loadCatalog, loadRuns, notice, onRunEnd, openApp, redraw, refresh } from './core.js';
import { T } from './text.js';

const $ = id => document.getElementById(id);
const TABS = [['home', T`Übersicht`, './overview.js', true], ['cli', T`CLI-Studio`, './studio.js', false],
  ['flows', T`Werkstatt`, './workshop.js', false], ['settings', T`Einstellungen`, './settings.js', true]];
const LEVEL = { '-1': 'Admin', 0: T`Gast`, 1: T`Angemeldet`, 2: T`Vertraut` };
let current = '';

// ------------------------------------------------------------ Reiter

const visible = () => TABS.filter(([, , , always]) => always || S.settings.advanced);
function drawTabs() {
  $('tabs').replaceChildren(...visible().map(([id, text]) => h('button', { type: 'button', role: 'tab', 'data-tab': id, 'aria-controls': id,
    'aria-selected': String(id === current), onclick: () => go(id) }, text)));
  $('find').hidden = false;
}
/** Bereich zeigen; sein Code lädt beim ersten Mal. Gibt die Ansicht zurück. */
export async function go(id) {
  if (!visible().some(([t]) => t === id)) id = 'home';
  current = document.documentElement.dataset.view = id;
  if (location.hash.slice(1) !== id) history.replaceState(null, '', id === 'home' ? location.pathname : '#' + id);
  for (const [t] of TABS) $(t).hidden = t !== id;
  drawTabs();
  if (!S.views[id]) {
    const module = await import(TABS.find(([t]) => t === id)[2]);
    S.views[id] = module.view({ go, reload });
  } else S.views[id].update?.();
  return S.views[id];
}
/** Nach geänderten Einstellungen: alles, was davon abhängt, neu zeichnen. */
export async function reload() {
  S.settings = await api('settings');
  const look = document.documentElement.dataset, p = S.settings.prefs;
  localStorage.setItem('tbjs_style_preference', p.style);
  localStorage.setItem('tbjs_theme_preference', p.theme);
  look.style = p.style;
  look.theme = p.theme !== 'system' ? p.theme : matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  drawWho();
  if (current && !visible().some(([t]) => t === current)) await go('home');
  drawTabs();
  await refresh();
  beat();
}

// ------------------------------------------------------------ Konto

/** Passkeys gelten nur für einen Namen, nie für eine IP: deshalb immer localhost. */
const named = !['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);   // F7: a device behind a tunnel
const onLocalhost = path => `${location.protocol}//localhost${location.port ? ':' + location.port : ''}${path}`;
function drawWho() {
  const p = S.settings.person;
  $('who').textContent = p.signed_in ? `${p.name} · ${LEVEL[p.level] ?? 'Level ' + p.level}` : T`Anmelden`;
  $('who').onclick = account;
}
export function account() {
  const p = S.settings.person, a = p.account;
  const rows = [[T`Sitzung`, p.signed_in ? `${p.name} (${LEVEL[p.level] ?? 'Level ' + p.level})` : T`nicht angemeldet`],
    [T`Dieses Gerät`, a.linked ? T`verknüpft mit ${a.username}` : T`nicht verknüpft`]];
  const d = dialog(T`Konto`, h('div', {},
    h('dl', { className: 'pairs' }, rows.map(([k, v]) => [h('dt', {}, k), h('dd', {}, v)])),
    h('p', { className: 'soft' }, T`Die ToolBox läuft auch ohne Konto. Admin-Rechte brauchst du nur für Benutzerverwaltung und Löschbefehle.`),
    h('div', { className: 'row', style: 'margin-top:14px' },
      !named && !p.signed_in && S.state.login && h('a', { className: 'button main', href: onLocalhost('/web/assets/login.html?next=/') }, T`Anmelden oder Passkey anlegen`),
      !named && p.signed_in && !a.linked && S.state.login && h('a', { className: 'button', href: onLocalhost('/web/mainContent.html') }, T`Konto verwalten`),
      !a.linked && h('a', { className: 'button', href: '/account' }, T`Gerät verknüpfen`),
      p.signed_in && !a.linked && button(T`Abmelden`, guard(async () => { await signOut(); d.close(); await reload(); notice(T`Abgemeldet.`) }))),
    named && !p.signed_in && h('p', { className: 'soft' }, T`Anmelden: auf diesem Gerät im Terminal mit tb login. Danach gilt es auch hier.`),
    !named && !p.signed_in && !S.state.login && h('p', { className: 'bad' }, T`Die Anmeldeseite fehlt, weil die Web-Oberfläche nicht gebaut ist. „Gerät verknüpfen“ geht trotzdem.`)));
}
async function signOut() {
  const r = await fetch('/web/logoutS', { method: 'POST', redirect: 'manual' });
  if (!r.ok && r.type !== 'opaqueredirect') throw new Error(T`Abmelden ging nicht (Fehler ${r.status})`);
  for (const k of Object.keys(localStorage)) if (/^tbjs_.*(user|session|token)/i.test(k)) localStorage.removeItem(k);
}

// ------------------------------------------------------------ Strg+K

let commands = null;
export const loadCommands = async () => commands ??= await api('cli');
export const forgetCommands = () => { commands = null };
async function palette() {
  if (document.querySelector('dialog')) return;
  const [cli, hub] = S.settings.advanced ? await Promise.all([loadCommands(), api('hub')]) : [{ entries: [] }, await api('hub')];
  const all = [...visible().map(([id, text]) => ({ kind: T`Bereich`, text, run: () => go(id) })),
    ...hub.apps.filter(a => a.installed).map(a => ({ kind: 'App', text: `${a.title} ${a.path}`, desc: a.desc, run: () => a.running && !a.can_mount ? open(a.path) : openApp(a.name) })),
    ...cli.entries.map(e => ({ kind: T`Befehl`, text: 'tb ' + (e.id === 'tb' ? '' : e.id), desc: e.help, run: async () => (await go('cli')).pick(e.id) })),
    ...(S.settings.advanced ? S.items.filter(i => i.kind === 'function' && i.callable).map(i => ({ kind: T`Funktion`, text: i.name, desc: i.desc, run: async () => (await go('cli')).pickFunction(i.name) })) : [])];
  const list = h('div', { className: 'options', role: 'listbox', id: 'hits' });
  let hits = [], at = 0;
  const box = h('input', { type: 'search', role: 'combobox', 'aria-label': T`Überall suchen`, 'aria-controls': 'hits', 'aria-expanded': 'true', autocomplete: 'off', oninput: () => { at = 0; draw() }, onkeydown: e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); at = (at + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % (hits.length || 1); draw() }
    if (e.key === 'Enter') { e.preventDefault(); choose(hits[at]) }
  } });
  const choose = x => { if (x) { d.close(); guard(x.run)() } };
  function draw() {
    const words = box.value.toLowerCase().split(/\s+/).filter(Boolean);
    hits = all.filter(x => words.every(w => `${x.text} ${x.desc || ''}`.toLowerCase().includes(w)))
      .map((x, n) => [words.every(w => x.text.toLowerCase().includes(w)) ? 0 : 1, words.length ? x.text.length : n, x]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, 40).map(x => x[2]);
    list.replaceChildren(...hits.map((x, n) => h('button', { type: 'button', role: 'option', className: 'item', 'aria-selected': String(n === at), tabIndex: -1, onclick: () => choose(x) },
      h('span', {}, x.text), h('small', {}, x.kind))));
    list.children[at]?.scrollIntoView({ block: 'nearest' });
    if (!hits.length) list.append(h('p', { className: 'empty' }, T`Nichts gefunden.`));
  }
  const d = dialog(T`Suchen`, h('div', {}, box, list));
  draw();
  box.focus();
}

// ------------------------------------------------------------ Herzschlag

async function beat() {
  if (document.hidden) return;
  let b;
  try { b = await api('heartbeat') } catch (e) {
    return $('beat').replaceChildren(h('span', { className: 'pill bad' }, T`Keine Verbindung`), h('span', { className: 'soft' }, e.message));
  }
  $('outdated').hidden = b.outdated === false;  // an older server does not know the field
  const n = b.services.running.length, sync = b.livesync;
  $('beat').replaceChildren(
    h('span', { className: 'pill good' }, `FastTB :${b.port ?? location.port}`),
    h('span', { className: `pill ${n ? 'good' : ''}`, title: b.services.running.join(', ') }, T`Dienste ${n}/${b.services.total}`),
    h('span', { className: `pill ${b.scheduler.on ? 'good' : ''}` }, b.scheduler.on ? T`Zeitpläne ${b.scheduler.triggers}` : T`Zeitpläne laufen in anderem Fenster`),
    h('span', { className: `pill ${sync.running ? 'good' : ''}` }, sync.running ? T`LiveSync an, ${sync.shares} Freigaben` : T`LiveSync aus`),
    h('span', { className: 'pill' }, T`Profil ${b.profile ?? '–'}`), h('span', { className: 'grow' }),
    button(b.incidents ? b.incidents > 1 ? T`${b.incidents} Störungen` : T`${b.incidents} Störung` : T`Keine Störungen`, guard(incidents), `pill ${b.incidents ? 'bad' : 'good'}`, { id: 'incidents' }));
}
async function incidents() {
  const rows = (await api('incidents')).incidents;
  const d = dialog(T`Störungen`, h('div', { className: 'stackless' }, rows.length ? rows.map(i => h('details', { className: 'incident' },
    h('summary', {}, i.text, i.count > 1 && h('small', {}, ` ${i.count}×`)), h('small', {}, [i.source, i.ts].filter(Boolean).join(' · ')), i.detail && h('pre', {}, i.detail),
    i.command && S.settings.advanced && button(T`Diagnose öffnen`, guard(async () => { d.close(); (await go('cli')).pick(i.command.id, i.command.values) }))))
    : h('p', { className: 'soft' }, T`In den letzten 24 Stunden wurde kein Fehler gemeldet.`)));
  d.classList.add('drawer');
}

// ------------------------------------------------------------ Start

async function boot() {
  try {
    [S.state, S.settings] = await Promise.all([api('state'), api('settings'), loadCatalog()]);
  } catch (e) {
    return $('home').replaceChildren(h('h1', {}, T`ToolBox lädt nicht`), h('p', { className: 'bad' }, e.message), button(T`Nochmal versuchen`, () => location.reload()));
  }
  const p = S.settings.prefs;  // hier gespeicherte Wahl gilt, auch wenn dieser Browser neu ist
  if (localStorage.getItem('tbjs_style_preference') !== p.style || localStorage.getItem('tbjs_theme_preference') !== p.theme) {
    localStorage.setItem('tbjs_style_preference', p.style);
    localStorage.setItem('tbjs_theme_preference', p.theme);
    light.onchange();
  }
  drawWho();
  connect();
  await go(location.hash.slice(1) || 'home');
  let again;
  onRunEnd(() => { clearTimeout(again); again = setTimeout(guard(async () => { await loadRuns(); redraw(); beat() }), 300) });
  guard(async () => { await loadRuns(); redraw() })();
  beat();
  setInterval(beat, 15000);
  let seen = Date.now();
  addEventListener('focus', () => { if (Date.now() - seen > 3000) { seen = Date.now(); guard(refresh)(); beat() } });
  addEventListener('hashchange', () => { if (location.hash.slice(1) !== current) guard(go)(location.hash.slice(1)) });
  $('find').onclick = guard(palette);
  addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); guard(palette)() }
    if (e.altKey && e.code === 'KeyN') { e.preventDefault(); guard(async () => (await go('home')).focus())() }
  });
}
guard(boot)();
