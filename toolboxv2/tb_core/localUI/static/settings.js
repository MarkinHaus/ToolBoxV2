// Einstellungen: nur, was lokal gilt. Servereinstellungen stehen im CloudM-Admin.
import { S, api, button, dialog, guard, h, notice } from './core.js';
import { account, forgetCommands } from './shell.js';
import { T } from './text.js';

export function view({ go, reload }) {
  const page = document.getElementById('settings');
  const save = change => guard(async () => { await api('state', { settings: change }); await reload() });
  const pick = (name, options, value, onpick) => h('div', { className: 'choices', role: 'radiogroup', 'aria-label': name }, options.map(([id, title, desc]) =>
    h('button', { type: 'button', role: 'radio', 'aria-checked': String(id === value), 'data-pick': id, onclick: () => onpick(id) }, h('b', {}, title), desc && h('small', {}, desc))));
  const part = (title, ...body) => h('section', { className: 'panel' }, h('h2', {}, title), ...body);

  const check = (id, title, on, change) => h('label', { className: 'check' }, h('input', { type: 'checkbox', id, checked: on,
    onchange: guard(async e => { try { await api('tray', change(e.target.checked)) } finally { await reload() } }) }), title);

  function chooseFolder() {
    const where = h('input', { 'aria-label': T`Pfad`, autocomplete: 'off', spellcheck: false, onchange: () => open(where.value) }), list = h('div', { className: 'options' }), hint = h('small', {});
    let turn = 0;
    const open = guard(async path => {
      const mine = ++turn, typed = where.value;
      const f = await api('folders' + (path ? '?path=' + encodeURIComponent(path) : ''));
      if (mine !== turn || where.value !== typed) return;   // a late answer must not replace what was typed meanwhile
      where.value = f.path;
      const sep = f.path.includes('\\') ? '\\' : '/';
      hint.textContent = f.notes ? T`Hier liegen Notizen.` : T`Hier liegen keine Markdown-Notizen.`;
      list.replaceChildren(...[f.parent && h('button', { type: 'button', className: 'item', onclick: () => open(f.parent) }, h('span', {}, T`↑ Übergeordneter Ordner`)),
        ...f.folders.map(n => h('button', { type: 'button', className: 'item', onclick: () => open(f.path.replace(/[\\/]$/, '') + sep + n) }, h('span', {}, n)))].filter(Boolean));
    });
    dialog(T`Vault-Ordner wählen`, h('div', {}, where, hint, list), T`Diesen Ordner nehmen`, async () => { await api('vault', { folder: where.value }); await reload(); notice(T`Ordner gespeichert.`) });
    open(S.settings.vault);
  }

  function draw() {
    const s = S.settings, p = s.prefs, pro = s.advanced;
    page.replaceChildren(h('h1', {}, T`Einstellungen`),
      part(T`Vault-Ordner`, h('p', { className: 'soft' }, T`Deine Notizen. Impulse landen hier, der Kompass liest hier offene Aufgaben`, p.isaa && T`, und isaa sieht denselben Ordner unter /vault`, '.'),
        h('div', { className: 'row' }, h('code', { className: 'grow', id: 'vault' }, s.vault || T`noch keiner gewählt`), s.vault && button(T`Entfernen`, guard(async () => { await api('vault', { folder: '' }); await reload() }), 'quiet'), button(T`Ordner wählen`, chooseFolder, 'main'))),
      part(T`Profil`, h('p', { className: 'soft' }, T`Bestimmt, womit die ToolBox startet und was sie zeigt.`),
        pick(T`Profil`, s.profiles.map(x => [x.id, x.title, x.desc]), s.profile, guard(async id => { await api('profile', { profile: id }); await reload(); await go('home'); notice(T`Profil gewechselt.`) })),
        h('label', { className: 'check' }, h('input', { type: 'checkbox', id: 'advanced', checked: pro, onchange: e => save({ advanced: e.target.checked ? 'on' : 'off' })() }), T`Profi-Werkzeuge zeigen: CLI-Studio, Werkstatt, Dienste und Features`)),
      part(T`Aussehen`, pick(T`Stil`, [['glass', 'Glass'], ['paper', 'Paper'], ['terminal', 'Terminal']], p.style, v => save({ style: v })()),
        pick(T`Helligkeit`, [['system', T`Wie das System`], ['dark', T`Dunkel`], ['light', T`Hell`]], p.theme, v => save({ theme: v })())),
      part(T`Sprache`, h('p', { className: 'soft' }, T`Gilt für diese Oberfläche und für die Befehle im Terminal.`),
        pick(T`Sprache`, s.languages, s.language, guard(async language => { await api('language', { language }); location.reload() }))),
      part(T`Icon in der Leiste`, h('p', { className: 'soft' }, T`Zeigt, was läuft, und beendet alles auf einmal.`),
        check('tray-enabled', T`Icon zeigen`, s.tray.enabled, enabled => ({ enabled })),
        check('tray-autostart', T`Nach der Anmeldung am Rechner starten`, s.tray.autostart, autostart => ({ autostart })),
        check('tray-notifications', T`Meldungen zeigen`, s.tray.notifications, notifications => ({ notifications })),
        s.tray.enabled && s.tray.reason && h('p', { className: 'soft' }, s.tray.reason)),
      part(T`Konto und Passkeys`, h('div', { className: 'row' }, h('span', { className: 'grow' }, s.person.signed_in ? T`Angemeldet als ${s.person.name}` : T`Nicht angemeldet`, s.person.account.linked && T`, Gerät verknüpft mit ${s.person.account.username}`), button(T`Konto öffnen`, account)),
        s.person.admin && h('p', {}, h('a', { href: '/api/CloudM.AdminDashboard/main' }, T`CloudM-Admin`), h('small', {}, T` für Servereinstellungen und Benutzer`))),
      part(T`Assistent`, h('label', { className: 'check' }, h('input', { type: 'checkbox', checked: p.isaa, disabled: !!s.isaa_off, onchange: e => save({ isaa: e.target.checked })() }), T`isaa verwenden`),
        s.isaa_off && h('p', { className: 'soft' }, s.isaa_off),
        p.isaa && S.state.isaa_problem && h('p', { className: 'bad' }, S.state.isaa_problem)),
      ...(pro ? [part('Features', h('p', { className: 'soft' }, T`Aus dem Manifest. Eine Änderung gilt nach dem nächsten Start der ToolBox.`), h('div', { className: 'wide' }, h('table', {}, h('tbody', {}, s.features.map(f => h('tr', { 'data-feature': f.name },
        h('td', { className: 'mono' }, f.name, h('small', {}, ` ${f.version}`)), h('td', {}, h('span', { className: `pill ${f.enabled ? 'good' : ''}` }, f.enabled ? T`an` : T`aus`)), h('td', {}, f.description),
        h('td', {}, f.immutable ? h('small', {}, T`immer an`) : button(f.enabled ? T`Ausschalten` : T`Einschalten`, guard(async () => { forgetCommands(); (await go('cli')).pick(f.enabled ? 'manifest disable' : 'manifest enable', { '1.feature': f.name }) }))))))))),
      part(T`Einrichtung`, h('p', {}, h('a', { href: '/setup' }, T`Einrichtung noch einmal durchgehen`)))] : []));
  }
  draw();
  return { update: draw };
}
