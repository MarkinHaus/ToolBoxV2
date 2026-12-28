// Einstellungen: nur, was lokal gilt. Servereinstellungen stehen im CloudM-Admin.
import { S, api, button, dialog, guard, h, notice } from './core.js';
import { account, forgetCommands } from './shell.js';

export function view({ go, reload }) {
  const page = document.getElementById('settings');
  const save = change => guard(async () => { await api('state', { settings: change }); await reload() });
  const pick = (name, options, value, onpick) => h('div', { className: 'choices', role: 'radiogroup', 'aria-label': name }, options.map(([id, title, desc]) =>
    h('button', { type: 'button', role: 'radio', 'aria-checked': String(id === value), 'data-pick': id, onclick: () => onpick(id) }, h('b', {}, title), desc && h('small', {}, desc))));
  const part = (title, ...body) => h('section', { className: 'panel' }, h('h2', {}, title), ...body);

  function chooseFolder() {
    const where = h('input', { 'aria-label': 'Pfad', autocomplete: 'off', spellcheck: false, onchange: () => open(where.value) }), list = h('div', { className: 'options' }), hint = h('small', {});
    let turn = 0;
    const open = guard(async path => {
      const mine = ++turn, typed = where.value;
      const f = await api('folders' + (path ? '?path=' + encodeURIComponent(path) : ''));
      if (mine !== turn || where.value !== typed) return;   // a late answer must not replace what was typed meanwhile
      where.value = f.path;
      const sep = f.path.includes('\\') ? '\\' : '/';
      hint.textContent = f.notes ? 'Hier liegen Notizen.' : 'Hier liegen keine Markdown-Notizen.';
      list.replaceChildren(...[f.parent && h('button', { type: 'button', className: 'item', onclick: () => open(f.parent) }, h('span', {}, '↑ Übergeordneter Ordner')),
        ...f.folders.map(n => h('button', { type: 'button', className: 'item', onclick: () => open(f.path.replace(/[\\/]$/, '') + sep + n) }, h('span', {}, n)))].filter(Boolean));
    });
    dialog('Vault-Ordner wählen', h('div', {}, where, hint, list), 'Diesen Ordner nehmen', async () => { await api('vault', { folder: where.value }); await reload(); notice('Ordner gespeichert.') });
    open(S.settings.vault);
  }

  function draw() {
    const s = S.settings, p = s.prefs, pro = s.advanced;
    page.replaceChildren(h('h1', {}, 'Einstellungen'),
      part('Vault-Ordner', h('p', { className: 'soft' }, 'Deine Notizen. Impulse landen hier, der Kompass liest hier offene Aufgaben', p.isaa && ', und isaa sieht denselben Ordner unter /vault', '.'),
        h('div', { className: 'row' }, h('code', { className: 'grow', id: 'vault' }, s.vault || 'noch keiner gewählt'), s.vault && button('Entfernen', guard(async () => { await api('vault', { folder: '' }); await reload() }), 'quiet'), button('Ordner wählen', chooseFolder, 'main'))),
      part('Profil', h('p', { className: 'soft' }, 'Bestimmt, womit die ToolBox startet und was sie zeigt.'),
        pick('Profil', s.profiles.map(x => [x.id, x.title, x.desc]), s.profile, guard(async id => { await api('profile', { profile: id }); await reload(); await go('home'); notice('Profil gewechselt.') })),
        h('label', { className: 'check' }, h('input', { type: 'checkbox', id: 'advanced', checked: pro, onchange: e => save({ advanced: e.target.checked ? 'on' : 'off' })() }), 'Profi-Werkzeuge zeigen: CLI-Studio, Werkstatt, Dienste und Features')),
      part('Aussehen', pick('Stil', [['glass', 'Glass'], ['paper', 'Paper'], ['terminal', 'Terminal']], p.style, v => save({ style: v })()),
        pick('Helligkeit', [['system', 'Wie das System'], ['dark', 'Dunkel'], ['light', 'Hell']], p.theme, v => save({ theme: v })())),
      part('Konto und Passkeys', h('div', { className: 'row' }, h('span', { className: 'grow' }, s.person.signed_in ? `Angemeldet als ${s.person.name}` : 'Nicht angemeldet', s.person.account.linked && `, Gerät verknüpft mit ${s.person.account.username}`), button('Konto öffnen', account)),
        s.person.admin && h('p', {}, h('a', { href: '/api/CloudM.AdminDashboard/main' }, 'CloudM-Admin'), h('small', {}, ' für Servereinstellungen und Benutzer'))),
      part('Assistent', h('label', { className: 'check' }, h('input', { type: 'checkbox', checked: p.isaa, disabled: !!s.isaa_off, onchange: e => save({ isaa: e.target.checked })() }), 'isaa verwenden'),
        s.isaa_off && h('p', { className: 'soft' }, s.isaa_off),
        p.isaa && S.state.isaa_problem && h('p', { className: 'bad' }, S.state.isaa_problem)),
      ...(pro ? [part('Features', h('p', { className: 'soft' }, 'Aus dem Manifest. Eine Änderung gilt nach dem nächsten Start der ToolBox.'), h('div', { className: 'wide' }, h('table', {}, h('tbody', {}, s.features.map(f => h('tr', { 'data-feature': f.name },
        h('td', { className: 'mono' }, f.name, h('small', {}, ` ${f.version}`)), h('td', {}, h('span', { className: `pill ${f.enabled ? 'good' : ''}` }, f.enabled ? 'an' : 'aus')), h('td', {}, f.description),
        h('td', {}, f.immutable ? h('small', {}, 'immer an') : button(f.enabled ? 'Ausschalten' : 'Einschalten', guard(async () => { forgetCommands(); (await go('cli')).pick(f.enabled ? 'manifest disable' : 'manifest enable', { '1.feature': f.name }) }))))))))),
      part('Einrichtung', h('p', {}, h('a', { href: '/setup' }, 'Einrichtung noch einmal durchgehen')))] : []));
  }
  draw();
  return { update: draw };
}
