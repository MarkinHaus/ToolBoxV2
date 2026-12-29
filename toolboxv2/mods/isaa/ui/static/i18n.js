/**
 * Texts in German and English. The German text is the key:
 *
 *   window.ISAA.texts({ '{0} offen': '{0} open' });      // once per file, at the top
 *   T`${n} offen`                                        // shows the text of the page language
 *
 * The language is the one of <html lang>, set by the server from the manifest (app.language).
 */
(function () {
  'use strict';
  const en = {};
  const english = document.documentElement.lang === 'en';

  window.T = function (parts, ...values) {
    const key = parts.reduce((all, part, i) => all + (i ? `{${i - 1}}` : '') + part, '');
    if (english && !(key in en)) console.warn('[i18n] no English text for:', key);
    return ((english && en[key]) || key).replace(/\{(\d+)\}/g, (_, i) => values[i]);
  };

  /** Fill `data-t` (text), `data-t-title` and `data-t-placeholder` of the static page. */
  function translatePage() {
    if (!english) return;
    const one = (s) => window.T([s]);
    document.querySelectorAll('[data-t]').forEach(el => { el.textContent = one(el.textContent.trim()); });
    document.querySelectorAll('[data-t-placeholder]').forEach(el => { el.placeholder = one(el.placeholder); });
    document.querySelectorAll('[data-t-title]').forEach(el => {
      el.title = one(el.title);
      if (el.hasAttribute('aria-label')) el.setAttribute('aria-label', el.title);
    });
  }

  window.ISAA = window.ISAA || {};
  window.ISAA.lang = english ? 'en' : 'de';
  window.ISAA.texts = (map) => { Object.assign(en, map); };
  window.ISAA.translatePage = translatePage;

  // Texts of index.html
  window.ISAA.texts({
    'Einstellungen': 'Settings',
    'Aktivität ein- oder ausblenden': 'Show or hide activity',
    'Pausieren': 'Pause',
    'Abbrechen': 'Cancel',
    'Frag oder mach…': 'Ask or do…',
    'Hinweis an den laufenden Agenten senden': 'Send a hint to the running agent',
  });
  document.addEventListener('DOMContentLoaded', translatePage);
})();
