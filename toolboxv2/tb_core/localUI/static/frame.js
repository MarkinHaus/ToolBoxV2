// Läuft im abgeschotteten iframe: übersetzt hx-Attribute in Nachrichten an die Seite, die prüft und ausführt.
(() => {
  const waiting = new Map();
  let next = 0;
  const attr = (el, name) => el.getAttribute('hx-' + name) ?? el.getAttribute('data-hx-' + name);
  const inherited = (el, name) => {
    for (; el; el = el.parentElement) if (attr(el, name) != null) return attr(el, name);
    return null;
  };
  const target = el => {
    const t = inherited(el, 'target');
    if (!t || t === 'this') return el;
    if (t.startsWith('closest ')) return el.closest(t.slice(8));
    if (t.startsWith('find ')) return el.querySelector(t.slice(5));
    return document.querySelector(t);
  };
  const values = el => {
    const out = {}, form = el.closest('form');
    const add = (k, v) => { out[k] = k in out ? [].concat(out[k], v) : v };
    if (form) for (const [k, v] of new FormData(form)) add(k, v);
    else if (el.name) add(el.name, el.value);
    try { Object.assign(out, JSON.parse(inherited(el, 'vals') || '{}')) } catch {}
    return out;
  };
  function swap(el, how, html) {
    if (!el || how === 'none') return;
    const box = document.createElement('template');
    box.innerHTML = html;
    for (const s of box.content.querySelectorAll('script')) {  // eingesetzte Skripte laufen sonst nicht
      const n = document.createElement('script');
      n.textContent = s.textContent;
      s.replaceWith(n);
    }
    const nodes = box.content, place = { beforebegin: 'before', afterend: 'after', beforeend: 'append', afterbegin: 'prepend' }[how];
    if (how === 'delete') el.remove();
    else if (place) el[place](nodes);
    else if (how === 'outerHTML' && el !== document.body) el.replaceWith(nodes);
    else el.replaceChildren(nodes);
    scan(document.body);
  }
  function fire(el) {
    const path = attr(el, 'get') ?? attr(el, 'post') ?? attr(el, 'put') ?? attr(el, 'delete');
    const id = ++next;
    waiting.set(id, el);
    parent.postMessage({ hx: id, path, values: values(el) }, '*');
  }
  function scan(root) {
    for (const el of root.querySelectorAll('*')) {
      if (el.hxReady || !['get', 'post', 'put', 'delete'].some(m => attr(el, m) != null)) continue;
      el.hxReady = true;
      const normal = el.matches('form') ? 'submit' : el.matches('input,select,textarea') ? 'change' : 'click';
      for (const spec of (attr(el, 'trigger') || normal).split(',')) {
        const [name, ...more] = spec.trim().split(/\s+/);
        const ms = t => parseFloat(t) * (/ms$/.test(t) ? 1 : 1000) || 0;
        if (name === 'load') { fire(el); continue }
        if (name === 'every') {
          const timer = setInterval(() => el.isConnected ? fire(el) : clearInterval(timer), Math.max(1000, ms(more[0] || '')));
          continue;
        }
        const wait = ms(more.find(m => m.startsWith('delay:'))?.slice(6) || '');
        let timer, last = el.value;
        el.addEventListener(name, e => {
          if (e.type === 'submit' || el.matches('a')) e.preventDefault();
          if (more.includes('changed') && el.value === last) return;
          last = el.value;
          clearTimeout(timer);
          timer = setTimeout(() => fire(el), wait);
        }, { once: more.includes('once') });
      }
    }
  }
  addEventListener('message', e => {
    if (e.source !== parent || !waiting.has(e.data?.hx)) return;
    const el = waiting.get(e.data.hx);
    waiting.delete(e.data.hx);
    if (e.data.html != null) swap(target(el), (inherited(el, 'swap') || 'innerHTML').split(/\s+/)[0], e.data.html);
  });
  addEventListener('DOMContentLoaded', () => {
    scan(document.body);
    const size = () => parent.postMessage({ height: Math.ceil(document.body.getBoundingClientRect().height) + 2 }, '*');
    new ResizeObserver(size).observe(document.body);
    size();
  });
})();
