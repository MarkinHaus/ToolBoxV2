/**
 * Widget mode — GridStack-based widget host.
 *
 * Triggered by:
 *   - Manual toggle (button on header or shortcut)
 *   - Agent emitting `widget_create` / synthetic frame (or a tool_start with name=create_widget)
 *
 * Built-in adapters (task 19):
 *   - markdown:  marked.min.js → HTML (sandboxed via DOMPurify-lite)
 *   - vega:      vega-embed via CDN
 *   - code:      <pre><code> (no syntax highlight yet)
 *   - table:     CSS grid
 *   - form:      input chain
 *   - html:      custom render_js executed in sandboxed iframe (task 23)
 *   - htmldoc:   raw html view in sandboxed iframe (task 23)
 *
 * External libs loaded lazily from CDN on first use:
 *   - https://cdn.jsdelivr.net/npm/gridstack@10/dist/gridstack-all.js
 *   - https://cdn.jsdelivr.net/npm/marked/marked.min.js
 *   - https://cdn.jsdelivr.net/npm/vega@5 + vega-lite + vega-embed
 */
(function () {
  'use strict';

  const Store = window.ISAA.Store;
  window.ISAA.texts({
    'Antworten aus „{0}“:': 'Answers from "{0}":',
    'Formular': 'Form',
    'Gesendet ✓': 'Sent ✓',
    'Widgets lassen sich nicht anzeigen: {0}': 'Widgets cannot be shown: {0}',
  });
  const CDN = {
    gridstackJs: 'https://cdn.jsdelivr.net/npm/gridstack@10.3.1/dist/gridstack-all.js',
    gridstackCss: 'https://cdn.jsdelivr.net/npm/gridstack@10.3.1/dist/gridstack.min.css',
    marked: 'https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js',
    vega: 'https://cdn.jsdelivr.net/npm/vega@5',
    vegaLite: 'https://cdn.jsdelivr.net/npm/vega-lite@5',
    vegaEmbed: 'https://cdn.jsdelivr.net/npm/vega-embed@6',
  };

  const loadedScripts = new Map(); // url -> Promise
  function loadScript(url) {
    if (loadedScripts.has(url)) return loadedScripts.get(url);
    const p = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = url;
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => { loadedScripts.delete(url); s.remove(); reject(new Error('Failed to load ' + url)); };
      document.head.appendChild(s);
    });
    loadedScripts.set(url, p);
    return p;
  }
  function loadCss(url) {
    if (loadedScripts.has(url)) return;
    const l = document.createElement('link');
    l.rel = 'stylesheet';
    l.href = url;
    document.head.appendChild(l);
    loadedScripts.set(url, true);
  }

  function escape(s) {
    return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  }

  // ============================================================================
  // ADAPTERS (task 19)
  // ============================================================================

  const adapters = {
    markdown: async (root, props) => {
      await loadScript(CDN.marked);
      const md = props.md || '';
      // marked is on window.marked after load
      root.innerHTML = window.marked ? window.marked.parse(md) : `<pre>${escape(md)}</pre>`;
    },

    vega: async (root, props) => {
      await loadScript(CDN.vega);
      await loadScript(CDN.vegaLite);
      await loadScript(CDN.vegaEmbed);
      const spec = props.spec || {};
      try {
        const box = root.appendChild(document.createElement('div'));   // without the padding: "container" measures it
        box.style.width = '100%';
        await window.vegaEmbed(box, spec, { actions: false, config: chartLook(root) });
      } catch (e) {
        root.innerHTML = `<pre class="bad">${escape(e.message)}</pre>`;
      }
    },

    code: (root, props) => {
      const lang = props.lang || '';
      const code = props.code || '';
      root.innerHTML = `<pre><code class="lang-${escape(lang)}">${escape(code)}</code></pre>`;
    },

    table: (root, props) => {
      const row = (cells, tag) => `<tr>${cells.map(v => `<${tag}>${escape(v)}</${tag}>`).join('')}</tr>`;
      root.innerHTML = `<div class="wide"><table><thead>${row(props.columns || [], 'th')}</thead>`
        + `<tbody>${(props.rows || []).map(r => row(r, 'td')).join('')}</tbody></table></div>`;
    },

    form: (root, props, api) => {
      const draft = api.draft() || {};
      const nameOf = (f) => String(f.name || f.id || f.label || '');
      const control = (f) => {
        const name = escape(nameOf(f));
        const value = String(draft[nameOf(f)] ?? f.default ?? '');
        if (f.type === 'textarea') return `<textarea name="${name}" rows="3">${escape(value)}</textarea>`;
        if (f.type === 'select') {
          // an option is a text or {value, label}
          const options = (f.options || []).map(o => (o && typeof o === 'object') ? o : { value: o, label: o });
          return `<select name="${name}"><option value="">–</option>${options.map(o => {
            const v = String(o.value ?? o.label);
            return `<option value="${escape(v)}" ${v === value ? 'selected' : ''}>${escape(o.label ?? o.value)}</option>`;
          }).join('')}</select>`;
        }
        return `<input name="${name}" type="${escape(f.type || 'text')}" value="${escape(value)}">`;
      };
      const text = (f) => escape(f.label || nameOf(f));
      root.innerHTML = '<form class="widget-form fields">'
        + (props.fields || []).map(f => `<label>${f.type === 'checkbox' ? control(f) + text(f) : text(f) + control(f)}</label>`).join('')
        + `<button class="btn-primary" type="submit">${escape(props.submit_label || 'Submit')}</button></form>`;
      const values = () => Object.fromEntries([...root.querySelectorAll('input, textarea, select')].map(i => [i.name, i.value]));
      const button = root.querySelector('button[type=submit]');
      const showSent = () => {   // sent is what the server has; a changed answer can be sent again
        const sent = JSON.stringify(values()) === JSON.stringify(api.sent());
        button.disabled = sent;
        button.textContent = sent ? T`Gesendet ✓` : (props.submit_label || 'Submit');
      };
      api.onSent = showSent;
      showSent();
      root.querySelector('form').addEventListener('input', () => { api.saveDraft(values()); showSent(); });
      root.querySelector('form').addEventListener('submit', (e) => {
        e.preventDefault();
        button.disabled = true;   // until the server confirms it or an answer changes
        const answers = values();
        api.answer(answers, [T`Antworten aus „${props.title || T`Formular`}“:`,
          ...(props.fields || []).map(f => `- ${f.label || nameOf(f)}: ${answers[nameOf(f)] || '–'}`)].join('\n'));
      });
    },

    // Custom HTML — runs render_js in a sandboxed iframe (task 23)
    // render_js may be EITHER a function expression `(root, props, api) => {…}`
    // (renders into root, return value ignored) OR a plain body that uses
    // `props`/`root`/`api` and `return`s a Node (it gets appended to root).
    html: (root, props, api, widgetId) => {
      const renderJs = props.render_js || '';
      const initialProps = props.props || {};
      // Keep injected source from closing the inline <script> early.
      const safeSrc = JSON.stringify(renderJs).replace(/<\//g, '<\\/');
      const safeProps = JSON.stringify(initialProps).replace(/<\//g, '<\\/');
      const safeWid = JSON.stringify(widgetId);
      const iframe = document.createElement('iframe');
      iframe.sandbox = 'allow-scripts';
      const html = `<!DOCTYPE html><html><head>${standardLook(widgetId)}</head><body><div id="root"></div>
      <script>
        const api = {
          emit: (name, payload) => parent.postMessage({ __isaa: true, widgetId: ${safeWid}, action: name, payload }, '*'),
          set_var: (scope, key, value) => parent.postMessage({ __isaa: true, widgetId: ${safeWid}, kind: 'set_var', scope, key, value }, '*'),
        };
        const __root = document.getElementById('root');
        const __props = ${safeProps};
        const __src = ${safeSrc};
        try {
          let fn = null;
          // Try expression form first: wrapping in parens makes it an expression.
          try { fn = (0, eval)('(' + __src + ')'); } catch (_) { fn = null; }
          if (typeof fn === 'function') {
            // Expression contract: renders into root, return value ignored.
            fn(__root, __props, api);
          } else {
            // Body contract: build element, return it; caller appends.
            const out = (new Function('root', 'props', 'api', __src))(__root, __props, api);
            if (out instanceof Node) __root.appendChild(out);
          }
        } catch (e) {
          document.body.innerHTML = '<pre class="bad">' + (e.message || e) + '</pre>';
        }
      </script></body></html>`;
      iframe.srcdoc = html;
      root.appendChild(iframe);
    },
    // Raw HTML document — file content rendered as-is in a sandboxed iframe.
    // Injects a window.storage shim that proxies to the parent → WS set_var
    // (keys prefixed 'storage:', scope 'agent' = per chat). No page change needed.
    htmldoc: (root, props, api, widgetId) => {
      seedVarCache();
      const snapshot = {};
      for (const k in varCache.agent) {
        if (k.indexOf('storage:') === 0) snapshot[k] = varCache.agent[k];
      }
      const safeWid = JSON.stringify(widgetId);
      const safeSnap = JSON.stringify(snapshot).replace(/<\//g, '<\\/');
      const boot = `<script>(function(){
        var W = ${safeWid}, PREFIX = 'storage:', cache = ${safeSnap};
        function post(key, value){ parent.postMessage({ __isaa: true, widgetId: W, kind: 'set_var', scope: 'agent', key: key, value: value }, '*'); }
        window.storage = {
          get: function(key){ var k = PREFIX + key; return Promise.resolve((k in cache && cache[k] != null) ? { key: key, value: cache[k] } : null); },
          set: function(key, value){ var k = PREFIX + key; cache[k] = value; post(k, value); return Promise.resolve({ key: key, value: value }); },
          delete: function(key){ var k = PREFIX + key; delete cache[k]; post(k, null); return Promise.resolve({ key: key, deleted: true }); },
          list: function(prefix){ var out = []; for (var k in cache){ if (k.indexOf(PREFIX) === 0){ var bare = k.slice(PREFIX.length); if (!prefix || bare.indexOf(prefix) === 0) out.push(bare); } } return Promise.resolve({ keys: out }); }
        };
        // Sandbox = opaque origin → native localStorage/sessionStorage throw.
        // localStorage: cache-backed + persisted via storage: bridge. sessionStorage: in-memory.
        function mkLS(backing, persist){
          return {
            getItem: function(key){ var k = PREFIX + key; return (k in backing && backing[k] != null) ? String(backing[k]) : null; },
            setItem: function(key, value){ var k = PREFIX + key; backing[k] = String(value); if (persist) post(k, String(value)); },
            removeItem: function(key){ var k = PREFIX + key; delete backing[k]; if (persist) post(k, null); },
            clear: function(){ for (var k in backing){ if (k.indexOf(PREFIX) === 0){ if (persist) post(k, null); delete backing[k]; } } },
            key: function(i){ var ks = []; for (var k in backing){ if (k.indexOf(PREFIX) === 0) ks.push(k); } return ks[i] ? ks[i].slice(PREFIX.length) : null; },
            get length(){ var n = 0; for (var k in backing){ if (k.indexOf(PREFIX) === 0) n++; } return n; }
          };
        }
        try {
          Object.defineProperty(window, 'localStorage', { value: mkLS(cache, true), configurable: true });
          Object.defineProperty(window, 'sessionStorage', { value: mkLS({}, false), configurable: true });
        } catch (e) {}
        window.addEventListener('message', function(e){
          var d = e.data;
          if (d && d.__isaa_var_set && typeof d.key === 'string' && d.key.indexOf(PREFIX) === 0) cache[d.key] = d.value;
        });
      })();<\/script>`;
      const iframe = document.createElement('iframe');
      iframe.sandbox = 'allow-scripts';
      // A page that styles itself, in whatever way, keeps its look on white; one without gets the standard.
      const own = /style|bgcolor|<font|<script[^>]+src=/i.test(props.html || '');
      iframe.className = own ? 'own-look' : '';
      iframe.srcdoc = injectBoot(props.html || '', own ? boot : standardLook(widgetId) + boot);
      root.appendChild(iframe);
    },
  };

  // ============================================================================
  // LOOK — widget.css, also inside the sandboxed pages and the charts
  // ============================================================================

  const theme = () => document.documentElement.dataset.theme || 'dark';

  // The page of an HTML widget has no origin: it may not load the fonts, so it gets them inside the text.
  let lookCss = '';
  async function loadLook() {
    if (lookCss) return;
    const load = async (url) => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r;
    };
    let css = await (await load('/static/widget.css')).text();
    for (const [whole, url] of [...css.matchAll(/url\((\/plex\/[^)]+)\)/g)]) {
      const blob = await (await load(url)).blob();
      const data = await new Promise((done, failed) => {
        const reader = new FileReader();
        reader.onload = () => done(reader.result);
        reader.onerror = () => failed(reader.error);
        reader.readAsDataURL(blob);
      });
      css = css.replace(whole, `url(${data})`);
    }
    lookCss = css;
  }

  /** For the head of a sandboxed page: the look, the theme of the UI also when it changes, its height once. */
  function standardLook(widgetId) {
    return `<style>${lookCss}</style><script>(function(){
      var html = document.documentElement;
      html.classList.add('widget-body');
      html.dataset.theme = ${JSON.stringify(theme())};
      addEventListener('message', function(e){ if (e.source === parent && e.data && e.data.__isaa_theme) html.dataset.theme = e.data.__isaa_theme; });
      addEventListener('load', function(){ parent.postMessage({ __isaa: true, widgetId: ${JSON.stringify(widgetId)}, kind: 'height', value: document.body.scrollHeight + 28 }, '*'); });
    })();<\/script>`;
  }

  /** Vega config with the colours of the card; what the spec sets itself wins. */
  function chartLook(root) {
    const css = getComputedStyle(root);
    const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
    const color = (name) => {     // vega does not read every notation of CSS
      c.clearRect(0, 0, 1, 1);
      c.fillStyle = css.getPropertyValue(name);
      c.fillRect(0, 0, 1, 1);
      const [r, g, b, a] = c.getImageData(0, 0, 1, 1).data;
      return `rgba(${r},${g},${b},${(a / 255).toFixed(3)})`;
    };
    const font = css.getPropertyValue('--font-sans').trim();
    const [text, soft, edge] = ['--text-main', '--soft', '--edge'].map(color);
    const series = css.getPropertyValue('--series').split(',').map(s => s.trim());
    const labels = { labelColor: soft, titleColor: soft, labelFont: font, titleFont: font, labelFontSize: 13, titleFontSize: 13, titleFontWeight: 500 };
    return {
      background: 'transparent', font, padding: 2,
      view: { stroke: 'transparent' },
      axis: { ...labels, gridColor: edge, gridOpacity: 0.5, domainColor: edge, tickColor: edge },
      legend: labels, header: labels,
      title: { color: text, subtitleColor: soft, font, subtitleFont: font, fontSize: 15, subtitleFontSize: 13, fontWeight: 600, anchor: 'start' },
      mark: { color: series[0] }, text: { color: text }, rule: { color: soft },
      range: { category: series },
    };
  }

  new MutationObserver(() => {
    for (const [id, w] of widgets) {
      if (w.template === 'vega') paint(id);
      const frame = w.el.querySelector('iframe');
      if (frame) frame.contentWindow.postMessage({ __isaa_theme: theme() }, '*');
    }
  }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // ============================================================================
  // WIDGET HOST (task 18)
  // ============================================================================

  // `specs` is what this chat has, shown or not. The stored chat decides which widgets of the agent exist;
  // the browser adds what only it knows: position, half-filled forms, widgets the user opened himself.
  // `widgets` are the ones in the grid; it lives only while the widget view is shown.
  const specs = new Map();    // widget_id -> { template, props, pin, geom, draft, sent, local }
  let grid = null;
  let opening = null;         // promise while gridstack loads
  const widgets = new Map();  // widget_id -> { template, props, el, api }
  const templateSpecs = new Map(); // template_id -> { name, adapter, schema, render_js } (custom only)

  const body = document.querySelector('.isaa-body');
  const isOpen = () => !!grid;

  /** Show the grid with all widgets of the chat. False: it could not be shown, or the chat changed meanwhile. */
  async function openGrid() {
    if (grid) return true;
    if (!opening) opening = buildGrid().finally(() => { opening = null; });
    return opening;
  }

  async function buildGrid() {
    const chat = Store.activeChatId;
    try {
      loadCss(CDN.gridstackCss);
      await Promise.all([loadScript(CDN.gridstackJs),
        loadLook().catch(e => console.warn('[widget] HTML widgets without the standard look:', e.message))]);
    } catch (e) {
      _toast(T`Widgets lassen sich nicht anzeigen: ${e.message}`, 'error');
      return false;
    }
    if (chat !== Store.activeChatId) return false;
    document.getElementById('view').innerHTML = '<div class="grid-stack" id="widget-grid"></div>';
    body.dataset.view = 'widgets';
    grid = window.GridStack.init({
      column: 12,
      cellHeight: 70,
      margin: 8,
      animate: true,
      float: true,              // agent can place widgets at explicit x/y
      disableResize: false,
      disableDrag: false,
      handle: '.widget-header', // drag by header → doesn't conflict with body scroll
    }, '#widget-grid');
    fitColumns();
    for (const id of specs.keys()) mount(id);
    grid.on('change', saveLayout);   // geometry after drag/resize
    saveLayout();
    return true;
  }

  // Responsive: 1 column under 768px
  function fitColumns() {
    if (grid) grid.column(window.innerWidth <= 767 ? 1 : 12);
  }
  window.addEventListener('resize', fitColumns);

  /** Take the grid down; what the chat has stays in `specs`. */
  function dropGrid() {
    if (!grid) return;
    rememberGeometry();
    const old = grid;
    grid = null;
    widgets.clear();
    controllerBody = null;
    old.offAll();
    old.destroy(false);
  }

  // ============================================================================
  // PERSISTENCE — per chat in the browser, on top of the stored chat
  // ============================================================================

  const _layoutKey = () => 'isaa.widgets.' + (Store.activeChatId || '_');
  const _modeKey = () => 'isaa.widgets_open.' + (Store.activeChatId || '_');

  function lsSet(key, value) {
    try { localStorage.setItem(key, value); } catch (e) { console.warn('[widget] not saved in the browser:', e.message); }
  }

  let ctlGeom = null;

  function rememberGeometry() {
    if (!grid || grid.getColumn() !== 12) return;  // the single column of a phone is no layout of its own
    for (const [id, w] of widgets) {
      const n = w.el.gridstackNode;
      if (!n) continue;
      const geom = { x: n.x, y: n.y, w: n.w, h: n.h };
      if (id === CONTROLLER_ID) ctlGeom = geom;
      else if (specs.has(id)) specs.get(id).geom = geom;
    }
  }

  function saveLayout() {
    rememberGeometry();
    const out = [...specs].map(([id, sp]) => ({
      widgetId: id, local: sp.local, draft: sp.draft, ...sp.geom,
      ...(sp.local ? { template: sp.template, props: sp.props, pin: sp.pin } : {}),
    }));
    if (ctlGeom) out.push({ widgetId: CONTROLLER_ID, ...ctlGeom });
    lsSet(_layoutKey(), JSON.stringify(out));
  }

  function loadLayout() {
    try {
      return (JSON.parse(localStorage.getItem(_layoutKey())) || []).filter(s => s && s.widgetId);
    } catch (_) { return []; }
  }

  function saveMode() {
    lsSet(_modeKey(), !grid ? '' : widgets.has(CONTROLLER_ID) ? 'controller' : 'widgets');
  }

  /** Read the widgets of the chat again from its frames and from the browser. */
  function loadChat() {
    specs.clear();
    ctlGeom = null;
    const known = new Set();
    for (const f of Store.frames) {
      const id = f.widget_id, sp = specs.get(id);
      if (f.type === 'widget_create') {
        known.add(id);
        specs.set(id, { template: f.template, props: { ...f.props }, pin: f.pin || null, local: false });
      } else if (f.type === 'widget_update' && sp) Object.assign(sp.props, f.props_patch);
      else if (closes(f)) specs.delete(id);
      else if (submits(f) && sp) sp.sent = sp.draft = f.payload;
      else if (f.type === 'template_register') handleFrame(f);
    }
    for (const s of loadLayout()) {
      const geom = s.w ? { x: s.x, y: s.y, w: s.w, h: s.h } : null;
      if (s.widgetId === CONTROLLER_ID) { ctlGeom = geom; continue; }
      if (specs.has(s.widgetId)) Object.assign(specs.get(s.widgetId), { geom }, s.draft && { draft: s.draft });
      else if (s.local !== false && s.template && !known.has(s.widgetId)) {
        specs.set(s.widgetId, { template: s.template, props: s.props || {}, pin: s.pin || null, geom, draft: s.draft, local: true });
      }
    }
    if (!grid) return;     // else a rollback while the widgets are shown
    for (const id of [...widgets.keys()]) if (id !== CONTROLLER_ID) unmount(id);
    for (const id of specs.keys()) mount(id);
  }

  Store.on('chat:changed', () => { dropGrid(); loadChat(); });
  Store.on('frames:reset', loadChat);

  /** After a reload: show the widgets again if they were shown. False: show the chat. */
  async function restoreMode() {
    const mode = localStorage.getItem(_modeKey());
    if (!mode || (mode === 'widgets' && !specs.size) || !await openGrid()) return false;
    if (mode === 'controller') createControllerWidget();
    return true;
  }

  // ============================================================================
  // WIDGETS
  // ============================================================================

  const closes = (f) => f.type === 'widget_close' || (f.type === 'widget_event' && f.action === 'closed');

  const submits = (f) => f.type === 'widget_event' && f.action === 'submit';

  const nameOfWidget = (sp) => String(sp.props.title || sp.template);

  function addCard(id, title, geom, pin, closable) {
    const g = geom || pin || {};
    const lock = pin ? 'gs-no-resize="true" gs-no-move="true"' : '';  // only an agent pin locks
    const wrapper = document.createElement('div');
    wrapper.innerHTML = `<div class="grid-stack-item" gs-w="${g.w || 4}" gs-h="${g.h || 3}" gs-x="${g.x ?? 0}" gs-y="${g.y ?? 0}" ${lock} data-widget-id="${escape(id)}">
      <div class="grid-stack-item-content widget-card">
        <div class="widget-header">
          <span class="widget-title">${escape(title)}</span>
          ${closable ? '<button class="widget-close" data-action="close">×</button>' : ''}
        </div>
        <div class="widget-body"></div>
      </div>
    </div>`;
    const el = wrapper.firstElementChild;
    grid.addWidget(el);
    return el;
  }

  /** Put a widget of this chat into the grid. Without its template it waits: registerTemplate calls again. */
  function mount(id) {
    const sp = specs.get(id);
    if (!grid || !sp || widgets.has(id)) return;
    if (!adapters[sp.template]) {
      console.warn('[widget] unknown adapter:', sp.template);
      return;
    }
    const send = (action, payload) => window.ISAA.WS.send({ op: 'widget_action', widget_id: id, action, payload });
    const api = {
      emit: send,
      set_var: (scope, key, value) => send('set_var', { scope, key, value }),
      // The answers of a form go to the agent as a message of the user: `text` is that message.
      answer: (payload, text) => window.ISAA.WS.sendWhenReady({ op: 'widget_action', widget_id: id, action: 'submit', payload, text }),
      sent: () => sp.sent,
      draft: () => sp.draft,
      saveDraft: (values) => { sp.draft = values; saveLayout(); },
    };
    const el = addCard(id, nameOfWidget(sp), sp.geom, sp.pin, true);
    el.querySelector('[data-action="close"]').addEventListener('click', () => closeWidget(id, true));
    // A widget without a size yet gets the height of its content.
    const w = { template: sp.template, props: sp.props, el, api, fit: !sp.geom && !sp.pin };
    widgets.set(id, w);
    paint(id).then(() => {
      const root = el.querySelector('.widget-body');
      if (!root.querySelector('iframe')) fitHeight(id, root.scrollHeight);    // a page tells its height itself
    });
    if (controllerBody) renderControllerBody();
  }

  function fitHeight(id, px) {
    const w = widgets.get(id);
    if (!grid || !w || !w.fit || !(px > 0)) return;
    w.fit = false;
    const rows = Math.ceil((px + w.el.querySelector('.widget-header').offsetHeight + 2 * grid.opts.margin + 2) / grid.getCellHeight());
    if (rows > 3) grid.update(w.el, { h: Math.min(rows, 8) });
  }

  async function paint(id) {
    const w = widgets.get(id);
    const root = w.el.querySelector('.widget-body');
    root.innerHTML = '';
    try { await adapters[w.template](root, w.props, w.api, id); }
    catch (e) { root.innerHTML = `<pre class="bad">${escape(e.message)}</pre>`; }
  }

  function unmount(id) {
    const w = widgets.get(id);
    if (!w) return;
    widgets.delete(id);
    grid.removeWidget(w.el);
    if (controllerBody) renderControllerBody();
  }

  /** A new widget, of the agent (`local` false) or of the user, and the view that shows it. */
  async function createWidget(widgetId, template, props, pin, local = true) {
    if (!specs.has(widgetId)) specs.set(widgetId, { template, props: { ...props }, pin: pin || null, local });
    if (await openGrid()) mount(widgetId);
    saveLayout();
    saveMode();
  }

  function closeWidget(widgetId, byUser) {
    const sp = specs.get(widgetId);
    if (!sp) return;
    // The stored chat has to know it, or the widget would be back after a reload.
    if (byUser && !sp.local) window.ISAA.WS.sendWhenReady({ op: 'widget_action', widget_id: widgetId, action: 'closed', payload: {} });
    unmount(widgetId);
    specs.delete(widgetId);
    saveLayout();
    if (grid && widgets.size === 0) exitWidgetMode();
  }

  function updateWidget(widgetId, propsPatch) {
    const sp = specs.get(widgetId);
    if (!sp) return;
    Object.assign(sp.props, propsPatch);
    if (sp.local) saveLayout();
    if (!widgets.has(widgetId)) return;
    widgets.get(widgetId).el.querySelector('.widget-title').textContent = nameOfWidget(sp);
    if (controllerBody) renderControllerBody();
    paint(widgetId);
  }

  function exitWidgetMode() {
    saveLayout();
    dropGrid();
    saveMode();
    body.dataset.view = Store.activeChatId ? 'chat' : 'welcome';
    window.ISAA.App.showView();
  }

  /** Manual switch between chat and widget mode (bottom-right button). */
  async function toggleMode() {
    if (opening) return;     // it is on its way
    if (grid) { exitWidgetMode(); return; }
    if (!await openGrid()) return;
    createControllerWidget();
    saveMode();
  }

  // ============================================================================
  // CONTROLLER WIDGET (manual open/close + template import/export)
  // ============================================================================

  const CONTROLLER_ID = '__controller__';
  const BUILTINS = new Set(['markdown', 'vega', 'code', 'table', 'form', 'html', 'htmldoc']);
  let controllerBody = null;

  function genId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID().replace(/-/g, '').slice(0, 12);
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  function _toast(msg, kind) {
    if (window.ISAA && window.ISAA.UI && window.ISAA.UI.toast) window.ISAA.UI.toast(msg, kind || 'info');
    else console.log('[widgets]', msg);
  }

  function importTemplate(spec) {
    if (!spec || !spec.template_id) return false;
    if (BUILTINS.has(spec.template_id)) return false;  // never override built-ins
    delete adapters[spec.template_id];                 // allow re-import / overwrite
    registerTemplate(spec.template_id, spec.adapter || 'html', spec.render_js || null, spec.name, spec.schema);
    return true;
  }

  function importTemplatesFromFile(file) {
    const reader = new FileReader();
    reader.onload = () => {
      let data;
      try { data = JSON.parse(reader.result); }
      catch (e) { _toast('Import JSON ungültig: ' + e.message, 'error'); return; }
      const list = Array.isArray(data) ? data : [data];
      let n = 0;
      for (const spec of list) { if (importTemplate(spec)) n++; }
      _toast(n + ' Template(s) importiert', 'info');
      renderControllerBody();
    };
    reader.onerror = () => _toast('Datei lesen fehlgeschlagen', 'error');
    reader.readAsText(file);
  }

  function exportTemplates() {
    const specs = [...templateSpecs.entries()].map(([id, s]) => ({
      template_id: id, name: s.name, adapter: s.adapter, schema: s.schema, render_js: s.render_js,
    }));
    if (!specs.length) { _toast('Keine custom Templates zum Export', 'info'); return; }
    const blob = new Blob([JSON.stringify(specs, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'isaa_templates.json';
    document.body.appendChild(a); a.click(); a.remove();
    URL.revokeObjectURL(url);
  }

  function resetStorageKey(key) {
    varCache.agent[key] = null;   // optimistic → no double reload from the echo
    if (window.ISAA.WS) window.ISAA.WS.send({ op: 'widget_action', widget_id: CONTROLLER_ID, action: 'set_var', payload: { scope: 'agent', key, value: null } });
    for (const [wid, w] of widgets) if (w.template === 'htmldoc') updateWidget(wid, {});
    renderControllerBody();
  }

  function renderControllerBody() {
    if (!controllerBody) return;
    const prevTpl = (controllerBody.querySelector('.ctl-tpl') || {}).value;
    const prevProps = (controllerBody.querySelector('.ctl-props') || {}).value;
    const opts = Object.keys(adapters).filter(k => k !== 'html')
      .map(k => `<option value="${escape(k)}">${escape(k)}</option>`).join('');
    const active = [...specs.keys()];
    seedVarCache();
    const none = '<li class="soft">keine</li>';
    const activeHtml = active.map(id => {
      const sp = specs.get(id), name = nameOfWidget(sp);
      return `<li data-of="${escape(id)}" title="${escape(name)} (${escape(id)})">
        <span>${escape(name)}</span>${name === sp.template ? '' : `<small>${escape(sp.template)}</small>`}
        <button class="ctl-close-one quiet" data-id="${escape(id)}">×</button>
      </li>`;
    }).join('') || none;
    const stateHtml = Object.keys(varCache.agent).filter(k => k.indexOf('storage:') === 0 && varCache.agent[k] != null)
      .map(k => `<li>
        <span>${escape(k.slice(8))}</span>
        <button class="ctl-reset-state quiet" data-key="${escape(k)}" title="Reset">⟲</button>
      </li>`).join('') || none;
    for (const w of widgets.values()) w.el.classList.remove('pointed');
    controllerBody.innerHTML = `
      <div class="widget-ctl">
        <section>
          <h3>Open widget</h3>
          <select class="ctl-tpl">${opts}</select>
          <textarea class="ctl-props" rows="3" spellcheck="false" placeholder='{"md":"# hi"}'>{}</textarea>
          <button class="ctl-create btn-primary">Create</button>
        </section>
        <section><h3>Active</h3><ul class="ctl-active">${activeHtml}</ul></section>
        <section>
          <h3>Templates</h3>
          <div class="row">
            <label class="btn-secondary">Import<input type="file" accept="application/json,.json" class="ctl-import" hidden></label>
            <button class="ctl-export btn-secondary">Export</button>
          </div>
        </section>
        <section><h3>Page-State (storage:)</h3><ul class="ctl-state">${stateHtml}</ul></section>
      </div>`;
    const selEl = controllerBody.querySelector('.ctl-tpl');
    if (prevTpl && [...selEl.options].some(o => o.value === prevTpl)) selEl.value = prevTpl;
    if (prevProps !== undefined && prevProps !== '') controllerBody.querySelector('.ctl-props').value = prevProps;
    controllerBody.querySelector('.ctl-create').addEventListener('click', () => {
      const tpl = controllerBody.querySelector('.ctl-tpl').value;
      if (!tpl) return;
      let props = {};
      try { props = JSON.parse(controllerBody.querySelector('.ctl-props').value || '{}'); }
      catch (e) { _toast('Props kein valides JSON: ' + e.message, 'error'); return; }
      createWidget(genId(), tpl, props);
    });
    controllerBody.querySelectorAll('.ctl-close-one').forEach(b => {
      b.addEventListener('click', () => closeWidget(b.dataset.id, true));
    });
    controllerBody.querySelectorAll('[data-of]').forEach(li => {   // which card is it? also with two of one name
      const mark = (on) => { const w = widgets.get(li.dataset.of); if (w) w.el.classList.toggle('pointed', on); };
      li.addEventListener('mouseenter', () => mark(true));
      li.addEventListener('mouseleave', () => mark(false));
    });
    controllerBody.querySelectorAll('.ctl-reset-state').forEach(b => {
      b.addEventListener('click', () => resetStorageKey(b.dataset.key));
    });
    controllerBody.querySelector('.ctl-export').addEventListener('click', exportTemplates);
    controllerBody.querySelector('.ctl-import').addEventListener('change', (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) importTemplatesFromFile(f);
      e.target.value = '';
    });
  }

  function createControllerWidget() {
    if (!grid || widgets.has(CONTROLLER_ID)) return;
    const el = addCard(CONTROLLER_ID, 'Controller', ctlGeom || { x: 0, y: 0, w: 3, h: 8 }, null, false);
    controllerBody = el.querySelector('.widget-body');
    widgets.set(CONTROLLER_ID, { template: 'controller', props: {}, el, api: null });
    renderControllerBody();
  }

  // ============================================================================
  // FRAME ROUTING — recognize widget_create/update/close/template_register/var_set
  // ============================================================================

  // Local cache of agent + global vars (mirrors server-side meta.ui.vars_*)
  const varCache = { agent: {}, global: {} };

  // Seed parent var cache from this chat's persisted meta.ui (read path for B).
  function seedVarCache() {
    const ui = (Store.chatMeta && Store.chatMeta.ui) || {};
    const a = ui.vars_agent || {};
    for (const k in a) if (!(k in varCache.agent)) varCache.agent[k] = a[k];
    const g = ui.vars_global || {};
    for (const k in g) if (!(k in varCache.global)) varCache.global[k] = g[k];
  }

  // Inject a bootstrap <script> before the page's own scripts (into <head>, else <html>, else prepend).
  function injectBoot(html, boot) {
    if (/<head[^>]*>/i.test(html)) return html.replace(/<head[^>]*>/i, m => m + boot);
    if (/<html[^>]*>/i.test(html)) return html.replace(/<html[^>]*>/i, m => m + boot);
    return boot + html;
  }

  function handleFrame(frame) {
    if (frame.type === 'widget_create') {
      createWidget(frame.widget_id, frame.template, frame.props || {}, frame.pin, false);
      return true;
    }
    if (frame.type === 'widget_update') {
      updateWidget(frame.widget_id, frame.props_patch || {});
      return true;
    }
    if (closes(frame)) {
      closeWidget(frame.widget_id);
      return true;
    }
    if (submits(frame)) {
      const sp = specs.get(frame.widget_id), w = widgets.get(frame.widget_id);
      if (sp) sp.sent = frame.payload;
      if (w && w.api.onSent) w.api.onSent();
      return true;
    }
    if (frame.type === 'template_register') {
      registerTemplate(frame.template_id, frame.adapter, frame.render_js, frame.name, frame.schema);
      return true;
    }
    if (frame.type === 'var_set') {
      const scope = frame.scope === 'global' ? 'global' : 'agent';
      const prev = varCache[scope][frame.key];
      const changed = JSON.stringify(prev) !== JSON.stringify(frame.value);
      varCache[scope][frame.key] = frame.value;
      for (const [wid, w] of widgets) {
        const iframe = w.el.querySelector('iframe');
        if (iframe && iframe.contentWindow) {
          try { iframe.contentWindow.postMessage({ __isaa_var_set: true, scope, key: frame.key, value: frame.value }, '*'); } catch (_) {}
        }
      }
      // External (e.g. agent) change to an html-doc storage key → reload so the page re-reads.
      // Self-writes are suppressed: the parent updates varCache optimistically → changed=false.
      if (changed && String(frame.key).indexOf('storage:') === 0) {
        for (const [wid, w] of widgets) if (w.template === 'htmldoc') updateWidget(wid, {});
      }
      return true;
    }
    return false;
  }

  /** Register a custom template that proxies to an existing adapter or uses html sandbox. */
  function registerTemplate(templateId, baseAdapter, renderJs, name, schema) {
    if (adapters[templateId]) return;  // do not overwrite
    if (renderJs) {
      // Custom template: render in iframe with the supplied render_js
      adapters[templateId] = (root, props, api, widgetId) =>
        adapters.html(root, { render_js: renderJs, props }, api, widgetId);
    } else if (adapters[baseAdapter]) {
      adapters[templateId] = adapters[baseAdapter];
    } else {
      console.warn('[widget] template_register with unknown base adapter:', baseAdapter);
      return;
    }
    templateSpecs.set(templateId, {
      name: name || templateId,
      adapter: baseAdapter || 'html',
      schema: schema || {},
      render_js: renderJs || null,
    });
    if (controllerBody) renderControllerBody();
    for (const id of specs.keys()) mount(id);   // widgets that waited for it
  }

  // Iframe→parent action bridge
  window.addEventListener('message', (e) => {
    const d = e.data;
    if (!d || !d.__isaa || !d.widgetId) return;
    if (d.kind === 'height') fitHeight(d.widgetId, Number(d.value));
    else if (d.kind === 'set_var') {
      const scope = d.scope === 'global' ? 'global' : 'agent';
      varCache[scope][d.key] = d.value;   // optimistic → suppresses self-echo reload
      if (window.ISAA.WS) window.ISAA.WS.send({ op: 'widget_action', widget_id: d.widgetId, action: 'set_var', payload: { scope, key: d.key, value: d.value } });
    } else {
      if (window.ISAA.WS) window.ISAA.WS.send({ op: 'widget_action', widget_id: d.widgetId, action: d.action, payload: d.payload });
    }
  });

  window.ISAA = window.ISAA || {};
  window.ISAA.Widgets = { handleFrame, createWidget, closeWidget, updateWidget, exitWidgetMode, toggleMode, restoreMode, isOpen };

  loadChat();   // widgets the user opened before any chat

  const _tg = document.getElementById('widget-toggle');
  if (_tg) _tg.addEventListener('click', toggleMode);
})();
