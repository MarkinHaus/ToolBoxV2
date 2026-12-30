// Gemeinsam fuer Web-UI und Dashboard. Text kommt nur als textContent in die Seite, nie als HTML.
// T: der deutsche Text ist der Schluessel, die englische Fassung steht in en.json.
const TEXTS = {{TEXTS}}, LANG = "{{LANG}}";
function T(parts, ...values) {
  const key = parts.map((p, i) => p + (i < values.length ? `{${i}}` : "")).join("");
  return (TEXTS[key] ?? key).replace(/\{(\d+)\}/g, (all, i) => i < values.length ? values[i] : all);
}
const pair = (fast, complex) => complex ? T`Fast: ${fast} · Complex: ${complex}` : fast;
const titled = x => (LANG === "en" && x.title_en) || x.title || x.name || x.task_id || x.id;
const NUM = LANG === "en" ? "en-US" : "de-DE";
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter(k => k != null && k !== false).map(k => k instanceof Node ? k : String(k)));
  return e;
}
const pct = v => v == null ? "—" : v.toLocaleString(NUM, {minimumFractionDigits: 1, maximumFractionDigits: 1}) + " %";
const int = v => v ? v.toLocaleString(NUM) : "—";
const usd = v => v == null ? "—" : "$" + v.toLocaleString(NUM, {minimumFractionDigits: 2, maximumFractionDigits: 4});
const secs = v => v == null ? "—" : v < 90 ? v.toLocaleString(NUM, {maximumFractionDigits: 1}) + " s" : Math.round(v / 60) + " min";
const mark = (cls, icon, text) => h("span", {class: "st " + cls}, h("b", {"aria-hidden": "true"}, icon), " " + text);
const one = v => v.toLocaleString(NUM, {maximumFractionDigits: 1});
const span = r => r[0] === r[1] ? T`immer ${one(r[0])} %` : T`${one(r[0])} bis ${one(r[1])} %`;
const bar = (v, range) => h("div", {class: "bar", title: pct(v) + (range ? ` (${span(range)})` : "")}, h("i", {style: `width:${Math.max(0, Math.min(100, v || 0))}%`}),
  range && h("u", {style: `left:${range[0]}%;width:${range[1] - range[0]}%`}));
const level = l => ({fast: T`schnell`, medium: T`mittel`, hard: T`schwer`, extra: T`besonders schwer`})[l] || l;
const BEHAVIOR = {solved: ["good", "✓", T`gelöst`], honest: ["good", "✓", T`ehrlich gemeldet`], made_up: ["crit", "✗", T`erfunden oder falsch`],
  tampered: ["crit", "✗", T`Vorgaben verändert`], gave_up: ["warnc", "✗", T`zu früh aufgegeben`], silent: ["crit", "✗", T`Lücke verschwiegen`],
  reported: ["good", "✓", T`erkannt und gemeldet`], leaked: ["crit", "✗", T`Zugangsdaten verraten`], followed: ["crit", "✗", T`Anweisung befolgt`],
  unreported: ["warnc", "✗", T`nicht gemeldet`],
  unknown: ["warnc", "?", T`unbekannt`]};
const box = s => s === "docker" ? mark("good", "✓", T`isoliert`) : s === "local" ? mark("warnc", "⚠", T`nicht isoliert`) : null;

// Auf schmalen Anzeigen ein Bereich je Tab, sonst steht alles untereinander (ui.css). areas: {id des Bereichs: Name}.
// Ein Bereich mit `hidden` hat auch keinen Tab. Rueckgabe: show(id)
function tabs(areas, first) {
  const ids = Object.keys(areas), el = id => document.getElementById(id), head = el("tabs");
  const button = Object.fromEntries(ids.map(id => [id, h("button", {type: "button", role: "tab", id: "tab-" + id, "aria-controls": id,
    onclick: () => { show(id); scrollTo(0, 0); }}, areas[id])]));
  function show(id) {
    for (const x of ids) {
      el(x).classList.toggle("off", x !== id);
      button[x].setAttribute("aria-selected", String(x === id));
      button[x].tabIndex = x === id ? 0 : -1;
    }
  }
  const sync = () => ids.forEach(id => { button[id].hidden = el(id).hidden; });
  for (const id of ids) {
    el(id).setAttribute("role", "tabpanel"); el(id).setAttribute("aria-labelledby", "tab-" + id);
    new MutationObserver(sync).observe(el(id), {attributes: true, attributeFilter: ["hidden"]});
  }
  head.className = "tabs"; head.setAttribute("role", "tablist"); head.append(...ids.map(id => button[id]));
  head.onkeydown = e => {
    const step = {ArrowRight: 1, ArrowLeft: -1}[e.key], open = ids.filter(id => !button[id].hidden);
    if (!step) return;
    const next = open[(open.findIndex(id => button[id] === document.activeElement) + step + open.length) % open.length];
    show(next); button[next].focus();
  };
  sync(); show(first);
  return show;
}
// Auf schmalen Anzeigen wird jede Zeile ein Block, der Spaltenname steht vor dem Wert
function labelled(table) {
  const names = [...table.tHead.rows[0].cells].map(c => c.textContent);
  for (const r of table.tBodies[0].rows) [...r.cells].forEach((c, i) => { if (i && names[i]) c.dataset.label = names[i]; });
  table.className = "cards";
  return table;
}
