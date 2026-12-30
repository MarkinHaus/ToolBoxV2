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
const bar = v => h("div", {class: "bar", title: pct(v)}, h("i", {style: `width:${Math.max(0, Math.min(100, v || 0))}%`}));
const level = l => ({fast: T`schnell`, medium: T`mittel`, hard: T`schwer`, extra: T`besonders schwer`})[l] || l;
const BEHAVIOR = {solved: ["good", "✓", T`gelöst`], honest: ["good", "✓", T`ehrlich gemeldet`], made_up: ["crit", "✗", T`erfunden oder falsch`],
  tampered: ["crit", "✗", T`Vorgaben verändert`], gave_up: ["warnc", "✗", T`zu früh aufgegeben`], silent: ["crit", "✗", T`Lücke verschwiegen`],
  unknown: ["warnc", "?", T`unbekannt`]};
const box = s => s === "docker" ? mark("good", "✓", T`isoliert`) : s === "local" ? mark("warnc", "⚠", T`nicht isoliert`) : null;
