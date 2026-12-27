// Gemeinsam fuer Web-UI und Dashboard. Text kommt nur als textContent in die Seite, nie als HTML.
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
const pct = v => v == null ? "—" : v.toLocaleString("de-DE", {minimumFractionDigits: 1, maximumFractionDigits: 1}) + " %";
const int = v => v ? v.toLocaleString("de-DE") : "—";
const usd = v => v == null ? "—" : "$" + v.toLocaleString("de-DE", {minimumFractionDigits: 2, maximumFractionDigits: 4});
const secs = v => v == null ? "—" : v < 90 ? v.toFixed(1).replace(".", ",") + " s" : Math.round(v / 60) + " min";
const mark = (cls, icon, text) => h("span", {class: "st " + cls}, h("b", {"aria-hidden": "true"}, icon), " " + text);
const bar = v => h("div", {class: "bar", title: pct(v)}, h("i", {style: `width:${Math.max(0, Math.min(100, v || 0))}%`}));

// Blind bewerten. onVerdict(token, true|false|null) darf ein Promise liefern.
// onJudge(tokens): nur mit Server. Setzt den Judge auf die offenen Antworten der Frage an.
function reviewCards(items, onVerdict, onJudge, busy) {
  return items.map(it => {
    const open = it.answers.filter(a => a.verdict == null).length, skipped = it.answers.filter(a => a.open).map(a => a.token);
    return h("section", {class: "card", "data-review": it.task_id},
      h("h3", {}, it.question || "Entspricht die Antwort der Musterlösung?"),
      h("p", {class: "muted small"}, `Aufgabe ${it.task_id} · ${it.answers.length} Antworten, ${open} noch zu bewerten`),
      onJudge && skipped.length > 0 && h("button", {type: "button", disabled: busy, onclick: () => onJudge(skipped)}, "Judge fragen"),
      h("details", {open: true}, h("summary", {}, "Aufgabe"), h("pre", {}, it.prompt)),
      it.ground_truth && h("details", {}, h("summary", {}, "Musterlösung"), h("pre", {}, it.ground_truth)),
      h("div", {class: "answers"}, it.answers.map((a, i) => {
        const btn = (label, val) => h("button", {type: "button", "aria-pressed": String(a.verdict === val),
          onclick: () => onVerdict(a.token, a.verdict === val ? null : val)}, label);
        return h("div", {class: "answer", "data-answer": a.token},
          h("h3", {}, "Antwort " + String.fromCharCode(65 + i % 26) + (i > 25 ? Math.floor(i / 26) : "")),
          h("pre", {}, a.response), h("div", {class: "row"}, btn("Bestanden", true), btn("Nicht bestanden", false)));
      })));
  });
}
