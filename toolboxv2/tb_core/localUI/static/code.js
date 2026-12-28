// Quelltext lesen und schreiben: Farben und Zeilennummern liegen hinter einem normalen Textfeld.
import { h } from './core.js';
import { T } from './text.js';

const TOKEN = /(#[^\n]*)|([rbfuRBFU]{0,2}(?:"""[\s\S]*?(?:"""|(?![\s\S]))|'''[\s\S]*?(?:'''|(?![\s\S]))|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|(^[ \t]*@[\w.]+)|\b(def|class)([ \t]+)(\w+)|\b(False|None|True|and|as|assert|async|await|break|continue|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield)\b|\b(\d[\w.]*)/gm;
const BIG = 300000;  // darüber ohne Farben, damit Tippen flott bleibt

function colour(text) {
  if (text.length > BIG) return [text];
  const out = [];
  let at = 0;
  for (const m of text.matchAll(TOKEN)) {
    out.push(text.slice(at, m.index));
    if (m[4]) out.push(h('i', { className: 'kw' }, m[4]), m[5], h('i', { className: 'def' }, m[6]));
    else out.push(h('i', { className: m[1] ? 'rem' : m[2] ? 'str' : m[3] ? 'def' : m[7] ? 'kw' : 'num' }, m[0]));
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out;
}

/** {el, value, mark(von, bis), focus}. mark hebt Zeilen hervor und rollt hin. */
export function codeView(text, { editable = false, label = T`Quelltext`, oninput = () => {} } = {}) {
  const back = h('pre', { 'aria-hidden': 'true' }), nums = h('div', { className: 'nums', 'aria-hidden': 'true' }), at = h('div', { className: 'at', hidden: true });
  const area = h('textarea', { value: text, readOnly: !editable, spellcheck: false, 'aria-label': label, wrap: 'off', autocomplete: 'off' });
  let lines = 0, later;
  const paint = () => {
    const n = area.value.split('\n').length;
    if (n !== lines) nums.textContent = Array.from({ length: lines = n }, (_, i) => i + 1).join('\n');
    back.replaceChildren(...colour(area.value), '\n');
  };
  area.addEventListener('input', () => { cancelAnimationFrame(later); later = requestAnimationFrame(paint); oninput() });
  area.addEventListener('keydown', e => {
    if (!editable || e.key !== 'Tab' || e.shiftKey || e.altKey || e.ctrlKey) return;
    e.preventDefault();  // Umschalt+Tab verlässt das Feld weiterhin
    area.setRangeText('    ', area.selectionStart, area.selectionEnd, 'end');
    area.dispatchEvent(new Event('input'));
  });
  const el = h('div', { className: `code${editable ? ' edit' : ''}` }, nums, h('div', { className: 'sheet' }, at, back, area));
  paint();
  return { el, get value() { return area.value }, focus: () => area.focus(), mark(from, to = from) {
    at.hidden = false;
    at.style.setProperty('--from', from - 1);
    at.style.setProperty('--count', to - from + 1);
    requestAnimationFrame(() => { el.scrollTop = at.offsetTop - Math.max(21, (el.clientHeight - at.offsetHeight) / 2) });
  } };
}
