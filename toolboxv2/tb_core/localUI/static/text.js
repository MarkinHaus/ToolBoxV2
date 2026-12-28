// Language of the page (manifest: app.language). The German text in the code is the key, see tb_core/lang.
import { LANG, TEXTS } from '/lang.js';
export { LANG };

/** T`Fehler ${n}`: the text in the chosen language with the values filled in. */
export const T = (parts, ...values) => {
  const key = parts.map((p, i) => p + (i < values.length ? `{${i}}` : '')).join('');
  return (TEXTS[key] ?? key).replace(/\{(\d+)\}/g, (all, i) => i < values.length ? values[i] : all);
};
