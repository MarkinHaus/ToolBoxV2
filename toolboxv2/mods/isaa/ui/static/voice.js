/**
 * ISAA Voice — talk to the agent of the open chat (Omni).
 *
 * The microphone goes up as `omni_audio`, speech comes back the same way. What was said is
 * part of the chat (`voice` frames); jobs show up as normal runs. The session lives on the
 * server and ends with the connection.
 */
(function () {
  'use strict';

  const WS = window.ISAA.WS;
  const Store = window.ISAA.Store;
  const WORKLET = new URL('mic-worklet.js', document.currentScript.src).href;
  const PHASES = {
    kontext: 'Liest den Chat …', hoert: 'Hört zu', spricht: 'Du sprichst', denkt: 'Denkt nach',
    tool: 'Arbeitet', antwortet: 'Antwortet', fasst: 'Fasst zusammen …', fehler: 'Verbindung verloren', aus: '',
  };
  const $ = (id) => document.getElementById(id);

  let state = 'off';        // off | starting | on | ending
  let preparing = false;
  let mic = null;           // MediaStream
  let audio = null;         // AudioContext
  let playing = new Set();
  let playAt = 0;
  let decoding = Promise.resolve();
  let round = 0;            // invalidates sound that is still being decoded

  function show(phase, text) {
    $('omni-bar').hidden = false;
    $('omni-bar').dataset.phase = phase;
    $('omni-phase').textContent = phase in PHASES ? PHASES[phase] : phase;
    $('omni-text').textContent = text || '';
  }

  function setState(next) {
    state = next;
    const live = state !== 'off';
    $('btn-omni').setAttribute('aria-pressed', String(live));
    $('omni-mode').disabled = live;
    $('omni-interrupt').hidden = state !== 'on';
    $('omni-go').textContent = live ? 'Beenden' : 'Starten';
    $('omni-go').disabled = state === 'ending';
  }

  function flush() {
    round += 1;
    playing.forEach((s) => { try { s.stop(); } catch (_) { /* not started */ } });
    playing.clear();
    playAt = 0;
  }

  function play(b64) {
    const mine = round;
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    decoding = decoding.then(async () => {
      if (!audio || mine !== round) return;
      const buf = await audio.decodeAudioData(bytes.buffer);
      if (!audio || mine !== round) return;
      const src = audio.createBufferSource();
      src.buffer = buf;
      src.connect(audio.destination);
      playAt = Math.max(playAt, audio.currentTime + 0.05);
      src.start(playAt);
      playAt += buf.duration;
      playing.add(src);
      src.onended = () => playing.delete(src);
    }).catch((e) => console.error('[voice] play', e));
  }

  async function openMic() {
    if (!navigator.mediaDevices) throw new Error('Das Mikrofon geht nur über localhost oder https');
    mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    audio = new AudioContext();
    await audio.audioWorklet.addModule(WORKLET);
    const node = new AudioWorkletNode(audio, 'isaa-mic', { numberOfOutputs: 0 });
    node.port.onmessage = (e) => {
      if (state !== 'on') return;
      let bin = '';
      for (const b of new Uint8Array(e.data)) bin += String.fromCharCode(b);
      WS.send({ op: 'omni_audio', data: btoa(bin) });
    };
    audio.createMediaStreamSource(mic).connect(node);
  }

  function closeMic() {
    flush();
    if (mic) mic.getTracks().forEach((t) => t.stop());
    if (audio) audio.close();
    mic = audio = null;
  }

  async function modes() {
    const r = await fetch('/api/omni', { credentials: 'same-origin' });
    if (!r.ok) throw new Error(`Sprachwege nicht lesbar (${r.status})`);
    const d = await r.json();
    const sel = $('omni-mode');
    const chosen = sel.value || d.mode;
    sel.replaceChildren(...d.modes.map((m) => {
      const o = new Option(m.missing ? `${m.label} – ${m.missing}` : m.label, m.id, false, m.id === chosen);
      o.dataset.missing = m.missing;
      return o;
    }));
    return sel.selectedOptions[0];
  }

  async function start() {
    if (preparing) return;
    preparing = true;
    try {
      const mode = await modes();
      if (mode.dataset.missing) throw new Error(`${mode.dataset.missing} – wähle einen anderen Sprachweg`);
      if (!Store.activeChatId) await window.ISAA.App.newChat();
      setState('starting');
      show('Mikrofon freigeben …');
      await openMic();
      if (state !== 'starting') { closeMic(); return; }   // ended meanwhile
      show('kontext');
      WS.sendWhenReady({ op: 'omni_start', mode: mode.value });
    } catch (e) {
      closeMic();
      setState('off');
      show(e.name === 'NotAllowedError' ? 'Das Mikrofon ist nicht freigegeben' : e.message);
    } finally {
      preparing = false;
    }
  }

  function stop() {
    closeMic();
    if (state === 'starting' || state === 'on') {
      setState('ending');
      if (!WS.send({ op: 'omni_stop' })) reset();
    }
  }

  /** The connection is gone or another chat is open: the server ended the session. */
  function reset() {
    if (state === 'off') return;
    closeMic();
    setState('off');
    $('omni-bar').hidden = true;
  }

  function frame(f) {
    if (f.type === 'omni_audio') { play(f.data); return; }
    if (f.type === 'omni_flush') { flush(); return; }
    if (f.error) {
      closeMic();
      setState('off');
      show(f.error);
      return;
    }
    if (!f.active && f.phase === 'aus') {
      closeMic();
      setState('off');
      $('omni-bar').hidden = true;
      return;
    }
    if (state === 'starting' && f.active && f.phase === 'hoert') setState('on');
    if (f.phase === 'spricht') flush();
    const jobs = f.jobs ? `${f.jobs} ${f.jobs === 1 ? 'Auftrag läuft' : 'Aufträge laufen'}` : '';
    show(f.phase, [f.tool, f.text, jobs].filter(Boolean).join(' · '));
  }

  function bind() {
    $('btn-omni').addEventListener('click', () => (state === 'off' ? start() : stop()));
    $('omni-go').addEventListener('click', () => (state === 'off' ? start() : stop()));
    $('omni-interrupt').addEventListener('click', () => { flush(); WS.send({ op: 'omni_interrupt' }); });
    setState('off');
  }

  window.ISAA.Voice = { bind, frame, reset };
})();
