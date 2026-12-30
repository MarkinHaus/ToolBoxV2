/**
 * ISAA App — main controller.
 *
 * Views: 'welcome' (no active chat) | 'chat' (active chat).
 */
(function () {
  'use strict';

  const Store = window.ISAA.Store;
  const WS = window.ISAA.WS;
  const Chat = window.ISAA.Chat;

  window.ISAA.texts({
    'Hinweis an den laufenden Agenten…': 'Hint for the running agent…',
    'Startet': 'Starting',
    'Denkt nach': 'Thinking',
    'Schreibt': 'Writing',
    'Tool: {0}': 'Tool: {0}',
    'Speichert': 'Saving',
    'Läuft': 'Running',
    'Schritt {0}/{1}': 'Step {0}/{1}',
    'Kontext-Füllstand': 'Context used',
    'Kontext': 'Context',
    'Cache {0} %': 'Cache {0}%',
    'Prompt-Cache: {0} % der Eingabe dieses Laufs kamen aus dem Cache des Anbieters, beim letzten Aufruf {1} %.':
      'Prompt cache: {0}% of this run’s input came from the provider’s cache, {1}% in the last call.',
    'Laufzeit': 'Running time',
    'pausiert nach diesem Schritt': 'pauses after this step',
    'Hinweis wartet auf den nächsten Schritt': 'Hint waits for the next step',
    'Pausiert bei Schritt {0}': 'Paused at step {0}',
    'Schrittlimit erreicht ({0})': 'Step limit reached ({0})',
    'Nach einem Fehler bei Schritt {0} angehalten': 'Stopped by an error at step {0}',
    '{0} konnte nicht hochgeladen werden.': '{0} could not be uploaded.',
    'Weiter': 'Continue',
    'Fortsetzen nicht möglich: kein pausierter Lauf vorhanden.': 'Cannot continue: there is no paused run.',
    'Meldung des Servers: {0}': 'Server notice: {0}',
    'Zurückgesetzt.': 'Rolled back.',
    'Dateiänderungen zurückgenommen: {0}': 'File changes undone: {0}',
    'Dateien konnten nicht zurückgenommen werden, weil der Server neu gestartet wurde':
      'Files could not be restored because the server was restarted',
    'Nicht zurückgenommen: {0}': 'Not undone: {0}',
    'Das Gedächtnis des Agenten ist wieder auf diesem Stand.': 'The agent’s memory is back to this point.',
    'Das Gedächtnis des Agenten wurde nicht zurückgesetzt.': 'The agent’s memory was not rolled back.',
    'Job': 'Job',
  });

  async function get(p) {
    const r = await fetch(p, { credentials: 'same-origin' });
    if (!r.ok) throw new Error(`${r.status} ${p}`);
    return r.json();
  }
  async function post(p, body) {
    const r = await fetch(p, {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {}),
    });
    if (!r.ok) throw new Error(`${r.status} ${p}`);
    return r.json();
  }

  // ============================================================================
  // RENDER SCHEDULING + SCROLL MANAGEMENT
  // ============================================================================

  // Coalesce frame bursts: many WS frames per tick → at most one DOM render
  // per animation frame. Keeps streaming smooth and the page interactive.
  let _renderQueued = false;
  function scheduleRender() {
    if (_renderQueued) return;
    _renderQueued = true;
    requestAnimationFrame(() => {
      _renderQueued = false;
      renderChat();
    });
  }

  // Guard so programmatic scrolls don't get misread as user intent.
  let _progScroll = false;
  function isViewAtBottom(view) {
    return view.scrollHeight - view.scrollTop - view.clientHeight < 40;
  }
  function scrollProgrammatic(view, fn) {
    _progScroll = true;
    fn();
    // scroll events dispatch after the frame → release the guard two frames later
    requestAnimationFrame(() => requestAnimationFrame(() => { _progScroll = false; }));
  }

  function updateScrollBadge() {
    const view = document.getElementById('view');
    let badge = document.getElementById('scroll-bottom-badge');
    if (!badge) {
      badge = document.createElement('button');
      badge.id = 'scroll-bottom-badge';
      badge.className = 'scroll-bottom-badge';
      badge.title = 'Nach unten';
      badge.setAttribute('aria-label', 'Nach unten scrollen');
      badge.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 5v14M5 12l7 7 7-7"/></svg>';
      badge.addEventListener('click', () => {
        Store.autoFollow = true;
        _progScroll = true;
        view.scrollTo({ top: view.scrollHeight, behavior: 'smooth' });
        // smooth scrolling emits events for a while → hold the guard, then re-check
        setTimeout(() => {
          _progScroll = false;
          Store.autoFollow = true;
          updateScrollBadge();
        }, 500);
        badge.hidden = true;
      });
      document.getElementById('main').appendChild(badge);
    }
    const inChat = document.querySelector('.isaa-body').dataset.view === 'chat';
    badge.hidden = !inChat || isViewAtBottom(view);
  }

  // ============================================================================
  // VIEW: WELCOME
  // ============================================================================

  async function renderWelcome() {
    const view = document.getElementById('view');
    document.querySelector('.isaa-body').dataset.view = 'welcome';
    syncRun();
    let data;
    try { data = await get('/api/welcome'); } catch (_) { data = { greeting: 'Willkommen', time_interval: '' }; }
    // Pre-create default agent state
    Store.agents = (data.agents || []).map(name => ({ name }));
    Store.defaultAgent = data.default_agent || 'self';
    if (document.querySelector('.isaa-body').dataset.view !== 'welcome') return;  // another view was opened meanwhile
    const logo = document.getElementById('tpl-logo').content.cloneNode(true);
    view.innerHTML = '';
    const wrap = document.createElement('div');
    wrap.className = 'welcome';
    wrap.appendChild(logo);
    wrap.insertAdjacentHTML('beforeend', `
      <div class="greeting">${escape(data.greeting || 'Willkommen')}</div>
      <div class="greeting-sub">${escape(data.time_interval || '')}</div>
    `);
    view.appendChild(wrap);
  }

  // ============================================================================
  // VIEW: CHAT
  // ============================================================================

  function renderChat() {
    if (window.ISAA.Widgets.isOpen()) {  // the user or a new widget opened them; only the button or another chat leaves
      syncRun();
      return;
    }
    const view = document.getElementById('view');
    document.querySelector('.isaa-body').dataset.view = 'chat';
    let container = view.querySelector('.chat-container');
    if (!container) {
      view.innerHTML = '<div class="chat-container"></div>';
      container = view.querySelector('.chat-container');
      Chat.bindEvents(container);
      // Track user intent: at bottom → follow the stream; scrolled up → hands off.
      view.addEventListener('scroll', () => {
        if (_progScroll || document.querySelector('.isaa-body').dataset.view !== 'chat') return;
        Store.autoFollow = isViewAtBottom(view);
        Store.setScroll(view.scrollTop);
        updateScrollBadge();
      }, { passive: true });
    }
    if (!Store.frames.length) {
      // Empty active chat — show a placeholder so user sees the chat is alive
      container.innerHTML = `
        <div style="text-align:center;padding-top:14vh;color:var(--text-muted, rgba(255,255,255,0.5))">
          <div style="font-family:var(--font-mono, monospace);font-size:var(--text-xs, 9px);text-transform:uppercase;letter-spacing:2px">
            ${escape(Store.chatMeta?.title || 'New chat')} · ${escape(Store.chatMeta?.agent || '?')}
          </div>
          <div style="margin-top:var(--space-3, 12px);font-size:var(--text-sm, 11px)">Frag los — der Agent hört zu.</div>
          <div id="ws-status" style="margin-top:var(--space-5, 24px);font-family:var(--font-mono, monospace);font-size:var(--text-xs, 9px);opacity:0.5"></div>
        </div>
      `;
    } else {
      Chat.render(container);
      if (Store.pendingScrollRestore) {
        // One-time restore when a chat is (re)opened: saved position, else bottom.
        Store.pendingScrollRestore = false;
        const saved = Store.getScroll();
        scrollProgrammatic(view, () => {
          view.scrollTop = saved > 0 ? saved : view.scrollHeight;
        });
        Store.autoFollow = isViewAtBottom(view);
      } else if (Store.autoFollow) {
        // Pinned to bottom → keep following the stream.
        scrollProgrammatic(view, () => { view.scrollTop = view.scrollHeight; });
      }
      // else: the user scrolled up — never touch their position mid-stream.
      updateScrollBadge();
    }
    syncRun();
  }

  // ============================================================================
  // RUN CONTROL: input buttons, run bar, live poll
  // ============================================================================

  let _idleInput = null;    // placeholder and tooltip of the input when nothing runs
  let _resumeSent = false;

  function syncRun() {
    const running = Store.isRunning;
    const ta = document.getElementById('prompt');
    const sendBtn = document.getElementById('btn-send');
    const pauseBtn = document.getElementById('btn-pause');
    if (!_idleInput) _idleInput = { placeholder: ta.placeholder, title: sendBtn.title };
    document.getElementById('btn-cancel').hidden = !running;
    pauseBtn.hidden = !running;
    pauseBtn.disabled = Store.pausing;
    ta.placeholder = running ? T`Hinweis an den laufenden Agenten…` : _idleInput.placeholder;
    sendBtn.title = running ? T`Hinweis an den laufenden Agenten senden` : _idleInput.title;
    document.body.classList.toggle('is-running', running);
    renderRunBar();
  }

  function setText(el, text) {
    if (el.textContent !== text) el.textContent = text;
  }

  function buildRunBar(bar) {
    bar.innerHTML = `
      <div class="rb-run">
        <span class="rb-dot"></span>
        <span class="rb-phase" role="status"></span>
        <button type="button" class="rb-thought" aria-expanded="false"></button>
        <span class="rb-meta">
          <span class="rb-step"></span>
          <span class="rb-ctx" title="${escape(T`Kontext-Füllstand`)}"><span class="rb-ctx-name">${escape(T`Kontext`)}</span><span class="rb-ctx-bar"><i></i></span><span class="rb-ctx-pct"></span></span>
          <span class="rb-cache" hidden></span>
          <span class="rb-time" title="${escape(T`Laufzeit`)}"></span>
        </span>
      </div>
      <div class="rb-notes"><span class="rb-pausing">${escape(T`pausiert nach diesem Schritt`)}</span><span class="rb-waiting">${escape(T`Hinweis wartet auf den nächsten Schritt`)}</span></div>
      <div class="rb-stopped"><span class="rb-reason"></span><button type="button" class="btn-primary rb-resume">${escape(T`Weiter`)}</button></div>
    `;
    const thought = bar.querySelector('.rb-thought');
    thought.addEventListener('click', () => {
      thought.setAttribute('aria-expanded', thought.getAttribute('aria-expanded') === 'true' ? 'false' : 'true');
    });
    bar.querySelector('.rb-resume').addEventListener('click', resume);
  }

  function phaseText(live) {
    const words = { start: T`Startet`, thinking: T`Denkt nach`, writing: T`Schreibt`, saving: T`Speichert` };
    if (live && live.phase === 'tool') return T`Tool: ${live.tool || '?'}`;
    return (live && words[live.phase]) || T`Läuft`;
  }

  function duration(startedAt) {
    if (typeof startedAt !== 'number') return '';
    const s = Math.max(0, Math.round(Date.now() / 1000 - startedAt));
    const mm = Math.floor(s / 60) % 60;
    const ss = String(s % 60).padStart(2, '0');
    return s < 3600 ? `${mm}:${ss}` : `${Math.floor(s / 3600)}:${String(mm).padStart(2, '0')}:${ss}`;
  }

  /** The live data, unless a run started or ended after it was asked for. */
  function currentLive() {
    return Store.liveEpoch === Store.runEpoch ? Store.live : null;
  }

  function renderRunBar() {
    const bar = document.getElementById('run-bar');
    const data = currentLive();
    const resumable = !Store.isRunning && data && data.resumable;
    if (!Store.activeChatId || (!Store.isRunning && !resumable)) {
      bar.hidden = true;
      return;
    }
    if (!bar.firstElementChild) buildRunBar(bar);
    bar.hidden = false;
    bar.dataset.state = Store.isRunning ? 'running' : 'stopped';
    const q = (sel) => bar.querySelector(sel);
    q('.rb-run').hidden = !Store.isRunning;
    q('.rb-stopped').hidden = !resumable;

    const live = (Store.isRunning && data && data.live) || null;
    setText(q('.rb-phase'), phaseText(live));
    const thought = q('.rb-thought');
    const text = (live && (live.thought || live.status_msg)) || '';
    setText(thought, text);
    if (thought.title !== text) thought.title = text;
    thought.hidden = !text;
    const hasStep = !!live && live.iteration != null && !!live.max_iterations;
    setText(q('.rb-step'), hasStep ? T`Schritt ${live.iteration}/${live.max_iterations}` : '');
    const pct = live && typeof live.context_pct === 'number' ? live.context_pct : null;
    q('.rb-ctx').hidden = pct === null;
    if (pct !== null) {
      q('.rb-ctx-bar i').style.width = Math.max(0, Math.min(100, pct)) + '%';
      q('.rb-ctx').dataset.full = pct >= 80 ? 'true' : 'false';
      setText(q('.rb-ctx-pct'), `${pct > 0 && pct < 10 ? Math.round(pct * 10) / 10 : Math.round(pct)} %`);
    }
    const cache = q('.rb-cache');
    const hits = live && typeof live.cache_pct === 'number' ? live.cache_pct : null;
    cache.hidden = hits === null;
    if (hits !== null) {
      setText(cache, T`Cache ${hits} %`);
      const about = T`Prompt-Cache: ${hits} % der Eingabe dieses Laufs kamen aus dem Cache des Anbieters, beim letzten Aufruf ${live.cache_last_pct} %.`;
      if (cache.title !== about) cache.title = about;
    }
    setText(q('.rb-time'), live ? duration(live.started_at) : '');

    const pausing = Store.isRunning && (Store.pausing || !!(live && live.pausing));
    const waiting = !!(live && live.steering_waiting);
    q('.rb-pausing').hidden = !pausing;
    q('.rb-waiting').hidden = !waiting;
    q('.rb-notes').hidden = !pausing && !waiting;

    if (resumable) {
      const max = data.resumable.iteration;
      setText(q('.rb-reason'), data.resumable.reason === 'max_iterations'
        ? T`Schrittlimit erreicht (${max})` : data.resumable.reason === 'error'
          ? T`Nach einem Fehler bei Schritt ${max} angehalten` : T`Pausiert bei Schritt ${max}`);
      q('.rb-resume').disabled = _resumeSent;
    }
  }

  function tickRunTime() {
    const el = document.querySelector('#run-bar .rb-time');
    const data = currentLive();
    if (el && Store.isRunning && data && data.live) setText(el, duration(data.live.started_at));
  }

  function pause() {
    if (!WS.send({ op: 'pause' })) return;
    Store.pausing = true;
    syncRun();
    refreshLive();
  }

  function resume() {
    _resumeSent = true;
    WS.sendWhenReady({ op: 'resume' });
    renderRunBar();
    refreshLive();
  }

  let _liveTimer = null;
  let _liveBusy = false;
  let _liveAgain = false;
  let _liveLoad = false;

  /** Ask /live now (load=true: build the agent for it). Never two requests at once. */
  async function refreshLive(load) {
    _liveLoad = _liveLoad || !!load;
    clearTimeout(_liveTimer);
    if (_liveBusy) { _liveAgain = true; return; }
    const chatId = Store.activeChatId;
    if (!chatId || document.hidden) return;
    const epoch = Store.runEpoch;
    const withLoad = _liveLoad;
    _liveLoad = false;
    _liveBusy = true;
    try {
      const r = await fetch(`/api/chats/${encodeURIComponent(chatId)}/live?load=${withLoad ? 1 : 0}`,
        { credentials: 'same-origin', signal: AbortSignal.timeout(60000) });
      if (!r.ok) throw new Error(`${r.status} live`);
      const data = await r.json();
      if (chatId === Store.activeChatId) applyLive(data, epoch);
    } catch (e) {
      console.warn('[live]', e);
    } finally {
      _liveBusy = false;
    }
    if (_liveAgain) {
      _liveAgain = false;
      refreshLive();
      return;
    }
    const busy = Store.isRunning || (Store.live && (Store.live.running
      || (Store.live.sub_agents || []).some(s => s.status === 'running' || s.status === 'pending')));
    clearTimeout(_liveTimer);
    _liveTimer = setTimeout(refreshLive, busy ? 1500 : 5000);
  }

  function applyLive(data, epoch) {
    Store.live = data;
    if (epoch === Store.runEpoch) {
      Store.liveEpoch = epoch;
      _resumeSent = false;
      let running = !!data.running;
      // A message just sent counts as running until the server has answered it.
      if (!running && Store.frames.some(f => f._optimistic && Date.now() - f._at < 15000)) running = true;
      // After the terminal frame the server may still be saving: that does not revive the run.
      const phase = data.live && data.live.phase;
      if (running && Store.ended && (!phase || phase === 'saving')) running = Store.isRunning;
      if (data.live && data.live.pausing) Store.pausing = true;
      if (!running) Store.pausing = false;
      if (running !== Store.isRunning) {
        Store.isRunning = running;
        const view = document.querySelector('.isaa-body').dataset.view;
        if (view === 'chat' || (view === 'welcome' && running)) renderChat();
      }
    }
    syncRun();
    Store.emit('live', data);
  }

  function noticeText(code) {
    return code === 'not_resumable'
      ? T`Fortsetzen nicht möglich: kein pausierter Lauf vorhanden.`
      : T`Meldung des Servers: ${code}`;
  }

  function rollbackToast(f) {
    const parts = [T`Zurückgesetzt.`];
    const failed = (f.files_failed || []).map(x => (typeof x === 'string' ? x : x.path));
    if (f.files_reverted === null) parts.push(T`Dateien konnten nicht zurückgenommen werden, weil der Server neu gestartet wurde`);
    else if (f.files_reverted !== undefined) parts.push(T`Dateiänderungen zurückgenommen: ${f.files_reverted}`);
    if (failed.length) parts.push(T`Nicht zurückgenommen: ${failed.join(', ')}`);
    if (f.memory === true) parts.push(T`Das Gedächtnis des Agenten ist wieder auf diesem Stand.`);
    if (f.memory === false) parts.push(T`Das Gedächtnis des Agenten wurde nicht zurückgesetzt.`);
    const bad = f.files_reverted === null || failed.length || f.memory === false;
    window.ISAA.UI.toast(parts.join(' '), bad ? 'warning' : 'success', bad ? 12000 : 6000);
  }

  function setWsStatus(text, color) {
    const el = document.getElementById('ws-status');
    if (!el) return;
    el.textContent = text;
    if (color) el.style.color = color;
  }

  // ============================================================================
  // CHAT MGMT
  // ============================================================================

  async function newChat() {
    const data = await post('/api/chats', { agent: Store.defaultAgent || 'self' });
    Store.setActiveChat(data.chat_id);
    await openChat(data.chat_id);
  }

  let _opening = 0;
  async function openChat(chatId) {
    const turn = ++_opening;
    let meta;
    try { meta = await get(`/api/chats/${chatId}`); }
    catch (e) { console.error('openChat failed', e); return; }
    if (turn !== _opening) return;  // another chat was opened meanwhile
    window.ISAA.Voice.reset();
    Store.setActiveChat(chatId);
    Store.chatMeta = {
      chat_id: meta.chat_id, title: meta.title, agent: meta.agent,
      session_id: meta.session_id, run_id: meta.run_id, ui: meta.ui,
    };
    Store.resetFrames(meta.messages || []);
    Store.isRunning = !!meta.is_running;

    // Mount WS to this chat
    WS.close();
    WS.setHandlers({
      open: () => { console.log('[ws] open chat=', chatId); setWsStatus('● connected', 'var(--success)'); },
      close: () => { window.ISAA.Voice.reset(); console.log('[ws] close chat=', chatId); setWsStatus('○ disconnected, reconnecting…', 'var(--warning)'); },
      frame: (f) => {
        if (Store.isSubFrame(f)) { Store.noteSeq(f); return; }
        // ---- System frames from the worker layer: handle, do NOT log to chat ----
        if (f.type === 'connected') {
          console.log('[ws] connected conn_id=', f.conn_id);
          setWsStatus('● connected', 'var(--success)');
          return;
        }
        if (f.type === 'sys.topology') {
          if (window.ISAA.UI) window.ISAA.UI.updateWorkerStatus(f.data || {});
          return;
        }
        if (f.type === 'pong') return;
        if (f.type === 'resync_done') {
          if (Store.isRunning !== !!f.is_running && !Store.frames.some(x => x._optimistic)) {
            Store.isRunning = !!f.is_running;
            if (Store.frames.length) renderChat();
            else syncRun();
          }
          return;
        }
        if (f.type.startsWith('omni')) { window.ISAA.Voice.frame(f); return; }
        if (f.type === 'notification') {
          const d = f.data || {};
          if (window.ISAA.UI) window.ISAA.UI.toast(`${d.title ? d.title + ': ' : ''}${d.content || ''}`, d.level || 'info');
          return;
        }
        // ---- App frames ----
        if (f.type === 'rollback_done') {
          rollbackToast(f);
          get(`/api/chats/${chatId}`).then(m => {
            if (Store.activeChatId !== chatId) return;
            Store.resetFrames(m.messages || []);
            renderChat();
            refreshLive();
          });
          return;
        }
        if (f.type === 'pausing') {
          Store.pausing = true;
          syncRun();
          return;
        }
        if (f.type === 'notice') {
          _resumeSent = false;
          window.ISAA.UI.toast(noticeText(f.code), 'warning', 6000);
          renderRunBar();
          refreshLive();
          return;
        }
        if (f.type === 'error' && !f.seq) {
          // Auth/protocol errors are not chat content — surface as status + toast
          console.error('[ws] error frame:', f.message || f.error);
          const msg = f.message || f.error || 'error';
          setWsStatus('✕ ' + msg, 'var(--error)');
          if (f.code === 'ACCESS_DENIED' && window.ISAA.UI) {
            window.ISAA.UI.toast('WS Auth fehlgeschlagen: ' + msg, 'error', 6000);
          }
          return;
        }
        // Widget frames: route to Widgets module (task 18-23)
        if (window.ISAA.Widgets.handleFrame(f)) {
          if (f.seq) Store.pushFrame(f);
          return;
        }
        if (f.type === 'resumed') _resumeSent = false;
        Store.pushFrame(f);
        scheduleRender();
        if (['user_msg', 'steering', 'resumed', 'error', 'done', 'max_iterations', 'paused', 'cancelled'].includes(f.type)) {
          refreshLive();
        }
      },
    });
    WS.connect(chatId);

    // Fix 1: switch to chat view (and play the slide animation) only once the
    // chat actually has messages — a freshly created/empty chat stays on Welcome
    // until the first message is sent from the text input.
    const shown = await window.ISAA.Widgets.restoreMode();
    if (turn !== _opening) return;
    if (!shown) await showView();
    // A stopped run can only be offered for resume by a built agent.
    _resumeSent = false;
    refreshLive(!!Store.stoppedAt());
  }

  /** The view under the widgets: the chat, or Welcome while it is empty. */
  async function showView() {
    if (Store.frames.length || Store.isRunning) {
      Store.pendingScrollRestore = true;
      renderChat();
    } else {
      await renderWelcome();
    }
  }

  // ============================================================================
  // SEND
  // ============================================================================

  function send() {
    const ta = document.getElementById('prompt');
    const text = ta.value.trim();
    const atts = Store.attachments.slice();
    if (!text && !atts.length) return;
    ta.value = '';
    Store.clearDraft();
    Store.clearAttachments();
    renderAttachments();
    autoresize(ta);
    (async () => {
      if (!Store.activeChatId) await newChat();
      const attMapped = atts.map(a => ({ upload_id: a.upload_id, vfs_path: a.vfs_path, name: a.name }));
      const wireAtts = attMapped.map(a => ({ upload_id: a.upload_id, vfs_path: a.vfs_path }));
      if (Store.isRunning) {
        // A hint for the running agent: the server's `steering` frame shows it.
        // `steer` carries text only; `send` with attachments does the same during a run.
        WS.sendWhenReady(wireAtts.length ? { op: 'send', text, attachments: wireAtts } : { op: 'steer', text });
        refreshLive();
        return;
      }
      // Immediate feedback: optimistic user bubble + thinking state (Fix 3),
      // and switch to chat view → plays the welcome→chat animation (Fix 1).
      Store.isRunning = true;
      Store.autoFollow = true;  // sending is explicit intent to see the answer
      Store.pushFrame({ type: 'user_msg', text, attachments: attMapped, _optimistic: true, _at: Date.now() });
      renderChat();
      // Reliable delivery even if the socket is still connecting (first message).
      WS.sendWhenReady({ op: 'send', text, attachments: wireAtts });
    })();
  }
  function cancel() {
    WS.send({ op: 'cancel' });
  }

  // ============================================================================
  // ATTACHMENTS
  // ============================================================================

  function renderAttachments() {
    const host = document.getElementById('attachments');
    host.innerHTML = Store.attachments.map(a =>
      `<span class="attachment-chip" data-id="${escape(a.upload_id)}">📎 ${escape(a.name)} <button data-rm>✕</button></span>`
    ).join('');
    host.querySelectorAll('.attachment-chip').forEach(chip => {
      chip.querySelector('[data-rm]').addEventListener('click', (e) => {
        e.stopPropagation();
        Store.removeAttachment(chip.dataset.id);
      });
    });
  }

  async function uploadFile(file) {
    if (!Store.activeChatId) await newChat();
    const chatId = Store.activeChatId;
    const fd = new FormData();
    fd.append('session_id', chatId);
    fd.append('file', file);
    fd.append('path', '/uploads');
    let data;
    try {
      const r = await fetch('/api/vfs/upload', { method: 'POST', credentials: 'same-origin', body: fd });
      data = await r.json();
      if (!r.ok) throw new Error(data.error || r.status);
    } catch (e) {
      console.error('upload failed', e);
      window.ISAA.UI.toast(T`${file.name} konnte nicht hochgeladen werden.`, 'warning');
      return;
    }
    if (data.ok && data.upload_id && Store.activeChatId === chatId) {
      Store.addAttachment({ upload_id: data.upload_id, vfs_path: data.vfs_path, name: file.name });
    }
  }

  // ============================================================================
  // INPUT BAR
  // ============================================================================

  function autoresize(ta) {
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 200) + 'px';
  }

  function bindInput() {
    const ta = document.getElementById('prompt');
    const bubble = document.getElementById('bubble');
    const sendBtn = document.getElementById('btn-send');
    const cancelBtn = document.getElementById('btn-cancel');

    ta.addEventListener('input', () => {
      autoresize(ta);
      Store.setDraft(ta.value);
    });
    ta.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        send();
      }
    });
    sendBtn.addEventListener('click', send);
    cancelBtn.addEventListener('click', cancel);
    document.getElementById('btn-pause').addEventListener('click', pause);
    // The view keeps clear of the input area, however tall it is (run bar, long text).
    new ResizeObserver(([entry]) => {
      const main = document.getElementById('main');
      main.style.setProperty('--input-h', Math.ceil(entry.target.offsetHeight) + 'px');
      const view = document.getElementById('view');
      if (Store.autoFollow && document.querySelector('.isaa-body').dataset.view === 'chat') {
        scrollProgrammatic(view, () => { view.scrollTop = view.scrollHeight; });
      }
    }).observe(document.getElementById('input-bar'));

    // Restore draft
    ta.value = Store.getDraft();
    autoresize(ta);

    // Drag-drop on bubble
    bubble.addEventListener('dragover', (e) => { e.preventDefault(); bubble.classList.add('drag-over'); });
    bubble.addEventListener('dragleave', () => { bubble.classList.remove('drag-over'); });
    bubble.addEventListener('drop', async (e) => {
      e.preventDefault();
      bubble.classList.remove('drag-over');
      const files = Array.from(e.dataTransfer.files || []);
      for (const f of files) await uploadFile(f);
    });
  }

  // ============================================================================
  // STORE LISTENERS
  // ============================================================================

  function bindStore() {
    Store.on('attachments', renderAttachments);
    Store.on('step:toggled', () => {
      if (Store.activeChatId) renderChat();
    });
    Store.on('step:l2', () => {
      if (Store.activeChatId) renderChat();
    });
    // Auto-collapse sidebar when interacting with the main area
    const main = document.getElementById('main');
    if (main) {
      main.addEventListener('mousedown', () => {
        if (window.innerWidth <= 767) return;  // mobile uses overlay; don't auto-close
        if (Store.sidebarPanel) {
          window.ISAA.Sidebar.openPanel(null);
        }
      });
    }
  }

  // ============================================================================
  // INIT
  // ============================================================================

  function escape(s) {
    return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  }

  /** `#draft=<text>`: another app hands over a text. It waits in a new chat until it is sent. */
  async function takeDraft() {
    const m = /^#draft=(.*)$/s.exec(location.hash);
    if (!m) return false;
    history.replaceState(null, '', location.pathname + location.search);
    let text;
    try { text = decodeURIComponent(m[1]); } catch (_) { return false; }
    ++_opening;
    WS.close();
    window.ISAA.Voice.reset();
    Store.setActiveChat(null);
    await renderWelcome();
    const ta = document.getElementById('prompt');
    ta.value = text;
    autoresize(ta);
    ta.focus();
    return true;
  }

  async function init() {
    bindInput();
    bindStore();
    window.ISAA.Sidebar.bind();
    startFooterPoll();
    bindTheme();
    bindMobileKeyboard();
    window.ISAA.Voice.bind();
    window.addEventListener('hashchange', takeDraft);
    setInterval(tickRunTime, 1000);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) clearTimeout(_liveTimer);
      else refreshLive();
    });

    if (await takeDraft()) return;
    if (Store.activeChatId) {
      try {
        await openChat(Store.activeChatId);
      } catch (_) {
        Store.setActiveChat(null);
        await renderWelcome();
      }
    } else {
      await renderWelcome();
    }
  }

  // ============================================================================
  // MOBILE KEYBOARD HANDLING (task 28)
  // ============================================================================

  function bindMobileKeyboard() {
    // visualViewport: when keyboard appears on iOS/Android, adjust input bar
    if (!window.visualViewport) return;
    const inputBar = document.getElementById('input-bar');
    const update = () => {
      if (window.innerWidth > 767) return;  // desktop unaffected
      const vv = window.visualViewport;
      const keyboardOffset = window.innerHeight - vv.height - vv.offsetTop;
      if (keyboardOffset > 50) {
        // Keyboard is up — push input above it, hide mobile nav
        inputBar.style.bottom = `${keyboardOffset + 8}px`;
        document.getElementById('mobile-nav').style.transform = 'translateY(100%)';
      } else {
        inputBar.style.bottom = '';
        document.getElementById('mobile-nav').style.transform = '';
      }
    };
    window.visualViewport.addEventListener('resize', update);
    window.visualViewport.addEventListener('scroll', update);
  }

  // ============================================================================
  // RUNNING FOOTER POLL (task 15)
  // ============================================================================

  let _footerTimer = null;
  function startFooterPoll() {
    const poll = async () => {
      try {
        const items = await get('/api/running');
        renderFooter(items);
      } catch (_) { /* ignore */ }
    };
    poll();
    _footerTimer = setInterval(poll, 1500);
  }

  function renderFooter(items) {
    const el = document.getElementById('running-footer');
    if (!el) return;
    // The open chat shows its own run; the footer is for everything beyond that.
    if (!items.some(i => i.chat_id !== Store.activeChatId || i.kind !== 'chat')) {
      el.hidden = true;
      return;
    }
    el.hidden = false;
    el.innerHTML = items.map(i => {
      const job = i.kind === 'job';
      const name = i.name ? `${i.agent} · ${i.name}` : i.agent;
      const label = job ? `${T`Job`} · ${name}` : name;
      const started = typeof i.started_at === 'number';
      const sec = started ? Math.max(0, Math.round(Date.now() / 1000 - i.started_at)) : 0;
      const age = !started ? '' : sec < 60 ? ` · ${sec} s` : ` · ${Math.floor(sec / 60)} min`;
      const meta = `iter ${i.iteration || 0}${i.context_pct ? ' · ' + Math.round(i.context_pct) + '%' : ''}${age}`;
      const tooltip = i.last_thought ? `title="${escape(i.last_thought.slice(0, 400))}"` : '';
      const open = !job && i.chat_id && i.chat_id !== Store.activeChatId;
      const target = job ? 'data-jobs' : open ? `data-chat="${escape(i.chat_id)}"` : '';
      return `<${job || open ? 'button' : 'div'} class="rf-item" data-kind="${escape(i.kind)}" ${target} ${tooltip}>
        <span class="rf-dot"></span>
        <span class="rf-agent">${escape(label)}</span>
        <span>${escape(meta)}</span>
      </${job || open ? 'button' : 'div'}>`;
    }).join('');
    el.onclick = (e) => {
      const chat = e.target.closest('[data-chat]');
      if (chat) openChat(chat.dataset.chat);
      else if (e.target.closest('[data-jobs]')) window.dispatchEvent(new CustomEvent('isaa:show-jobs'));
    };
  }

  // ============================================================================
  // THEME TOGGLE (task 26)
  // ============================================================================

  function bindTheme() {
    // Restore saved
    const saved = localStorage.getItem('isaa.theme');
    if (saved === 'light' || saved === 'dark') {
      document.documentElement.dataset.theme = saved;
    }
    document.addEventListener('keydown', (e) => {
      // Ctrl/Cmd + J toggles theme
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'j') {
        e.preventDefault();
        const cur = document.documentElement.dataset.theme || 'dark';
        const next = cur === 'dark' ? 'light' : 'dark';
        document.documentElement.dataset.theme = next;
        localStorage.setItem('isaa.theme', next);
      }
      // Ctrl/Cmd + B toggles sidebar (close if open)
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        const cur = Store.sidebarPanel;
        window.ISAA.Sidebar.openPanel(cur ? null : 'chats');
      }
      // Ctrl/Cmd + K opens quick-switcher
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        openQuickSwitch();
      }
      // Escape closes quick-switcher
      if (e.key === 'Escape') {
        closeQuickSwitch();
      }
    });
  }

  // ============================================================================
  // QUICK SWITCHER (task 27)
  // ============================================================================

  async function openQuickSwitch() {
    let modal = document.getElementById('qs-modal');
    if (!modal) {
      modal = document.createElement('div');
      modal.id = 'qs-modal';
      modal.className = 'qs-modal-backdrop';
      modal.innerHTML = `
        <div class="qs-modal">
          <input id="qs-input" placeholder="Suche Chats… (Enter zum öffnen, Esc schließt)" autofocus>
          <ul id="qs-list"></ul>
        </div>
      `;
      document.body.appendChild(modal);
      modal.addEventListener('click', (e) => { if (e.target === modal) closeQuickSwitch(); });
    }
    let chats = [];
    try { chats = await get('/api/chats'); } catch (_) { chats = []; }
    const input = modal.querySelector('#qs-input');
    const list = modal.querySelector('#qs-list');
    let sel = 0;
    const render = (q = '') => {
      const filtered = chats.filter(c =>
        (c.title || '').toLowerCase().includes(q.toLowerCase()) ||
        (c.agent || '').toLowerCase().includes(q.toLowerCase())
      ).slice(0, 12);
      list.innerHTML = filtered.map((c, i) => `
        <li data-id="${escape(c.chat_id)}" data-sel="${i === sel ? 'true' : 'false'}">
          <span>${escape(c.title || 'Untitled')}</span>
          <span class="qs-meta">${escape(c.agent || '')}</span>
        </li>
      `).join('') || '<li style="opacity:0.5;cursor:default"><em>keine Treffer</em></li>';
      list.querySelectorAll('li[data-id]').forEach((li, i) => {
        li.addEventListener('click', () => { closeQuickSwitch(); window.ISAA.App.openChat(li.dataset.id); });
      });
      return filtered;
    };
    let filtered = render();
    input.value = '';
    input.focus();
    modal.dataset.open = 'true';
    input.onkeydown = (e) => {
      if (e.key === 'Enter') {
        const items = list.querySelectorAll('li[data-id]');
        if (items[sel]) { closeQuickSwitch(); window.ISAA.App.openChat(items[sel].dataset.id); }
      } else if (e.key === 'ArrowDown') {
        sel = Math.min(sel + 1, filtered.length - 1);
        filtered = render(input.value);
      } else if (e.key === 'ArrowUp') {
        sel = Math.max(sel - 1, 0);
        filtered = render(input.value);
      }
    };
    input.oninput = () => { sel = 0; filtered = render(input.value); };
  }

  function closeQuickSwitch() {
    const modal = document.getElementById('qs-modal');
    if (modal) modal.dataset.open = 'false';
  }

  window.ISAA = window.ISAA || {};
  window.ISAA.App = { init, newChat, openChat, rerender: renderChat, showView, refreshLive };

  document.addEventListener('DOMContentLoaded', init);
})();
