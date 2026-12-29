/**
 * ISAA Store — local state mirror.
 * Frames themselves come from the server replay; we only mirror UI state.
 */
(function () {
  'use strict';

  const LS_PREFIX = 'isaa.';

  function lsGet(key, def) {
    try {
      const v = localStorage.getItem(LS_PREFIX + key);
      return v === null ? def : JSON.parse(v);
    } catch (_) {
      return def;
    }
  }
  function lsSet(key, val) {
    try {
      localStorage.setItem(LS_PREFIX + key, JSON.stringify(val));
    } catch (_) {}
  }
  function lsDel(key) {
    try { localStorage.removeItem(LS_PREFIX + key); } catch (_) {}
  }

  const listeners = new Map(); // event -> Set<fn>

  // Frames that end a run. `error` is not one of them: the run may go on, `done` follows.
  const TERMINAL = ['done', 'max_iterations', 'cancelled', 'paused'];
  const WORKING = ['status', 'iteration_start', 'content', 'reasoning', 'tool_start'];

  /** Frames of a sub-agent belong to its own view, not to the chat (old chats still hold some). */
  const isSubFrame = (f) => !!f._sub_agent_id || f.is_sub === true;

  const Store = {
    // session
    activeChatId: lsGet('active_chat_id', null),
    sidebarPanel: lsGet('sidebar_panel', null),
    chats: [],           // [{chat_id, title, agent, last_update, ...}]
    agents: [],          // [{name, model, ...}]
    defaultAgent: 'self',

    // current chat
    chatMeta: null,
    frames: [],          // all frames received from server (canonical)
    lastSeq: 0,
    isRunning: false,
    ended: false,        // a terminal frame came and no new run since
    pausing: false,
    live: null,          // last answer of GET /api/chats/{id}/live
    runEpoch: 0,         // +1 when a run starts or ends; older /live answers are out of date
    liveEpoch: -1,
    runId: null,
    attachments: [],     // [{upload_id, vfs_path, name}]

    // ui per chat
    expandedSteps: new Set(),
    l2Steps: new Set(),
    ioOpen: new Set(),   // `${stepId}::${toolId}` — expanded tool i/o
    rawOpen: new Set(),  // stepId — expanded raw frames
    pillOpen: new Set(), // `${stepId}::${toolId}` — tool pill L1 open (survives re-render)

    // scroll follow: true → keep the view pinned to the bottom while streaming;
    // flips to false as soon as the user scrolls away from the bottom.
    autoFollow: true,
    // one-shot: restore the persisted scroll position on the next chat render
    pendingScrollRestore: false,

    // ----- emit/on -----
    on(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, new Set());
      listeners.get(ev).add(fn);
      return () => listeners.get(ev).delete(fn);
    },
    emit(ev, data) {
      const s = listeners.get(ev);
      if (s) s.forEach((fn) => { try { fn(data); } catch (e) { console.error(e); } });
    },

    // ----- chat selection -----
    setActiveChat(id) {
      this.activeChatId = id;
      lsSet('active_chat_id', id);
      this.frames = [];
      this.lastSeq = 0;
      this.chatMeta = null;
      this.runId = null;
      this.isRunning = false;
      this.ended = false;
      this.pausing = false;
      this.live = null;
      this.liveEpoch = -1;
      this.runEpoch++;
      this.attachments = [];
      this.autoFollow = true;
      this.pendingScrollRestore = true;
      this._loadExpanded();
      this.emit('chat:changed', id);
    },
    _loadExpanded() {
      const id = this.activeChatId;
      if (!id) {
        this.expandedSteps = new Set();
        this.l2Steps = new Set();
        this.ioOpen = new Set();
        this.rawOpen = new Set();
        this.pillOpen = new Set();
        return;
      }
      this.expandedSteps = new Set(lsGet(`expanded.${id}`, []));
      this.l2Steps = new Set(lsGet(`l2.${id}`, []));
      this.ioOpen = new Set();
      this.rawOpen = new Set();
      this.pillOpen = new Set();
    },
    toggleExpanded(stepId) {
      if (this.expandedSteps.has(stepId)) this.expandedSteps.delete(stepId);
      else this.expandedSteps.add(stepId);
      lsSet(`expanded.${this.activeChatId}`, Array.from(this.expandedSteps));
      this.emit('step:toggled', stepId);
    },
    toggleL2(stepId) {
      if (this.l2Steps.has(stepId)) this.l2Steps.delete(stepId);
      else this.l2Steps.add(stepId);
      lsSet(`l2.${this.activeChatId}`, Array.from(this.l2Steps));
      this.emit('step:l2', stepId);
    },
    toggleIo(key) {
      if (this.ioOpen.has(key)) this.ioOpen.delete(key);
      else this.ioOpen.add(key);
    },
    toggleRaw(stepId) {
      if (this.rawOpen.has(stepId)) this.rawOpen.delete(stepId);
      else this.rawOpen.add(stepId);
    },
    togglePill(key) {
      if (this.pillOpen.has(key)) this.pillOpen.delete(key);
      else this.pillOpen.add(key);
    },
    // ----- sidebar -----
    setPanel(p) {
      this.sidebarPanel = p;
      if (p) lsSet('sidebar_panel', p);
      else lsDel('sidebar_panel');
      this.emit('sidebar:changed', p);
    },

    // ----- frames -----
    isSubFrame,
    noteSeq(frame) {
      if (frame.seq && frame.seq > this.lastSeq) this.lastSeq = frame.seq;
    },
    /** What a frame says about the run of this chat. */
    _applyRun(frame) {
      const t = frame.type;
      if (t === 'user_msg' || t === 'resumed') {
        this.ended = false;
        this.pausing = false;
        if (t === 'resumed') this.isRunning = true;
        this.runEpoch++;
      } else if (TERMINAL.includes(t)) {
        this.ended = true;
        this.isRunning = false;
        this.pausing = false;
        this.runEpoch++;
      } else if (WORKING.includes(t) && !this.ended) {
        // after a terminal frame only post-processing follows: its status frames start nothing
        this.isRunning = true;
      }
    },
    pushFrame(frame) {
      this.noteSeq(frame);
      if (isSubFrame(frame)) return;
      // Drop the optimistic (client-only) user_msg once the server's confirmed
      // copy (carrying a seq) arrives, to avoid a duplicate user bubble.
      if (frame.type === 'user_msg' && frame.seq) {
        const i = this.frames.findIndex(f => f.type === 'user_msg' && f._optimistic && f.text === frame.text);
        if (i !== -1) this.frames.splice(i, 1);
      }
      this.frames.push(frame);
      this._applyRun(frame);
      if (frame.run_id) this.runId = frame.run_id;
      this.emit('frame', frame);
    },
    resetFrames(frames) {
      const all = frames || [];
      this.lastSeq = all.reduce((m, f) => Math.max(m, f.seq || 0), 0);
      this.frames = all.filter(f => !isSubFrame(f));
      this.isRunning = false;
      this.ended = false;
      this.pausing = false;
      this.runId = null;
      for (const f of this.frames) {
        this._applyRun(f);
        if (f.type === 'error') this.isRunning = false;  // stored tail: nobody is left to end it
      }
      this.runEpoch++;
      this.emit('frames:reset');
    },
    /** 'paused' | 'max_iterations' when the stored chat ends stopped, else null. */
    stoppedAt() {
      for (let i = this.frames.length - 1; i >= 0; i--) {
        const t = this.frames[i].type;
        if (t === 'paused' || t === 'max_iterations') return t;
        if (t === 'user_msg' || t === 'resumed' || t === 'cancelled') break;
      }
      return null;
    },
    truncateAfter(newLastSeq) {
      this.frames = this.frames.filter(f => f.seq <= newLastSeq);
      this.lastSeq = newLastSeq;
      this.emit('frames:reset');
    },

    // ----- attachments -----
    addAttachment(a) { this.attachments.push(a); this.emit('attachments'); },
    removeAttachment(uploadId) {
      this.attachments = this.attachments.filter(a => a.upload_id !== uploadId);
      this.emit('attachments');
    },
    clearAttachments() { this.attachments = []; this.emit('attachments'); },

    // ----- drafts -----
    getDraft() { return this.activeChatId ? lsGet(`draft.${this.activeChatId}`, '') : ''; },
    setDraft(text) { if (this.activeChatId) lsSet(`draft.${this.activeChatId}`, text); },
    clearDraft() { if (this.activeChatId) lsDel(`draft.${this.activeChatId}`); },

    // ----- scroll -----
    getScroll() { return this.activeChatId ? lsGet(`scroll.${this.activeChatId}`, 0) : 0; },
    setScroll(top) { if (this.activeChatId) lsSet(`scroll.${this.activeChatId}`, top); },
  };

  window.ISAA = window.ISAA || {};
  window.ISAA.Store = Store;
})();
