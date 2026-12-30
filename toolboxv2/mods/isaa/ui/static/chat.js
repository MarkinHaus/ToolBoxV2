/**
 * Chat rendering: step cards, tool pills, pretty key/value rendering.
 *
 * Frame types from a_stream + bridge:
 *   user_msg, status, content, reasoning, tool_start, tool_result,
 *   final_answer, paused, cancelled, done, max_iterations, error,
 *   iteration_start, narrator, warning, post_processing, rollback_done
 *
 * Rendering hierarchy:
 *   L0 (always): step header (summary) + body (final content)
 *   L1 (click header): reasoning + tool pills with args+result preview
 *   L2 (click "Details"): everything ungekürzt, raw kv tree
 */
(function () {
  'use strict';

  window.ISAA.texts({
    'Prompt-Cache': 'Prompt cache',
    '{0} % bei diesem Aufruf · {1} % im ganzen Lauf': '{0}% in this call · {1}% over the whole run',
    'Hinweis': 'Hint',
    'Fortgesetzt': 'Resumed',
    'Pausiert': 'Paused',
    'Schrittlimit erreicht': 'Step limit reached',
    'Antwort zurückgehalten: diese Punkte sind noch offen': 'Answer held back: these items are still open',
    'Zu diesem Schritt zurück? Alles danach wird verworfen, auch die Dateiänderungen und das Gedächtnis des Agenten.':
      'Go back to this step? Everything after it is discarded, including the file changes and the agent’s memory.',
    'Zurücksetzen': 'Roll back',
    'Abbrechen': 'Cancel',
  });

  const HUMAN_TOOL_NAMES = {
    vfs_read: 'Datei lesen',
    vfs_write: 'Datei schreiben',
    vfs_list: 'Verzeichnis listen',
    vfs_ls: 'Verzeichnis listen',
    vfs_create: 'Datei anlegen',
    vfs_delete: 'Datei löschen',
    web_search: 'Web-Suche',
    web_fetch: 'URL abrufen',
    think: 'Nachdenken',
    final_answer: 'Antwort formulieren',
    memory_inject: 'Memory speichern',
    memory_recall: 'Memory abrufen',
    shell: 'Shell ausführen',
    code: 'Code ausführen',
  };

  const TRUNC_STRING = 200;
  const TRUNC_LIST = 5;
  const TRUNC_DICT = 6;
  const TRUNC_PILL_ARG = 80;

  // ============================================================================
  // PRETTY VALUE RENDERING
  // ============================================================================

  function escape(s) {
    return String(s).replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[c]);
  }

  function isMonoLike(s) {
    if (typeof s !== 'string') return false;
    return /^\/[^\s]+|^https?:\/\/|^[a-f0-9]{8,}-|^run_[a-f0-9]{6,}/i.test(s);
  }

  function renderValueShort(v, maxStr = TRUNC_STRING) {
    if (v === null || v === undefined) return '<span class="v">null</span>';
    if (typeof v === 'string') {
      const cls = isMonoLike(v) ? 'v mono' : 'v';
      const s = v.length > maxStr ? v.slice(0, maxStr) + '…' : v;
      return `<span class="${cls}">${escape(s)}</span>`;
    }
    if (typeof v === 'number' || typeof v === 'boolean') {
      return `<span class="v mono">${escape(String(v))}</span>`;
    }
    if (Array.isArray(v)) {
      if (v.length === 0) return '<span class="v">[]</span>';
      const head = v.slice(0, TRUNC_LIST).map(x => renderValueShort(x, 40)).join(', ');
      const tail = v.length > TRUNC_LIST ? ` … (${v.length - TRUNC_LIST} more)` : '';
      return `<span class="v">[${head}${tail}]</span>`;
    }
    if (typeof v === 'object') {
      const keys = Object.keys(v);
      if (keys.length === 0) return '<span class="v">{}</span>';
      const head = keys.slice(0, 3).map(k => `${escape(k)}: ${renderValueShort(v[k], 40)}`).join(', ');
      const tail = keys.length > 3 ? `, … (${keys.length - 3} more)` : '';
      return `<span class="v">{${head}${tail}}</span>`;
    }
    return `<span class="v">${escape(String(v))}</span>`;
  }

  /** Pretty key=value inline (for tool pill). */
  function renderArgsInline(args, maxLen = TRUNC_PILL_ARG) {
    if (!args || typeof args !== 'object') return '';
    const parts = [];
    let used = 0;
    for (const [k, v] of Object.entries(args)) {
      const vStr = typeof v === 'string' ? v : JSON.stringify(v);
      const truncV = vStr.length > maxLen ? vStr.slice(0, maxLen) + '…' : vStr;
      const part = `<span class="k">${escape(k)}:</span> <span class="v">${escape(truncV)}</span>`;
      parts.push(part);
      used += k.length + truncV.length + 2;
      if (used > maxLen * 2) {
        parts.push('<span class="k">…</span>');
        break;
      }
    }
    return parts.join('&nbsp;&nbsp;');
  }

  /** Full ungekürztes kv-tree für Level 2. */
  function renderKvTree(v, depth = 0) {
    if (v === null || v === undefined) return '<span class="v">null</span>';
    if (typeof v === 'string') {
      if (v.includes('\n') || v.length > 80) {
        return `<pre>${escape(v)}</pre>`;
      }
      return `<span class="v">${escape(v)}</span>`;
    }
    if (typeof v === 'number' || typeof v === 'boolean') {
      return `<span class="v">${escape(String(v))}</span>`;
    }
    if (Array.isArray(v)) {
      if (v.length === 0) return '<span class="v">[]</span>';
      return '<ul>' + v.map((x, i) => `<li><span class="k">[${i}]</span> ${renderKvTree(x, depth + 1)}</li>`).join('') + '</ul>';
    }
    if (typeof v === 'object') {
      const entries = Object.entries(v);
      if (entries.length === 0) return '<span class="v">{}</span>';
      return '<ul>' + entries.map(([k, val]) => `<li><span class="k">${escape(k)}:</span> ${renderKvTree(val, depth + 1)}</li>`).join('') + '</ul>';
    }
    return `<span class="v">${escape(String(v))}</span>`;
  }

  function humanToolName(name) {
    return HUMAN_TOOL_NAMES[name] || name;
  }

  // ============================================================================
  // STEP DOM BUILDING
  // ============================================================================

  /**
   * Grouping rule: a "step" is bounded by `iteration_start` OR a top-level
   * user-message → final_answer/done. We render each step as a card.
   *
   * Within a step, frames accumulate:
   *   content/reasoning chunks → coalesce into a single body/reasoning blob
   *   tool_start → new pill; matching tool_result → fill pill
   *   final_answer → body (overrides content)
   */
  function groupFrames(frames) {
    const groups = []; // array of { user?, steps: [step] }
    let currentTurn = null;
    let currentStep = null;

    const startTurn = () => {
      currentTurn = { user: null, steps: [], stop: null };
      groups.push(currentTurn);
    };
    const startStep = (stepId, iter) => {
      currentStep = {
        step_id: stepId || (`step:${(currentTurn?.steps.length || 0)}`),
        iter: iter || 0,
        body: '',
        reasoning: '',
        tools: [], // {id, name, args, result, status, raw}
        narrator: [],
        warnings: [],
        gate: null,  // answer held back because of open notes
        after: [],   // hint / "resumed" separator shown below this card
        error: null,
        finalAnswer: null,
        rawFrames: [],
      };
      if (!currentTurn) startTurn();
      currentTurn.steps.push(currentStep);
    };

    for (const f of frames) {
      if (f.type === 'user_msg') {
        startTurn();
        currentTurn.user = f;
        startStep(`u:${f.seq}`, 0);
        continue;
      }
      if (f.type === 'voice') {
        // Spoken words stand on their own; a run in progress keeps filling its own turn.
        groups.push({ voice: f, user: null, steps: [], stop: null });
        continue;
      }
      if (!currentStep) {
        startTurn();
        startStep(f.step_id, f.iter);
      }
      // A step opened by `resumed` takes the id of its first frame (rollback anchor).
      if (currentStep.pendingId && f.step_id) {
        currentStep.step_id = f.step_id;
        currentStep.pendingId = false;
      }
      if (f.type === 'steering') {
        // Belongs to the running turn. The current step stays open: its tool results still come.
        currentStep.after.push(f);
        continue;
      }
      if (f.type === 'resumed') {
        currentStep.after.push(f);
        currentTurn.stop = null;
        startStep(null, currentStep.iter);
        currentStep.pendingId = true;
        continue;
      }
      currentStep.rawFrames.push(f);

      switch (f.type) {
        case 'iteration_start':
          if (currentStep.body || currentStep.tools.length || currentStep.after.length || currentStep.gate) {
            startStep(f.step_id, f.iter);
            currentStep.rawFrames.push(f);
          } else {
            currentStep.step_id = f.step_id || currentStep.step_id;
            currentStep.iter = f.iter || currentStep.iter;
          }
          break;
        case 'content':
          currentStep.body += (f.chunk || '');
          break;
        case 'reasoning':
          currentStep.reasoning += (f.chunk || '');
          break;
        case 'tool_start': {
          const tid = f.id || `${f.name}-${currentStep.tools.length}`;
          currentStep.tools.push({
            id: tid, name: f.name, args: f.args || {}, result: null,
            status: 'running', raw: { start: f, end: null },
          });
          break;
        }
        case 'tool_result': {
          // Find matching tool by id (fallback to last open by name)
          const tools = currentStep.tools;
          let tool = null;
          if (f.id) tool = tools.find(t => t.id === f.id);
          if (!tool) tool = [...tools].reverse().find(t => t.name === f.name && t.status === 'running');
          if (!tool) {
            tool = { id: f.id || `${f.name}-late`, name: f.name, args: {}, result: null, status: 'ok', raw: { start: null, end: f } };
            tools.push(tool);
          }
          tool.result = f.result;
          tool.status = (f.is_final === false) ? 'running' : (f.error ? 'err' : 'ok');
          tool.raw.end = f;
          break;
        }
        case 'final_answer':
          currentStep.finalAnswer = f.answer || '';
          break;
        case 'narrator':
          if (f.narrator_msg) currentStep.narrator.push(f.narrator_msg);
          break;
        case 'warning':
          if (f.reason === 'notes_gate') currentStep.gate = f;
          else if (f.message) currentStep.warnings.push(f.message);
          break;
        case 'error':
          currentStep.error = f.error || 'Unknown error';
          break;
        case 'max_iterations':
        case 'paused':
          currentTurn.stop = f;
          break;
        case 'rollback_done':
          // handled at higher level
          break;
        case 'status':
        case 'post_processing':
        default:
          break;
      }
    }
    return groups;
  }

  // ============================================================================
  // RENDERERS
  // ============================================================================

  function renderUserMsg(f) {
    const attHtml = (f.attachments || []).map(a => renderAttachment(a.vfs_path || a.name || '')).join('');
    return `<div class="msg msg-user">${escape(f.text || '')}${attHtml}</div>`;
  }

  const renderAttachment = (path) => `<div class="msg-att">📎 ${escape(path)}</div>`;

  function renderMarker(f) {
    if (f.type === 'steering') {
      const files = [];  // a hint is one text for the agent; its files stand at the end
      const text = (f.text || '').replace(/\n\n\[Attached: (.+?)\]/g, (_, path) => { files.push(path); return ''; });
      return `<div class="msg msg-user msg-steer"><span class="msg-label">${escape(T`Hinweis`)}</span>${escape(text)}${files.map(renderAttachment).join('')}</div>`;
    }
    const text = f.type === 'resumed' ? T`Fortgesetzt`
      : f.type === 'paused' ? T`Pausiert` : T`Schrittlimit erreicht`;
    return `<div class="run-mark" data-kind="${escape(f.type)}"><span>${escape(text)}</span></div>`;
  }

  /** A hint that was too late comes back as the next message: it is on screen already. */
  function shownAsHint(user, previous) {
    if (user.source !== 'steering' || !previous) return false;
    let rest = user.text || '';
    let hints = 0;
    for (const step of previous.steps) {
      for (const f of step.after) {
        if (f.type !== 'steering' || !f.text || !rest.includes(f.text)) continue;
        rest = rest.replace(f.text, '');
        hints++;
      }
    }
    return hints > 0 && !rest.trim();
  }

  function renderGate(gate) {
    const items = (gate.open_items || []).map(i => `<li>${escape(typeof i === 'string' ? i : (i.text || ''))}</li>`).join('');
    return `<div class="step-gate"><div class="step-gate-title">${escape(T`Antwort zurückgehalten: diese Punkte sind noch offen`)}</div>${items ? `<ul>${items}</ul>` : ''}</div>`;
  }

  function renderToolPill(t, stepId, stepExpanded) {
    const l1Open = stepExpanded || window.ISAA.Store.pillOpen.has(stepId + '::' + t.id);
    const argsInline = renderArgsInline(t.args);
    const statusIcon = t.status === 'running' ? '⟳' : (t.status === 'ok' ? '✓' : '✕');
    const resultPreview = t.result == null
      ? ''
      : (typeof t.result === 'string'
         ? (t.result.length > TRUNC_STRING ? t.result.slice(0, TRUNC_STRING) + '…' : t.result)
         : JSON.stringify(t.result).slice(0, TRUNC_STRING));
    return `
      <div class="tool-pill" data-status="${t.status}" data-tool-id="${escape(t.id)}" data-step-id="${escape(stepId)}" data-l1="${l1Open ? 'true' : 'false'}" data-pill-key="${escape(stepId + '::' + t.id)}">
        <span class="tp-icon">⚙</span>
        <span class="tp-name">${escape(humanToolName(t.name))}</span>
        <span class="tp-args">${argsInline}</span>
        <span class="tp-status">${statusIcon}</span>
        ${resultPreview ? `<div class="tp-result">${escape(resultPreview)}</div>` : ''}
      </div>
    `;
  }

function extractStepMeta(step) {
    const m = { iter: null, max_iter: null, tokens_used: null, tokens_max: null, cache_pct: null, cache_last_pct: null,
                persona_model: null, narrator_msg: '', narrator_mini_plan: '' };
    const skills = new Set();
    for (const f of step.rawFrames) {
      if (typeof f.iter === 'number') m.iter = f.iter;
      if (typeof f.max_iter === 'number') m.max_iter = f.max_iter;
      if (typeof f.tokens_used === 'number') m.tokens_used = f.tokens_used;
      if (typeof f.tokens_max === 'number') m.tokens_max = f.tokens_max;
      if (typeof f.cache_pct === 'number') { m.cache_pct = f.cache_pct; m.cache_last_pct = f.cache_last_pct; }
      if (typeof f.persona_model === 'string' && f.persona_model) m.persona_model = f.persona_model;
      if (typeof f.narrator_msg === 'string' && f.narrator_msg.trim()) m.narrator_msg = f.narrator_msg;
      if (typeof f.narrator_mini_plan === 'string' && f.narrator_mini_plan.trim()) m.narrator_mini_plan = f.narrator_mini_plan;
      if (Array.isArray(f.skills)) f.skills.forEach(s => skills.add(s));
    }
    m.skills = skills.size ? [...skills] : null;
    return m;
  }

  // tool_start.args arrives as a JSON string; parse it for tree rendering, else leave as-is.
  function parseMaybeJson(v) {
    if (typeof v !== 'string') return v;
    const s = v.trim();
    if (!s) return v;
    if ((s[0] === '{' && s.endsWith('}')) || (s[0] === '[' && s.endsWith(']'))) {
      try { return JSON.parse(s); } catch (_) { return v; }
    }
    return v;
  }

  function renderStepMeta(step) {
    const m = extractStepMeta(step);
    const row = (k, v, dim) =>
      `<div class="l2-meta-row" style="display:flex;gap:8px;font-size:12px${dim ? ';opacity:.55' : ''}">
        <span class="k">${k}</span><span class="v">${v}</span></div>`;
    let html = '<div class="step-l2-section l2-meta" style="display:flex;flex-direction:column;gap:4px">';
    if (m.narrator_msg) html += row('Narrator', escape(m.narrator_msg));
    if (m.narrator_mini_plan) html += row('Plan', escape(m.narrator_mini_plan));
    const ctx = [];
    if (m.iter != null) ctx.push(`Iteration ${m.iter}${m.max_iter != null ? '/' + m.max_iter : ''}`);
    if (m.tokens_used != null) {
      const pct = m.tokens_max ? Math.round((m.tokens_used / m.tokens_max) * 100) : null;
      ctx.push(`Tokens ${m.tokens_used.toLocaleString()}${m.tokens_max != null ? ' / ' + m.tokens_max.toLocaleString() : ''}${pct != null ? ' (' + pct + '%)' : ''}`);
    }
    if (ctx.length) html += row('Kontext &amp; Zustand', escape(ctx.join(' · ')));
    if (m.cache_pct != null) html += row(T`Prompt-Cache`, escape(T`${m.cache_last_pct} % bei diesem Aufruf · ${m.cache_pct} % im ganzen Lauf`));
    const mod = [];
    if (m.skills && m.skills.length) mod.push('Skills: ' + m.skills.map(escape).join(', '));
    if (m.persona_model) mod.push('Model: ' + escape(m.persona_model));
    if (mod.length) html += row('Aktive Module', mod.join(' · '));
    html += row('Datenformat', 'JSONL-Stream — Events des ISAA-Agentensystems', true);
    html += row('Event-Typen', 'status, iteration_start, content, tool_start, tool_result, widget_create', true);
    html += '</div>';
    return html;
  }

  function renderStepArgsResults(step) {
    let html = '<div class="step-l2-section"><h4>Args / Results</h4>';
    const content = step.finalAnswer != null ? step.finalAnswer : step.body;
    if (content) html += `<div class="l2-content"><span class="k">Content</span><pre>${escape(content)}</pre></div>`;
    if (step.tools.length === 0) {
      html += '<div class="kv-tree"><em>keine Tools</em></div>';
    } else {
      for (const t of step.tools) {
        const ioKey = step.step_id + '::' + t.id;
        const ioOpen = window.ISAA.Store.ioOpen.has(ioKey);
        const icon = t.status === 'running' ? '⟳' : (t.status === 'ok' ? '✓' : '✕');
        const word = t.status === 'running' ? 'läuft' : (t.status === 'ok' ? 'ok' : 'Fehler');
        html += `<div class="l2-tool" style="margin-bottom:8px">
          <div class="l2-tool-head" style="display:flex;gap:8px;align-items:center">
            <span class="tp-name">${escape(t.name)}</span>
            <span class="tp-status" data-status="${escape(t.status)}">${icon} ${word}</span>
          </div>
          <div class="l2-io-toggle" data-action="toggle-io" data-io-key="${escape(ioKey)}" style="cursor:pointer;user-select:none;font-size:11px;opacity:.8;margin:4px 0">${ioOpen ? '▾ tool i/o' : '▸ tool i/o'}</div>
          ${ioOpen ? `<div class="l2-io" style="padding-left:8px">
            <div class="kv-tree">args: ${renderKvTree(parseMaybeJson(t.args))}</div>
            <div class="kv-tree">result: ${renderKvTree(parseMaybeJson(t.result))}</div>
          </div>` : ''}
        </div>`;
      }
    }
    html += '</div>';
    return html;
  }

  function renderStepRaw(step) {
    const open = window.ISAA.Store.rawOpen.has(step.step_id);
    let html = '<div class="step-l2-section">';
    html += `<div class="l2-raw-toggle" data-action="toggle-raw" data-step-id="${escape(step.step_id)}" style="cursor:pointer;user-select:none"><h4 style="display:inline">Raw frames</h4> <span>${open ? '▾' : '▸'}</span></div>`;
    if (open) html += `<pre>${escape(step.rawFrames.map(f => JSON.stringify(f)).join('\n'))}</pre>`;
    html += '</div>';
    return html;
  }

  function renderStepL2(step) {
    let html = '';
    html += renderStepMeta(step);
    html += renderStepArgsResults(step);
    if (step.reasoning) {
      html += '<div class="step-l2-section"><h4>Reasoning</h4><pre>' + escape(step.reasoning) + '</pre></div>';
    }
    html += renderStepRaw(step);
    return html;
  }

  function buildHeaderSummary(step) {
    if (step.error) return 'Fehler';
    if (step.tools.length === 0 && !step.body && !step.finalAnswer) return 'Nachgedacht';
    const parts = [];
    if (step.tools.length) {
      const toolNames = step.tools.slice(0, 3).map(t => humanToolName(t.name));
      parts.push(toolNames.join(', '));
      if (step.tools.length > 3) parts.push(`+${step.tools.length - 3}`);
    }
    if (step.body || step.finalAnswer) parts.push('geantwortet');
    return parts.join(' · ');
  }

  function renderStep(step, isLast, expanded, l2) {
    const sid = step.step_id;
    const body = step.finalAnswer != null ? step.finalAnswer : step.body;
    const summary = buildHeaderSummary(step);
    const isThinking = isLast && window.ISAA.Store.isRunning && !step.finalAnswer && !step.error;

    let toolsHtml = '';
    if (step.tools.length) {
      toolsHtml = step.tools.map(t => renderToolPill(t, sid, expanded)).join('');
    }

    let reasoningHtml = '';
    if (step.reasoning) {
      const short = step.reasoning.length > TRUNC_STRING ? step.reasoning.slice(0, TRUNC_STRING) + '…' : step.reasoning;
      reasoningHtml = `<div class="reasoning">${escape(short)}</div>`;
    }

    const warningHtml = step.warnings.length
      ? `<div class="reasoning"><em>${step.warnings.map(w => escape(w)).join(' · ')}</em></div>`
      : '';
    const errorHtml = step.error ? `<div class="step-error">${escape(step.error)}</div>` : '';

    return `
      <div class="step-card${isThinking ? ' is-thinking' : ''}" data-step-id="${escape(sid)}" data-expanded="${expanded ? 'true' : 'false'}" data-l2="${l2 ? 'true' : 'false'}">
        <span class="step-anchor" data-action="rollback" data-step-id="${escape(sid)}" title="Zu diesem Schritt zurück"></span>
        <div class="step-header" data-action="toggle" data-step-id="${escape(sid)}">
          <svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 6l6 6-6 6"/></svg>
          <span>${escape(summary)}</span>
          <span class="thinking">thinking…</span>
        </div>
        ${body ? `<div class="step-body">${escape(body)}</div>` : ''}
        ${errorHtml}
        ${step.gate ? renderGate(step.gate) : ''}
        <div class="step-l1">
          ${warningHtml}
          ${reasoningHtml}
          ${toolsHtml}
        </div>
        <div class="step-l2-link" data-action="toggle-l2" data-step-id="${escape(sid)}">${l2 ? '▾ hide details' : '▸ details'}</div>
        <div class="step-l2">${l2 ? renderStepL2(step) : ''}</div>
      </div>
    `;
  }

  /**
   * Keyed, incremental render.
   *
   * Instead of rebuilding the whole chat DOM per frame (which destroys
   * in-flight clicks, resets inner scroll positions and thrashes layout
   * during streaming), each user message / step card is a keyed block.
   * Only blocks whose HTML actually changed are replaced — during a stream
   * that is exactly one card (the active step); everything before it stays
   * byte-identical DOM.
   */
  function buildBlocks(groups, store) {
    const blocks = [];
    let lastTurn = groups.length - 1;
    while (lastTurn > 0 && groups[lastTurn].voice) lastTurn--;
    for (let gi = 0; gi < groups.length; gi++) {
      const g = groups[gi];
      if (g.voice) {
        blocks.push({ key: `voice:${g.voice.seq}`, html: `<div class="msg msg-voice" data-role="${escape(g.voice.role)}">${escape(g.voice.text || '')}</div>` });
        continue;
      }
      if (g.user && !shownAsHint(g.user, groups.slice(0, gi).reverse().find(x => !x.voice))) {
        const k = g.user.seq != null ? `msg:${g.user.seq}` : `msg:opt${gi}`;
        blocks.push({ key: k, html: renderUserMsg(g.user) });
      }
      for (let si = 0; si < g.steps.length; si++) {
        const step = g.steps[si];
        const isLastOverall = (gi === lastTurn) && (si === g.steps.length - 1);
        const hasContent = step.body || step.tools.length || step.reasoning || step.error || step.finalAnswer || step.gate;
        // Keep the trailing empty step visible while running → immediate thinking feedback.
        if (hasContent || (isLastOverall && store.isRunning)) {
          const expanded = store.expandedSteps.has(step.step_id);
          const l2 = store.l2Steps.has(step.step_id);
          blocks.push({ key: `g${gi}:${step.step_id}`, html: renderStep(step, isLastOverall, expanded, l2) });
        }
        step.after.forEach((f, i) => {
          blocks.push({ key: `g${gi}:s${si}:after${i}`, html: renderMarker(f) });
        });
      }
      if (g.stop) blocks.push({ key: `g${gi}:stop`, html: renderMarker(g.stop) });
    }
    // A resumed run repeats step ids; two blocks with one key would swallow each other.
    const used = new Map();
    for (const b of blocks) {
      const n = used.get(b.key) || 0;
      used.set(b.key, n + 1);
      if (n) b.key += `#${n}`;
    }
    return blocks;
  }

  function htmlToElement(html) {
    const tpl = document.createElement('template');
    tpl.innerHTML = html.trim();
    return tpl.content.firstElementChild;
  }

  /** Preserve scrollTop/Left of inner scrollable elements across a block swap
   *  (e.g. an open `.step-l2 pre` with overflow-y while its card re-renders). */
  function captureScrollState(el) {
    const out = [];
    el.querySelectorAll('*').forEach((n, i) => {
      if (n.scrollTop || n.scrollLeft) out.push([i, n.scrollTop, n.scrollLeft]);
    });
    return out;
  }
  function restoreScrollState(el, saved) {
    if (!saved.length) return;
    const all = el.querySelectorAll('*');
    for (const [i, st, sl] of saved) {
      const n = all[i];
      if (n) { n.scrollTop = st; n.scrollLeft = sl; }
    }
  }

  function render(container) {
    const store = window.ISAA.Store;
    const groups = groupFrames(store.frames);
    if (groups.length === 0) {
      container.innerHTML = '';
      return;
    }
    let stream = container.querySelector(':scope > .chat-stream');
    if (!stream) {
      container.innerHTML = '<div class="chat-stream"></div>';
      stream = container.firstElementChild;
    }
    const blocks = buildBlocks(groups, store);

    const existing = new Map();
    stream.querySelectorAll(':scope > [data-block-key]').forEach(el => existing.set(el.dataset.blockKey, el));
    const seen = new Set();
    let prev = null;
    for (const b of blocks) {
      seen.add(b.key);
      let el = existing.get(b.key);
      if (el) {
        if (el.__isaaHtml !== b.html) {
          const saved = captureScrollState(el);
          const fresh = htmlToElement(b.html);
          fresh.dataset.blockKey = b.key;
          fresh.__isaaHtml = b.html;
          el.replaceWith(fresh);
          el = fresh;
          restoreScrollState(el, saved);
        }
      } else {
        el = htmlToElement(b.html);
        el.dataset.blockKey = b.key;
        el.__isaaHtml = b.html;
        stream.appendChild(el);
      }
      // keep document order in sync with block order
      const want = prev ? prev.nextElementSibling : stream.firstElementChild;
      if (want !== el) stream.insertBefore(el, want);
      prev = el;
    }
    for (const [k, el] of existing) {
      if (!seen.has(k)) el.remove();
    }

    // §8: ISA logo spinner pinned after the last block. The node is persistent
    // (moved, not recreated) so its CSS animation doesn't restart per frame.
    let spinner = stream.querySelector(':scope > .stream-spinner');
    if (store.isRunning) {
      if (!spinner) {
        const tpl = document.getElementById('tpl-logo');
        if (tpl) {
          spinner = document.createElement('div');
          spinner.className = 'stream-spinner';
          spinner.appendChild(tpl.content.cloneNode(true));
        }
      }
      if (spinner) stream.appendChild(spinner);
    } else if (spinner) {
      spinner.remove();
    }
  }

  // ============================================================================
  // EVENT BINDING (delegated on container)
  // ============================================================================

  function bindEvents(container) {
    container.addEventListener('click', async (e) => {
      const t = e.target;
      const action = t.closest('[data-action]')?.dataset?.action;
      const stepId = t.closest('[data-step-id]')?.dataset?.stepId;
      if (!action) return;
      if (action === 'toggle' && stepId) {
        e.preventDefault();
        window.ISAA.Store.toggleExpanded(stepId);
      } else if (action === 'toggle-l2' && stepId) {
        e.preventDefault();
        e.stopPropagation();
        window.ISAA.Store.toggleL2(stepId);
      } else if (action === 'toggle-io') {
        e.preventDefault();
        e.stopPropagation();
        const ioKey = t.closest('[data-io-key]')?.dataset?.ioKey;
        if (ioKey) { window.ISAA.Store.toggleIo(ioKey); render(container); }
      } else if (action === 'toggle-raw' && stepId) {
        e.preventDefault();
        e.stopPropagation();
        window.ISAA.Store.toggleRaw(stepId);
        render(container);
      } else if (action === 'rollback' && stepId) {
        e.preventDefault();
        e.stopPropagation();
        const question = T`Zu diesem Schritt zurück? Alles danach wird verworfen, auch die Dateiänderungen und das Gedächtnis des Agenten.`;
        if (await window.ISAA.UI.confirm(question, { danger: true, okLabel: T`Zurücksetzen`, cancelLabel: T`Abbrechen` })) {
          window.ISAA.WS.send({ op: 'rollback', step_id: stepId });
        }
      }
      // Tool pill click: toggle L1 highlight. State lives in the Store so it
      // survives incremental re-renders of the streaming card.
      const pill = t.closest('.tool-pill');
      if (pill && !action && pill.dataset.pillKey) {
        window.ISAA.Store.togglePill(pill.dataset.pillKey);
        render(container);
      }
    });
  }

  // ============================================================================
  // SCROLL MGT
  // ============================================================================

  function scrollToBottom(container) {
    const parent = container.parentElement;
    if (!parent) return;
    parent.scrollTop = parent.scrollHeight;
  }

  window.ISAA = window.ISAA || {};
  window.ISAA.Chat = { render, bindEvents, scrollToBottom };
})();
