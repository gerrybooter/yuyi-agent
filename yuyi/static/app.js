const $ = (selector) => document.querySelector(selector);
const personaLabels = {
  v1_calm: 'V1 平和对照',
  v2_banter: 'V2 电子存在者',
};
const state = {
  mode: 'user',
  workspace: null,
  session: null,
  workspaces: [],
  sessions: [],
  memories: [],
  settings: {},
  debug: null,
  busy: false,
  detail: null,
  retry: null,
};

const kinds = {
  episode: '一段经历',
  fact: '明确的信息',
  habit: '相处的方式',
  impression: '沉淀的印象与牵挂',
  agent_stance: '余忆的看法与变化',
};
const stageLabels = {
  stranger: '初识（普通网友分寸）',
  warming: '渐熟（慢慢熟悉）',
  familiar: '熟络（长期伙伴）',
};
const habitModes = {
  tentative: '试探中 · 待二次印证',
  confirmed: '已跨事件印证',
  explicit: '明确约定',
};
const statuses = {
  active: '正在使用',
  archived: '已归档',
  superseded: '已更正',
  retracted: '已撤回',
};
const strategies = {
  lifecycle: '情景与生命周期',
  summary: '整理摘要',
  none: '仅本轮对话',
};
const actions = {
  created: '留下记忆',
  source_linked: '关联新来源',
  evidence_confirmed: '确认事件锚点',
  reinforced: '跨事件强化',
  consolidated: '累积巩固印象',
  consolidated_updated: '更新巩固印象',
  archived: '自动归档淡出',
  user_edited: '手动修订',
  superseded: '更正旧认识',
  retracted: '撤回记忆',
  stance_revised: '调整了原先看法',
  backflow_blocked: '拦截已否决回流',
  deleted: '删除卡片',
  clock_advanced: '推进模拟时间',
  loop_buffered: '写入思维缓冲',
  proactive_delivered: '主动轻追问',
  proactive_no_reply: '门控保持沉默 (NO_REPLY)',
  loop_resolved: '未闭环已完结',
  loop_expired: '缓冲事项过期',
  loop_suppressed: '抑制主动提及',
};
const bufferStates = {
  waiting: '等待时间窗',
  due: '已成熟可评估',
  delivered: '已主动发出',
  resolved: '已闭环',
  expired: '已过期',
  suppressed: '已抑制',
};

let toastTimer;
let pendingOperations = 0;

function el(tag, text = '', className = '') {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function toast(text, error = false) {
  const node = $('#toast');
  node.textContent = text;
  node.className = `toast${error ? ' error' : ''}`;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, error ? 7500 : 4000);
}

async function api(urlPath, options = {}) {
  const response = await fetch(urlPath, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options.headers },
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : '请求内容不符合要求，请检查输入。');
  }
  return data;
}

function path(suffix) {
  return `/api/workspaces/${state.workspace.id}${suffix}`;
}

function date(value) {
  return value
    ? new Date(value).toLocaleString('zh-CN', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
    : '时间未提供';
}

function autoResizeInput() {
  const input = $('#messageInput');
  input.style.height = 'auto';
  const next = Math.min(160, Math.max(30, input.scrollHeight));
  input.style.height = `${next}px`;
}

function clearComposerInput() {
  const input = $('#messageInput');
  input.value = '';
  input.style.height = '30px';
}

function lock(busy) {
  pendingOperations = Math.max(0, pendingOperations + (busy ? 1 : -1));
  state.busy = pendingOperations > 0;
  for (const selector of ['#sendButton', '#newSession', '#userNewSession', '#workspaceTrigger', '#addWorkspace', '#demoButton']) {
    const node = $(selector);
    if (node) node.disabled = state.busy;
  }
  $('#messageInput').disabled = state.busy;
}

/* 安全的轻量 Markdown 渲染（纯 DOM 构建，零 innerHTML，严格兼容 CSP） */
function appendInlineFormatted(parent, text) {
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.append(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith('**')) {
      parent.append(el('strong', token.slice(2, -2)));
    } else {
      parent.append(el('code', token.slice(1, -1)));
    }
    lastIndex = pattern.lastIndex;
  }
  if (lastIndex < text.length) {
    parent.append(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderAssistantContent(container, rawText) {
  const lines = (rawText || '').replace(/\r\n/g, '\n').split('\n');
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }
    if (line.trim().startsWith('```')) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      i += 1;
      const pre = el('pre');
      pre.append(el('code', codeLines.join('\n')));
      container.append(pre);
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const ul = el('ul');
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const li = el('li');
        appendInlineFormatted(li, lines[i].replace(/^\s*[-*]\s+/, ''));
        ul.append(li);
        i += 1;
      }
      container.append(ul);
      continue;
    }
    if (/^\s*\d+[.)、]\s+/.test(line)) {
      const ol = el('ol');
      while (i < lines.length && /^\s*\d+[.)、]\s+/.test(lines[i])) {
        const li = el('li');
        appendInlineFormatted(li, lines[i].replace(/^\s*\d+[.)、]\s+/, ''));
        ol.append(li);
        i += 1;
      }
      container.append(ol);
      continue;
    }
    if (line.trim().startsWith('>')) {
      const quote = el('blockquote');
      appendInlineFormatted(quote, line.replace(/^\s*>\s?/, ''));
      container.append(quote);
      i += 1;
      continue;
    }
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('```') &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)、]\s+/.test(lines[i]) &&
      !lines[i].trim().startsWith('>')
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const p = el('p');
    paraLines.forEach((pLine, idx) => {
      if (idx > 0) p.append(document.createElement('br'));
      appendInlineFormatted(p, pLine);
    });
    container.append(p);
  }
}

function closeWorkspacePopover() {
  const pop = $('#workspacePopover');
  if (!pop.hidden) {
    pop.hidden = true;
    $('#workspaceTrigger').setAttribute('aria-expanded', 'false');
  }
}

function updateHeaderTitle(view) {
  if (view === 'memories') {
    $('#pageTitle').textContent = '留下的记忆';
  } else if (view === 'research') {
    $('#pageTitle').textContent = '记忆研究台';
  } else {
    const sessTitle = state.session?.title && state.session.title !== '新的聊天' ? state.session.title : '和余忆聊聊';
    $('#pageTitle').textContent = sessTitle;
  }
}

function showView(view) {
  closeWorkspacePopover();
  for (const item of ['chat', 'memories', 'research']) {
    $(`#${item}View`).hidden = item !== view;
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.classList.toggle('active', button.dataset.view === view);
  }
  updateHeaderTitle(view);
  if (view === 'memories') loadMemories().catch((error) => toast(error.message, true));
  if (view === 'research') loadResearch().catch((error) => toast(error.message, true));
}

function renderProvider() {
  const demo = state.settings.provider === 'demo';
  const isDev = state.mode === 'dev';
  if (isDev) {
    $('#providerStatus').textContent = demo ? '规则演示 · 未连模型' : state.settings.model || '已连接模型';
    $('#providerSubLabel').textContent = '本机 SQLite · 余忆 v0.2';
    $('#demoBannerText').textContent = '当前处于规则演示模式（仅用于离线观察记忆读写，未调用大模型）。连接真实模型后即可自由对话。';
    $('#bannerSettings').textContent = '立即配置模型 →';
  } else {
    $('#providerStatus').textContent = demo ? '尚未连接模型' : '余忆在线';
    $('#providerSubLabel').textContent = demo ? '点击填写对话接口' : '点击查看接口设置';
    $('#demoBannerText').textContent = '尚未连接对话模型，连接后即可和余忆自由聊天。';
    $('#bannerSettings').textContent = '连接模型 →';
  }
  $('#demoBanner').hidden = !demo;
  $('.status-dot').classList.toggle('connected', !demo);
}

function renderModeCopy() {
  const isDev = state.mode === 'dev';
  $('#brandSubtitle').textContent = isDev ? 'YU YI · 开发者实验台' : 'YU YI · 日常对话';
  $('#modeToggleLabel').textContent = isDev ? '返回用户版' : '开发者版';
  if (isDev && state.workspace) {
    $('#composerHint').textContent =
      state.workspace.strategy === 'none'
        ? '当前空间仅使用本次对话的近期上下文'
        : '新开对话后，当前空间的记忆仍会自然延续';
    $('#composerFootnoteText').textContent = '内容仅保存在本机 SQLite，可随时在「留下的记忆」中核查来源、修订或撤回';
  } else {
    $('#composerHint').textContent = 'Enter 发送 · Shift + Enter 换行';
    $('#composerFootnoteText').textContent = '对话内容仅保存在你的本机设备';
  }
  renderProvider();
}

function setMode(nextMode, syncUrl = true) {
  state.mode = nextMode === 'dev' ? 'dev' : 'user';
  document.body.dataset.mode = state.mode;
  closeWorkspacePopover();
  if (state.mode === 'user' && (!$('#memoriesView').hidden || !$('#researchView').hidden)) {
    showView('chat');
  }
  renderModeCopy();
  if (syncUrl) {
    const location = new URL(window.location.href);
    if (state.mode === 'dev') {
      location.searchParams.set('mode', 'dev');
    } else {
      location.searchParams.delete('mode');
    }
    window.history.replaceState(null, '', location);
  }
}

function renderWorkspace() {
  const select = $('#workspaceSelect');
  select.replaceChildren();
  const optionsBox = $('#workspaceOptions');
  optionsBox.replaceChildren();

  for (const workspace of state.workspaces) {
    const opt = el('option', workspace.name);
    opt.value = workspace.id;
    opt.selected = workspace.id === state.workspace.id;
    select.append(opt);

    const row = el('div', '', `ws-option-row${workspace.id === state.workspace.id ? ' active' : ''}`);
    const chooseBtn = el('button', '', 'ws-option-btn');
    chooseBtn.type = 'button';
    chooseBtn.append(
      el('span', workspace.name, 'ws-option-title'),
      el('span', strategies[workspace.strategy] || workspace.strategy, 'ws-option-sub'),
    );
    chooseBtn.addEventListener('click', () => {
      closeWorkspacePopover();
      if (workspace.id !== state.workspace.id && !state.busy) {
        selectWorkspace(workspace.id).catch((error) => toast(error.message, true));
      }
    });
    row.append(chooseBtn);

    if (state.workspaces.length > 1) {
      const delBtn = el('button', '×', 'ws-delete-btn');
      delBtn.type = 'button';
      delBtn.title = `删除空间「${workspace.name}」`;
      delBtn.setAttribute('aria-label', `删除空间 ${workspace.name}`);
      delBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (!confirm(`确定删除独立空间「${workspace.name}」及其所有聊天与记忆吗？此操作不可恢复。`)) return;
        try {
          await api(`/api/workspaces/${workspace.id}`, { method: 'DELETE' });
          state.workspaces = state.workspaces.filter((w) => w.id !== workspace.id);
          closeWorkspacePopover();
          if (state.workspace.id === workspace.id) {
            await selectWorkspace(state.workspaces[0].id);
          } else {
            renderWorkspace();
          }
          toast(`已删除空间「${workspace.name}」。`);
        } catch (error) {
          toast(error.message, true);
        }
      });
      row.append(delBtn);
    }
    optionsBox.append(row);
  }

  $('#workspaceCurrentName').textContent = state.workspace.name;
  $('#strategyBadge').textContent = strategies[state.workspace.strategy];
  $('#exportLink').href = path('/export');
  renderModeCopy();
}

async function selectWorkspace(id, selectedSession, keepInput = false) {
  lock(true);
  try {
    state.workspace = state.workspaces.find((item) => item.id === id) || state.workspaces[0];
    state.retry = null;
    state.debug = null;
    if (!keepInput) clearComposerInput();
    renderWorkspace();
    state.sessions = await api(path('/sessions'));
    if (!state.sessions.length) {
      state.sessions = [await api(path('/sessions'), { method: 'POST', body: JSON.stringify({ title: '新的聊天' }) })];
    }
    await selectSession(selectedSession || state.sessions[0].id, keepInput);
    await loadMemories();
  } finally {
    lock(false);
  }
}

function renderSessions() {
  const list = $('#sessionList');
  list.replaceChildren();
  for (const session of state.sessions) {
    const isActive = state.session && session.id === state.session.id;
    const row = el('div', '', `session-row${isActive ? ' active' : ''}`);
    row.dataset.sessionId = session.id;

    const button = el('button', '', `session-item${isActive ? ' active' : ''}`);
    button.type = 'button';
    button.title = session.title;
    button.append(el('span', '', 'session-dot'), el('span', session.title, 'session-title'));
    button.addEventListener('click', () => {
      if (!state.busy) selectSession(session.id).catch((error) => toast(error.message, true));
    });

    const delBtn = el('button', '×', 'session-delete');
    delBtn.type = 'button';
    delBtn.title = `删除对话「${session.title}」`;
    delBtn.setAttribute('aria-label', `删除对话「${session.title}」`);
    delBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      if (!state.busy) deleteSession(session).catch((error) => toast(error.message, true));
    });

    row.append(button, delBtn);
    list.append(row);
  }
}

async function deleteSession(session) {
  const ok = window.confirm(
    `确定删除对话「${session.title}」吗？\n\n该对话中的聊天记录会被移除，仅来源于此对话的记忆卡片也会同步清理；由其他对话共同支撑的记忆会保留。`,
  );
  if (!ok) return;
  const deletingCurrent = state.session && state.session.id === session.id;
  lock(true);
  let res;
  try {
    res = await api(path(`/sessions/${session.id}`), { method: 'DELETE' });
    state.sessions = res.sessions || [];
  } finally {
    lock(false);
  }
  if (deletingCurrent && res.next_session) {
    await selectSession(res.next_session.id);
  } else {
    renderSessions();
  }
  await loadMemories();
  if ($('#researchView') && !$('#researchView').hidden) {
    await loadResearch();
  }
  const extra = res.removed_orphan_memories > 0 ? `（同步清理 ${res.removed_orphan_memories} 条仅源于此对话的记忆）` : '';
  toast(`已删除对话「${session.title}」${extra}`);
}

function messageNode(message, options = {}) {
  const { pending = false, usedMemoriesCount = 0 } = options;
  const node = el('article', '', `message ${message.role}${pending ? ' pending' : ''}`);
  if (message.id) node.dataset.messageId = message.id;
  if (message.role === 'assistant') {
    node.append(el('div', '余', 'avatar'));
  }
  const body = el('div', '', 'message-body');
  if (message.role === 'assistant') {
    body.append(el('div', '余忆', 'message-name'));
  }
  const contentBox = el('div', '', 'message-content');
  if (pending) {
    const row = el('div', '', 'thinking-row');
    const dots = el('span', '', 'thinking-dots');
    dots.append(el('i'), el('i'), el('i'));
    row.append(dots, el('span', message.content));
    contentBox.append(row);
  } else if (message.role === 'assistant') {
    renderAssistantContent(contentBox, message.content);
    body.append(contentBox);
    if ((message.request_id || '').startsWith('proactive:')) {
      body.append(el('span', '◇ 主动念头 · Mind Buffer', 'proactive-tag dev-only'));
    }
    if (usedMemoriesCount > 0) {
      const chip = el('button', `◇ 本轮参考了 ${usedMemoriesCount} 条跨会话记忆 · 查看`, 'memory-trace-chip dev-only');
      chip.type = 'button';
      chip.addEventListener('click', () => showView('research'));
      body.append(chip);
    }
    node.append(body);
    return node;
  } else {
    contentBox.textContent = message.content;
  }
  body.append(contentBox);
  node.append(body);
  return node;
}

function syncChatEmptyState(hasMessages) {
  $('#emptyChat').hidden = hasMessages;
  $('#messages').hidden = !hasMessages;
}

async function selectSession(id, keepInput = false) {
  lock(true);
  try {
    state.session = state.sessions.find((item) => item.id === id) || state.sessions[0];
    state.retry = null;
    if (!keepInput) clearComposerInput();
    const location = new URL(window.location.href);
    location.searchParams.set('space', state.workspace.id);
    location.searchParams.set('chat', state.session.id);
    window.history.replaceState(null, '', location);
    renderSessions();
    const messages = await api(path(`/sessions/${state.session.id}/messages`));
    state.debug = await api(path(`/sessions/${state.session.id}/debug`));
    const lastAssistantId = [...messages].reverse().find((m) => m.role === 'assistant')?.id;
    const lastMemCount = state.debug?.selected_memories?.length || 0;
    $('#messages').replaceChildren(
      ...messages.map((item) =>
        messageNode(item, { usedMemoriesCount: item.id === lastAssistantId ? lastMemCount : 0 }),
      ),
    );
    syncChatEmptyState(messages.length > 0);
    renderTurnNote();
    showView('chat');
    $('#messages').scrollTop = $('#messages').scrollHeight;
  } finally {
    lock(false);
  }
  checkProactive(false).catch(() => {});
}

async function checkProactive(manual = false) {
  if (!state.workspace || !state.session) return;
  if (!manual && (state.workspace.strategy === 'none' || state.settings.proactive_enabled === false)) return;
  const wid = state.workspace.id;
  const sid = state.session.id;
  const res = await api(`/api/workspaces/${wid}/proactive/check`, {
    method: 'POST',
    body: JSON.stringify({ session_id: sid, manual }),
  });
  if (state.workspace?.id !== wid) return;
  state.lastProactive = res;
  if ($('#proactiveStatus')) {
    $('#proactiveStatus').textContent = `最近门控：${res.action} — ${res.reason}`;
  }
  if (res.action === 'SPEAK' && res.message) {
    if (state.session?.id === sid && !$(`[data-message-id="${res.message.id}"]`)) {
      syncChatEmptyState(true);
      $('#messages').append(messageNode(res.message));
      $('#messages').scrollTop = $('#messages').scrollHeight;
    }
    state.sessions = await api(path('/sessions'));
    renderSessions();
    if (manual) toast('Mind Buffer 已向当前对话发出一条主动轻追问。');
  } else if (manual) {
    toast(`门控结果：NO_REPLY（${res.reason}）`);
  }
  if (manual || ($('#researchView') && !$('#researchView').hidden)) {
    await loadResearch();
  }
}

function renderTurnNote() {
  if (!state.debug) {
    $('#turnNote').textContent = '';
    return;
  }
  if (state.debug.provider === 'demo') {
    $('#turnNote').textContent = '模式：规则演示';
    return;
  }
  const persona = personaLabels[state.debug.persona_mode] || '固定人格';
  const modeTag = state.debug.scene_label ? `${persona} [${state.debug.scene_label}]` : persona;
  const rewriteTag = state.debug.rewritten ? ' · 已去AI腔改写' : '';
  $('#turnNote').textContent = `模型：${state.debug.model} · ${modeTag}${rewriteTag}`;
}

async function newSession() {
  if (state.busy) return;
  lock(true);
  try {
    clearComposerInput();
    const session = await api(path('/sessions'), { method: 'POST', body: JSON.stringify({ title: '新的聊天' }) });
    state.sessions.unshift(session);
    await selectSession(session.id);
    $('#messageInput').focus();
  } finally {
    lock(false);
  }
}

async function send() {
  if (state.busy) return;
  const content = $('#messageInput').value.trim();
  if (!content) return;
  const requestId = state.retry?.content === content ? state.retry.requestId : crypto.randomUUID();
  const currentWorkspace = state.workspace.id;
  const currentSession = state.session.id;

  // 发送瞬间立即清空输入框并隐藏空白引导页，杜绝提问残留与提示卡片重叠
  clearComposerInput();
  state.retry = { content, requestId };
  lock(true);
  syncChatEmptyState(true);

  const userNode = messageNode({ role: 'user', content });
  const pendingText =
    state.mode === 'user'
      ? '正在思考…'
      : state.settings.provider === 'demo'
        ? '正在检索记忆…'
        : '余忆正在组织回应…';
  const pendingNode = messageNode(
    {
      role: 'assistant',
      content: pendingText,
    },
    { pending: true },
  );
  $('#messages').append(userNode, pendingNode);
  $('#messages').scrollTop = $('#messages').scrollHeight;

  try {
    const result = await api(`/api/workspaces/${currentWorkspace}/sessions/${currentSession}/chat`, {
      method: 'POST',
      body: JSON.stringify({ content, request_id: requestId }),
    });
    state.retry = null;
    state.debug = result.debug;
    const usedCount = result.debug?.selected_memories?.length || 0;
    pendingNode.replaceWith(messageNode(result.message, { usedMemoriesCount: usedCount }));
    renderTurnNote();
    if (result.debug.warnings.length) toast(result.debug.warnings.join('\n'), true);
    state.sessions = await api(path('/sessions'));
    state.session = state.sessions.find((s) => s.id === currentSession) || state.session;
    renderSessions();
    updateHeaderTitle('chat');
    await loadMemories();
  } catch (error) {
    // 失败时撤下未完成的临时气泡，并将原文字退回输入框以便一键重发（保留相同 requestId 保证幂等）
    userNode.remove();
    pendingNode.remove();
    syncChatEmptyState($('#messages').children.length > 0);
    if (!$('#messageInput').value.trim()) {
      $('#messageInput').value = content;
      autoResizeInput();
    }
    toast(`${error.message} 原消息已退回输入框，可直接再次发送重试。`, true);
  } finally {
    lock(false);
    $('#messageInput').focus();
    $('#messages').scrollTop = $('#messages').scrollHeight;
  }
}

async function loadMemories() {
  state.memories = await api(path('/memories'));
  $('#memoryCount').textContent = state.memories.filter((item) => item.status === 'active').length;
  renderMemories();
}

function renderMemories() {
  const search = $('#memorySearch').value.trim().toLowerCase();
  const filter = $('#memoryFilter').value;
  const records = state.memories.filter(
    (item) =>
      (filter === 'all' || item.status === filter) &&
      `${item.content} ${item.emotion} ${item.scope} ${item.interaction_note || ''}`.toLowerCase().includes(search),
  );
  const grid = $('#memoryGrid');
  grid.replaceChildren();
  $('#emptyMemory').hidden = records.length > 0;

  for (const memory of records) {
    const card = el('button', '', 'memory-card');
    card.type = 'button';

    let badgeClass = 'kind-label';
    if (memory.kind === 'impression') badgeClass += ' kind-impression';
    else if (memory.kind === 'agent_stance') badgeClass += ' kind-agent-stance';
    else if (memory.kind === 'habit' && memory.habit_mode === 'tentative') badgeClass += ' kind-habit-tentative';

    const top = el('div', '', 'card-top');
    top.append(el('span', kinds[memory.kind] || memory.kind, badgeClass), el('span', date(memory.created_at)));

    const pct = Math.round(Math.max(0, Math.min(1, memory.strength || 0)) * 100);
    const strengthRow = el('div', '', 'strength-row');
    const track = el('div', '', 'strength-track');
    const fill = el('div', '', `strength-fill${memory.status !== 'active' ? ' archived' : ''}`);
    fill.style.width = `${pct}%`;
    track.append(fill);
    strengthRow.append(track, el('span', `保持 ${pct}% · 半衰期 ${memory.half_life_days.toFixed(0)}d`, 'strength-val'));

    const tagText = habitModes[memory.habit_mode] || memory.emotion || memory.scope || statuses[memory.status];
    const footer = el('div', '', 'card-bottom');
    footer.append(el('span', tagText), el('span', '溯源与编辑 →'));

    card.append(top, el('p', memory.content), strengthRow, footer);
    card.addEventListener('click', () => openMemory(memory.id).catch((error) => toast(error.message, true)));
    grid.append(card);
  }
}

async function openMemory(id) {
  state.detail = await api(path(`/memories/${id}`));
  const { memory, sources, changes } = state.detail;
  $('#detailKind').textContent = kinds[memory.kind] || memory.kind;
  $('#detailContent').value = memory.content;
  $('#detailImportance').value = memory.importance;
  $('#importanceValue').textContent = memory.importance.toFixed(2);
  $('#detailStatus').value = memory.status;
  $('#saveMemory').disabled = memory.status === 'superseded';

  const extras = [];
  if (memory.habit_mode && habitModes[memory.habit_mode]) extras.push(`模式：${habitModes[memory.habit_mode]}`);
  if (memory.interaction_note) extras.push(`互动语境：${memory.interaction_note}`);
  $('#detailMeta').textContent = `当前保持值 ${memory.strength.toFixed(3)} · 半衰期 ${memory.half_life_days.toFixed(1)} 天 · 证据可信度 ${memory.confidence.toFixed(2)} · 累计被检索 ${memory.retrieval_count} 次（检索不自动强化）${extras.length ? ' · ' + extras.join(' · ') : ''}`;

  const sourceBox = $('#detailSources');
  sourceBox.replaceChildren();
  const tools = $('#evidenceTools');
  tools.replaceChildren();

  for (const source of sources) {
    const roleLabel = source.source_role === 'assistant' ? '余忆原话' : '用户原话';
    const card = el('div', '', 'source');
    card.append(
      el('small', `${date(source.created_at)} · ${roleLabel}`),
      el('p', source.original_content),
      el('small', `绑定引文：${source.quote}`),
    );
    sourceBox.append(card);

    const row = el('div', '', 'evidence-row');
    const input = el('input');
    input.placeholder = '独立事件标识，例如 exam-1';
    input.maxLength = 100;
    input.setAttribute('aria-label', '独立事件标识');
    const button = el('button', source.independent ? `已确认：${source.event_id}` : '手动确认为独立经历');
    button.type = 'button';
    button.disabled = !!source.independent;
    button.addEventListener('click', async () => {
      if (!input.value.trim()) {
        toast('请填写事件标识；同一事件的复述请使用相同标识。', true);
        return;
      }
      try {
        await api(path(`/memories/${id}/evidence`), {
          method: 'POST',
          body: JSON.stringify({ source_id: source.id, event_id: input.value.trim() }),
        });
        await openMemory(id);
        await loadMemories();
        toast('已记录独立证据确认。');
      } catch (error) {
        toast(error.message, true);
      }
    });
    row.append(input, button);
    tools.append(row);
  }
  $('#detailChanges').replaceChildren(...changes.map((change) => changeNode(change)));
  if (!$('#memoryDialog').open) $('#memoryDialog').showModal();
}

function changeNode(change) {
  const node = el('div', '', 'change-item');
  node.append(
    el('small', date(change.created_at)),
    el('strong', actions[change.action] || change.action),
    el('span', change.reason),
  );
  return node;
}

function bufferCardNode(item) {
  const card = el('div', '', 'buffer-card');
  const head = el('div', '', 'buffer-head');
  const badge = el('span', bufferStates[item.window_state] || item.window_state, `buffer-pill state-${item.window_state}`);
  head.append(el('strong', item.topic || item.loop_key), badge);
  card.append(head, el('p', item.summary, 'buffer-summary'));
  card.append(el('small', `原文依据：${item.evidence_quote}`, 'buffer-meta'));
  card.append(el('small', `重要度 ${Number(item.salience).toFixed(2)} · 成熟时间 ${date(item.earliest_at)} · 过期 ${date(item.expires_at)}`, 'buffer-meta'));
  if (item.decision_reason) {
    card.append(el('small', `状态说明：${item.decision_reason}`, 'buffer-meta'));
  }
  if (item.status === 'pending') {
    const btn = el('button', '暂不提起', 'subtle-button buffer-dismiss');
    btn.type = 'button';
    btn.addEventListener('click', async () => {
      await api(path(`/mind-buffer/${item.id}/dismiss`), { method: 'POST' });
      await loadResearch();
      toast('已抑制该条主动提及。');
    });
    card.append(btn);
  }
  return card;
}

async function loadResearch() {
  const [stats, changes, debug, buffer] = await Promise.all([
    api(path('/stats')),
    api(path('/changes')),
    api(path(`/sessions/${state.session.id}/debug`)),
    api(path('/mind-buffer')),
  ]);
  const counts = Object.fromEntries(stats.memories.map((item) => [item.status, item.count]));
  const values = [
    ['正在使用（活跃）', counts.active || 0],
    ['已归档（日常淡出）', counts.archived || 0],
    ['原始聊天消息', stats.messages.count],
    ['真实模型调用', stats.llm.calls],
  ];
  $('#statsGrid').replaceChildren(
    ...values.map(([label, value]) => {
      const node = el('div', '', 'stat');
      node.append(el('small', label), el('strong', String(value)));
      return node;
    }),
  );
  state.debug = debug;
  $('#contextText').textContent = debug?.memory_context || '本轮未注入跨会话记忆。';
  $('#contextMeta').textContent = debug
    ? `${strategies[debug.strategy]} · ${debug.memory_bytes} / ${debug.budget_bytes} 字节`
    : '暂无已完成对话';
  if (debug) {
    const pMode = personaLabels[debug.persona_mode] || '固定人格';
    const hits = debug.ai_ism_hits?.length ? `${debug.ai_ism_hits.join('、')}（${debug.rewritten ? '已触发改写' : '未改写'}）` : '未命中套话护栏';
    const fam = debug.familiarity;
    const sc = debug.retrieval_report?.suppressed_counts;
    const sampleNotes = (debug.retrieval_report?.suppressed_samples || [])
      .slice(0, 3)
      .map((s) => `${s.gate}: ${s.content}（${s.detail}）`)
      .join('；');
    const tl = debug.timeline_summary;
    const fpList = debug.timeline_footprints || [];
    const fpNotes = fpList
      .slice(-4)
      .map((fp) => `${fp.day_key}（${fp.vibe}）：${fp.summary}`)
      .join('；');
    const thoughtParts = [
      `管线模式：${pMode}`,
      debug.provider === 'api' ? `采样温度：${debug.temperature === null || debug.temperature === undefined ? '服务端默认' : debug.temperature}` : '',
      fam ? `相处阶段：${stageLabels[fam.stage] || fam.stage}（第 ${fam.distinct_active_days} 天 · 已完成 ${fam.completed_turns} 轮 · 默契 ${fam.confirmed_habits} / 观点 ${fam.agent_stances ?? 0}）` : '',
      debug.scene_label ? `特殊处理：${debug.scene_label} (${debug.scene})` : '',
      tl ? `三层时间轴：近窗跨会话 ${tl.near_messages || 0} 条（24h）｜ 中期每日脚印 ${tl.mid_days || 0} 天（1–14天）｜ 长期记忆 ${tl.long_memories || 0} 条` : (
        debug.cross_session_tail_ids?.length ? `跨窗短期衔接：已延续最近 ${debug.cross_session_tail_ids.length} 条同日对话` : ''
      ),
      fpNotes ? `中期画风脚印：${fpNotes}` : '',
      debug.agent_stance_ids?.length ? `余忆自身观点记录：本轮更新 ${debug.agent_stance_ids.length} 条` : '',
      sc ? `压制统计：低相关 ${sc.low_relevance || 0} ｜ 概率淡出 ${sc.episode_fade || 0} ｜ 会话冷却 ${sc.session_cooldown || 0} ｜ 预算裁剪 ${sc.budget_trimmed || 0}` : '',
      sampleNotes ? `本轮拦截示例：${sampleNotes}` : '',
      debug.provider === 'api' && debug.persona_mode === 'v2_banter' ? `AI味监测：${hits}` : '',
    ].filter(Boolean);
    $('#thoughtText').textContent = thoughtParts.join('\n');
  } else {
    $('#thoughtText').textContent = '暂无已完成对话';
  }
  $('#debugText').textContent = JSON.stringify(debug, null, 2);
  $('#clockStatus').textContent = `当前空间累计推进 ${stats.clock_days} 个模拟日 · 输入 Token：${stats.llm.input_tokens ?? 0} · 输出 Token：${stats.llm.output_tokens ?? 0}`;
  $('#mindBufferList').replaceChildren(...buffer.map((item) => bufferCardNode(item)));
  if (!buffer.length) $('#mindBufferList').append(el('p', '当前空间还没有记录到待跟进的未闭环事项。', 'muted'));
  $('#changeList').replaceChildren(...changes.map((change) => changeNode(change)));
  if (!changes.length) $('#changeList').append(el('p', '当前空间还没有产生记忆变化记录。', 'muted'));
}

async function openSettings() {
  state.settings = await api('/api/settings');
  $('#providerInput').value = state.settings.provider;
  $('#personaModeInput').value = personaLabels[state.settings.persona_mode] ? state.settings.persona_mode : 'v2_banter';
  $('#proactiveEnabledInput').checked = state.settings.proactive_enabled !== false;
  $('#baseUrlInput').value = state.settings.base_url;
  $('#modelInput').value = state.settings.model;
  $('#temperatureInput').value =
    state.settings.temperature === null || state.settings.temperature === undefined
      ? ''
      : String(state.settings.temperature);
  $('#apiKeyInput').value = '';
  $('#apiKeyInput').placeholder = state.settings.has_key ? '已保存密钥（留空保持不变）' : '填写 API 密钥；本地免密服务可留空';
  $('#embeddingBaseUrlInput').value = state.settings.embedding_base_url || '';
  $('#embeddingModelInput').value = state.settings.embedding_model || '';
  $('#embeddingApiKeyInput').value = '';
  $('#embeddingApiKeyInput').placeholder = state.settings.has_embedding_key ? '已保存专用密钥（留空保持不变）' : '留空则默认复用上方主密钥';
  $('#rememberKeyInput').checked = state.settings.remember_key;
  $('#jsonModeInput').checked = state.settings.json_mode;
  $('#apiFields').hidden = state.settings.provider !== 'api';
  $('#settingsFeedback').textContent = '';
  $('#settingsDialog').showModal();
}

async function saveSettings(test = false) {
  const key = $('#apiKeyInput').value;
  const embKey = $('#embeddingApiKeyInput').value;
  const rawTemp = $('#temperatureInput').value.trim();
  state.settings = await api('/api/settings', {
    method: 'PUT',
    body: JSON.stringify({
      provider: $('#providerInput').value,
      persona_mode: $('#personaModeInput').value,
      proactive_enabled: $('#proactiveEnabledInput').checked,
      base_url: $('#baseUrlInput').value.trim(),
      model: $('#modelInput').value.trim(),
      temperature: rawTemp === '' ? null : Number(rawTemp),
      api_key: key || null,
      embedding_base_url: $('#embeddingBaseUrlInput').value.trim(),
      embedding_model: $('#embeddingModelInput').value.trim(),
      embedding_api_key: embKey || null,
      remember_key: $('#rememberKeyInput').checked,
      json_mode: $('#jsonModeInput').checked,
    }),
  });
  renderProvider();
  $('#apiKeyInput').value = '';
  $('#embeddingApiKeyInput').value = '';
  if (test) {
    $('#settingsFeedback').textContent = '配置已保存，正在测试模型接口连通性…';
    const result = await api('/api/settings/test', { method: 'POST' });
    $('#settingsFeedback').textContent = result.message;
  } else {
    $('#settingsDialog').close();
    toast('模型配置已保存。');
  }
}

function handle(selector, event, callback) {
  $(selector).addEventListener(event, async (e) => {
    try {
      await callback(e);
    } catch (error) {
      toast(error.message, true);
    }
  });
}

for (const button of document.querySelectorAll('[data-view]')) {
  button.addEventListener('click', () => showView(button.dataset.view));
}
for (const button of document.querySelectorAll('[data-close]')) {
  button.addEventListener('click', () => $('#' + button.dataset.close).close());
}
for (const button of document.querySelectorAll('[data-prompt]')) {
  button.addEventListener('click', () => {
    $('#messageInput').value = button.dataset.prompt;
    autoResizeInput();
    $('#messageInput').focus();
  });
}

handle('#workspaceTrigger', 'click', (e) => {
  e.stopPropagation();
  const pop = $('#workspacePopover');
  const willOpen = pop.hidden;
  pop.hidden = !willOpen;
  $('#workspaceTrigger').setAttribute('aria-expanded', String(willOpen));
});
document.addEventListener('click', (e) => {
  if (!e.target.closest('.workspace-switcher')) closeWorkspacePopover();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeWorkspacePopover();
});

handle('#workspaceSelect', 'change', (e) => selectWorkspace(e.target.value));
handle('#newSession', 'click', newSession);
handle('#userNewSession', 'click', newSession);
handle('#modeToggleButton', 'click', () => {
  setMode(state.mode === 'dev' ? 'user' : 'dev');
});
handle('#sendButton', 'click', send);
$('#messageInput').addEventListener('input', autoResizeInput);
handle('#messageInput', 'keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    return send();
  }
});
handle('#memorySearch', 'input', renderMemories);
handle('#memoryFilter', 'change', renderMemories);
handle('#openSettings', 'click', openSettings);
handle('#bannerSettings', 'click', openSettings);
handle('#providerInput', 'change', () => {
  $('#apiFields').hidden = $('#providerInput').value !== 'api';
});
handle('#settingsForm', 'submit', async (e) => {
  e.preventDefault();
  try {
    await saveSettings();
  } catch (error) {
    $('#settingsFeedback').textContent = error.message;
  }
});
handle('#testConnection', 'click', async () => {
  const button = $('#testConnection');
  button.disabled = true;
  try {
    await saveSettings(true);
  } catch (error) {
    $('#settingsFeedback').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
handle('#addWorkspace', 'click', () => {
  closeWorkspacePopover();
  $('#workspaceName').value = '';
  $('#workspaceDialog').showModal();
});
handle('#workspaceForm', 'submit', async (e) => {
  e.preventDefault();
  const workspace = await api('/api/workspaces', {
    method: 'POST',
    body: JSON.stringify({ name: $('#workspaceName').value.trim(), strategy: $('#strategyInput').value }),
  });
  state.workspaces.push(workspace);
  $('#workspaceDialog').close();
  await selectWorkspace(workspace.id);
});
handle('#memoryEditForm', 'submit', async (e) => {
  e.preventDefault();
  await api(path(`/memories/${state.detail.memory.id}`), {
    method: 'PATCH',
    body: JSON.stringify({
      content: $('#detailContent').value.trim(),
      importance: Number($('#detailImportance').value),
      status: $('#detailStatus').value,
    }),
  });
  $('#memoryDialog').close();
  await loadMemories();
  toast('记忆卡片已修订，后续对话将采用更新后的内容。');
});
handle('#detailImportance', 'input', () => {
  $('#importanceValue').textContent = Number($('#detailImportance').value).toFixed(2);
});
handle('#deleteMemory', 'click', async () => {
  if (!confirm('删除这张记忆卡片及其关联和变化记录？原始聊天、历史回复与调试快照仍会保留。')) return;
  await api(path(`/memories/${state.detail.memory.id}`), { method: 'DELETE' });
  $('#memoryDialog').close();
  await loadMemories();
  toast('记忆卡片已删除。');
});
handle('#maintenanceButton', 'click', async () => {
  const result = await api(path('/maintenance'), {
    method: 'POST',
    body: JSON.stringify({ advance_days: Number($('#advanceDays').value) }),
  });
  state.workspace.clock_days = result.clock_days;
  await loadResearch();
  await loadMemories();
  toast(`生命周期维护完成，新增归档 ${result.archived.length} 条记忆。`);
});
handle('#proactiveCheckButton', 'click', () => checkProactive(true));
handle('#demoButton', 'click', async () => {
  if (state.busy) return;
  lock(true);
  try {
    const result = await api('/api/demo', { method: 'POST' });
    state.workspaces.push(result.workspace);
    await selectWorkspace(result.workspace.id, result.session.id, true);
    $('#messageInput').value = result.suggested_message;
    autoResizeInput();
    $('#messageInput').focus();
    toast(result.notice);
  } finally {
    lock(false);
  }
});

(async function init() {
  try {
    const location = new URL(window.location.href);
    const initialMode = location.searchParams.get('mode') === 'dev' ? 'dev' : 'user';
    setMode(initialMode, false);
    [state.workspaces, state.settings] = await Promise.all([api('/api/workspaces'), api('/api/settings')]);
    renderModeCopy();
    const defaultSpace =
      location.searchParams.get('space') ||
      (initialMode === 'user'
        ? (state.workspaces.find((w) => !w.name.includes('演示') && !w.name.includes('接口验证')) || state.workspaces[0]).id
        : state.workspaces[0].id);
    await selectWorkspace(defaultSpace, location.searchParams.get('chat'));
  } catch (error) {
    toast(`本地服务未能加载：${error.message}`, true);
  }
})();
