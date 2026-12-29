const $ = (selector) => document.querySelector(selector);
const I18N = window.YUYI_I18N;
const LANG_STORAGE_KEY = 'yuyi_lang';
const THEME_STORAGE_KEY = 'yuyi_theme';
const SKIN_STORAGE_KEY = 'yuyi_skin';
const smallScreen = window.matchMedia('(max-width: 760px)');
const DEFAULT_SESSION_TITLES = new Set(['新的聊天', 'New Chat', '新しいチャット']);

const state = {
  lang: 'zh',
  theme: 'light',
  mode: 'user',
  view: 'chat',
  workspace: null,
  lastWorkspaceId: null,
  session: null,
  workspaces: [],
  sessions: [],
  memories: [],
  settings: {},
  debug: null,
  inspectedTurnId: null,
  lastProactive: null,
  busy: false,
  detail: null,
  retry: null,
  historyMode: 'auto',
  inFlight: new Map(),
};

function renderHistoryModeControls() {
  const bar = $('#turnControlBar');
  if (!bar) return;
  bar.hidden = state.workspace?.strategy === 'none';
  for (const btn of bar.querySelectorAll('[data-history-mode]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.historyMode === state.historyMode));
  }
  const hint = $('#historyModeHint');
  if (!hint) return;
  if (state.historyMode === 'no_past_mention') {
    hint.textContent = tr('turn_hint_no_past');
    hint.hidden = false;
  } else if (state.historyMode === 'current_only') {
    hint.textContent = tr('turn_hint_current_only');
    hint.hidden = false;
  } else {
    hint.textContent = '';
    hint.hidden = true;
  }
}

function setHistoryMode(nextMode) {
  state.historyMode = state.historyMode === nextMode ? 'auto' : (nextMode || 'auto');
  renderHistoryModeControls();
}

let toastTimer;
let pendingOperations = 0;
let sessionLoadSeq = 0;

function setSkin(next, persist = true) {
  const skin = next === 'mono' ? 'mono' : 'blue';
  document.documentElement.dataset.skin = skin;
  for (const item of document.querySelectorAll('button[data-skin]')) {
    item.setAttribute('aria-pressed', String(item.dataset.skin === skin));
  }
  if (persist) {
    try { localStorage.setItem(SKIN_STORAGE_KEY, skin); } catch { /* private window */ }
    const url = new URL(window.location.href);
    url.searchParams.delete('skin');
    history.replaceState(null, '', url);
  }
}

function setSidebar(open) {
  const mobile = smallScreen.matches;
  document.body.classList.toggle('sidebar-open', open);
  $('#sidebarShade').hidden = !open || !mobile;
  $('#sidebarToggle').setAttribute('aria-expanded', String(open));
  $('#sidebar').inert = !open;
  $('main').inert = open && mobile;
  if (!open) closeWorkspacePopover();
}

function setPopover(id, open) {
  const button = $('#' + id);
  $('#' + button.getAttribute('aria-controls')).hidden = !open;
  button.setAttribute('aria-expanded', String(open));
}

function setTheme(nextTheme, persist = true) {
  state.theme = nextTheme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = state.theme;
  if (persist) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, state.theme);
    } catch {
      // ignore storage errors
    }
    const url = new URL(window.location.href);
    url.searchParams.delete('theme');
    history.replaceState(null, '', url);
  }
  const btn = $('#themeToggleButton');
  if (btn) {
    const label = state.theme === 'dark' ? tr('theme_to_light') : tr('theme_to_dark');
    btn.title = label;
    btn.setAttribute('aria-label', label);
    btn.setAttribute('aria-pressed', String(state.theme === 'dark'));
  }
}

function svgIcon(kind) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('aria-hidden', 'true');
  svg.classList.add('action-icon');

  const add = (tag, attrs) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    svg.append(node);
  };

  if (kind === 'bubble') {
    add('path', { d: 'M14.2 7.6a6 6 0 0 1-6.3 5.8 7 7 0 0 1-2.5-.5L2 14l.9-3.2a5.5 5.5 0 0 1-1-3.2 6 6 0 0 1 6.2-5.8 6 6 0 0 1 6.1 5.8Z', stroke: 'currentColor', 'stroke-width': '1.25', 'stroke-linejoin': 'round' });
  } else if (kind === 'copy') {
    add('rect', { x: '5.5', y: '5.5', width: '7.5', height: '7.5', rx: '1.6', stroke: 'currentColor', 'stroke-width': '1.4' });
    add('path', { d: 'M3.5 10.5H3.2A1.2 1.2 0 0 1 2 9.3V3.2A1.2 1.2 0 0 1 3.2 2H9.3A1.2 1.2 0 0 1 10.5 3.2V3.5', stroke: 'currentColor', 'stroke-width': '1.4', 'stroke-linecap': 'round' });
  } else if (kind === 'check') {
    add('path', { d: 'M3.2 8.4L6.4 11.6L12.8 4.8', stroke: 'currentColor', 'stroke-width': '1.65', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
  } else if (kind === 'retry') {
    add('path', { d: 'M13.2 8A5.2 5.2 0 0 1 4.2 11.5M2.8 8A5.2 5.2 0 0 1 11.8 4.5', stroke: 'currentColor', 'stroke-width': '1.45', 'stroke-linecap': 'round' });
    add('path', { d: 'M11.9 2.5V4.8H9.6M4.1 13.5V11.2H6.4', stroke: 'currentColor', 'stroke-width': '1.45', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
  }
  return svg;
}

async function copyText(text, button = null) {
  const raw = text || '';
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(raw);
    } else {
      throw new Error('clipboard unavailable');
    }
  } catch {
    const ta = document.createElement('textarea');
    ta.value = raw;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.append(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  }
  if (button) {
    button.replaceChildren(svgIcon('check'));
    button.title = tr('msg_copied');
    button.setAttribute('aria-label', tr('msg_copied'));
    button.classList.add('copied');
    clearTimeout(button._copyTimer);
    button._copyTimer = setTimeout(() => {
      button.replaceChildren(svgIcon('copy'));
      button.title = tr('msg_copy');
      button.setAttribute('aria-label', tr('msg_copy'));
      button.classList.remove('copied');
    }, 1500);
  }
}

function tr(key, params = null) {
  return I18N.t(state.lang, key, params);
}

function trMap(group, key, fallback = '') {
  return I18N.mapLabel(state.lang, group, key, fallback);
}

function formatSessionTitle(title) {
  if (!title || DEFAULT_SESSION_TITLES.has(title)) {
    return tr('default_session_title');
  }
  return title;
}

function applyStaticI18n() {
  document.documentElement.lang = I18N.HTML_LANGS[state.lang] || 'zh-CN';
  document.title = tr('page_title_doc');

  for (const node of document.querySelectorAll('[data-i18n]')) {
    node.textContent = tr(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll('[data-i18n-placeholder]')) {
    node.placeholder = tr(node.dataset.i18nPlaceholder);
  }
  for (const node of document.querySelectorAll('[data-i18n-title]')) {
    node.title = tr(node.dataset.i18nTitle);
  }
  for (const node of document.querySelectorAll('[data-i18n-aria]')) {
    node.setAttribute('aria-label', tr(node.dataset.i18nAria));
  }
  for (const node of document.querySelectorAll('[data-i18n-prompt]')) {
    node.dataset.prompt = tr(node.dataset.i18nPrompt);
  }
  for (const btn of document.querySelectorAll('.lang-btn')) {
    const active = btn.dataset.lang === state.lang;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
}

function setLang(nextLang, syncUrl = true) {
  state.lang = I18N.normalizeLang(nextLang);
  try {
    localStorage.setItem(LANG_STORAGE_KEY, state.lang);
  } catch {
    // ignore storage errors in private contexts
  }
  applyStaticI18n();
  setTheme(state.theme, false);
  if (syncUrl) {
    const location = new URL(window.location.href);
    if (state.lang === 'zh') {
      location.searchParams.delete('lang');
    } else {
      location.searchParams.set('lang', state.lang);
    }
    window.history.replaceState(null, '', location);
  }
  renderModeCopy();
  if (state.workspace) {
    renderWorkspace();
    renderSessions();
    renderMemories();
    if (state.view === 'memories') {
      loadProfile().catch(error => toast(error.message, true));
      loadHolistic().catch(error => toast(error.message, true));
    }
    renderTurnNote();
    updateHeaderTitle(state.view);
    for (const node of document.querySelectorAll('.message.assistant .message-name')) {
      node.textContent = tr('brand_name');
    }
    for (const node of document.querySelectorAll('.proactive-tag')) {
      node.textContent = tr('proactive_tag');
    }
    for (const node of document.querySelectorAll('.memory-trace-chip')) {
      const count = node.dataset.memCount;
      if (count) node.textContent = tr('trace_chip', { n: count });
    }
    for (const node of document.querySelectorAll('.msg-action-btn[data-action="copy"]')) {
      const lbl = node.classList.contains('copied') ? tr('msg_copied') : tr('msg_copy');
      node.title = lbl;
      node.setAttribute('aria-label', lbl);
    }
    for (const node of document.querySelectorAll('.msg-action-btn[data-action="retry"]')) {
      const isFailed = node.classList.contains('retry-failed');
      const lbl = isFailed ? tr('msg_retry_failed') : tr('msg_retry');
      node.title = lbl;
      node.setAttribute('aria-label', lbl);
      const labelSpan = node.querySelector('.retry-label');
      if (labelSpan) labelSpan.textContent = tr('msg_retry');
    }
    if (state.view === 'research') {
      loadResearch().catch((error) => toast(error.message, true));
    }
    if ($('#memoryDialog')?.open && state.detail?.memory?.id) {
      openMemory(state.detail.memory.id).catch((error) => toast(error.message, true));
    }
  } else {
    updateHeaderTitle(state.view);
  }
}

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
    throw new Error(typeof data.detail === 'string' ? data.detail : tr('err_bad_request'));
  }
  return data;
}

function path(suffix) {
  return `/api/workspaces/${state.workspace.id}${suffix}`;
}

function date(value) {
  const locale = I18N.LOCALES[state.lang] || 'zh-CN';
  return value
    ? new Date(value).toLocaleString(locale, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
    : tr('time_unknown');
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

function syncComposerState() {
  const activeGenerating = Boolean(state.session && state.inFlight.has(state.session.id));
  const inputDisabled = state.busy || activeGenerating;
  const input = $('#messageInput');
  const sendBtn = $('#sendButton');
  if (input) input.disabled = inputDisabled;
  if (sendBtn) sendBtn.disabled = inputDisabled;
  $('#emojiToggle').disabled = inputDisabled;
  if (inputDisabled) setPopover('emojiToggle', false);
}

function lock(busy) {
  pendingOperations = Math.max(0, pendingOperations + (busy ? 1 : -1));
  state.busy = pendingOperations > 0;
  for (const selector of ['#newSession', '#userNewSession', '#workspaceTrigger', '#addWorkspace', '#demoButton']) {
    const node = $(selector);
    if (node) node.disabled = state.busy;
  }
  syncComposerState();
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
    $('#pageTitle').textContent = tr('nav_memories');
  } else if (view === 'research') {
    $('#pageTitle').textContent = tr('nav_research');
  } else {
    const raw = state.session?.title;
    const sessTitle = raw && !DEFAULT_SESSION_TITLES.has(raw) ? raw : tr('header_chat_title');
    $('#pageTitle').textContent = sessTitle;
  }
}

function showView(view, options = {}) {
  const { keepInspectedTurn = false } = options;
  if (view === 'research' && !keepInspectedTurn) {
    state.inspectedTurnId = null;
  }
  state.view = view;
  if (smallScreen.matches) setSidebar(false);
  setPopover('appearanceButton', false);
  setPopover('emojiToggle', false);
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
  const demo = state.workspace?.demo_only || state.settings.provider === 'demo';
  const isDev = state.mode === 'dev';
  if (isDev) {
    $('#providerStatus').textContent = demo ? tr('provider_dev_demo') : state.settings.model || tr('provider_dev_connected');
    $('#providerSubLabel').textContent = tr('provider_dev_sub');
    $('#demoBannerText').textContent = tr('banner_dev_demo');
    $('#bannerSettings').textContent = tr('banner_dev_btn');
  } else {
    $('#providerStatus').textContent = demo ? tr('provider_user_demo') : tr('provider_user_online');
    $('#providerSubLabel').textContent = demo ? tr('provider_user_sub_demo') : state.settings.model || tr('provider_user_sub_online');
    $('#demoBannerText').textContent = tr('banner_user_demo');
    $('#bannerSettings').textContent = tr('banner_user_btn');
  }
  if (state.workspace?.demo_only) {
    $('#demoBannerText').textContent = tr('sample_only');
    $('#bannerSettings').textContent = tr('leave_sample');
  }
  $('#demoBanner').hidden = !demo || !isDev;
  $('#footAction').hidden = !demo || isDev;
  $('#footAction').textContent = $('#bannerSettings').textContent;
  $('.status-dot').classList.toggle('connected', !demo);
}

function renderModeCopy() {
  const isDev = state.mode === 'dev';
  $('#brandSubtitle').textContent = isDev ? tr('brand_sub_dev') : tr('brand_sub_user');
  $('#modeToggleLabel').textContent = isDev ? tr('mode_to_user') : tr('mode_to_dev');
  if (isDev && state.workspace) {
    $('#composerHint').textContent =
      state.workspace.strategy === 'none'
        ? tr('composer_hint_dev_none')
        : tr('composer_hint_dev_mem');
    $('#composerFootnoteText').textContent = tr('composer_foot_dev');
  } else {
    $('#composerHint').textContent = tr('composer_hint_user');
    $('#composerFootnoteText').textContent = tr(state.workspace?.demo_only || state.settings.provider === 'demo' ? 'composer_demo' : 'composer_foot_user');
  }
  renderProvider();
}

function setMode(nextMode, syncUrl = true) {
  state.mode = nextMode === 'dev' ? 'dev' : 'user';
  document.body.dataset.mode = state.mode;
  setPopover('appearanceButton', false);
  resetSessionSearch();
  if (smallScreen.matches && state.mode === 'dev') setSidebar(true);
  closeWorkspacePopover();
  if (state.mode === 'user' && !$('#researchView').hidden) {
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
  $('#openProfile').hidden = !['lifecycle', 'holistic'].includes(state.workspace.strategy);
  renderHistoryModeControls();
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
      el('span', trMap('strategy', workspace.strategy, workspace.strategy), 'ws-option-sub'),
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
      delBtn.title = tr('del_ws_title', { name: workspace.name });
      delBtn.setAttribute('aria-label', tr('del_ws_title', { name: workspace.name }));
      delBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (!confirm(tr('del_ws_confirm', { name: workspace.name }))) return;
        try {
          await api(`/api/workspaces/${workspace.id}`, { method: 'DELETE' });
          state.workspaces = state.workspaces.filter((w) => w.id !== workspace.id);
          closeWorkspacePopover();
          if (state.workspace.id === workspace.id) {
            await selectWorkspace(state.workspaces[0].id);
          } else {
            renderWorkspace();
          }
          toast(tr('del_ws_done', { name: workspace.name }));
        } catch (error) {
          toast(error.message, true);
        }
      });
      row.append(delBtn);
    }
    optionsBox.append(row);
  }

  $('#workspaceCurrentName').textContent = state.workspace.name;
  $('#strategyBadge').textContent = trMap('strategy', state.workspace.strategy, state.workspace.strategy);
  $('#exportLink').href = path('/export');
  renderModeCopy();
}

async function selectWorkspace(id, selectedSession, keepInput = false) {
  lock(true);
  try {
    if (state.workspace && !state.workspace.demo_only) state.lastWorkspaceId = state.workspace.id;
    state.workspace = state.workspaces.find((item) => item.id === id) || state.workspaces[0];
    state.historyMode = 'auto';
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
  const keyword = $('#sessionFilter').value.trim().toLocaleLowerCase();
  for (const session of state.sessions) {
    const isActive = state.session && session.id === state.session.id;
    const isGenerating = state.inFlight.has(session.id);
    const displayTitle = formatSessionTitle(session.title);
    if (keyword && !displayTitle.toLocaleLowerCase().includes(keyword)) continue;
    const row = el('div', '', `session-row${isActive ? ' active' : ''}${isGenerating ? ' generating' : ''}`);
    row.dataset.sessionId = session.id;

    const button = el('button', '', `session-item${isActive ? ' active' : ''}`);
    button.type = 'button';
    button.title = isGenerating ? `${displayTitle} · ${tr('session_generating_tip')}` : displayTitle;
    button.append(isGenerating ? el('span', '', 'session-dot') : svgIcon('bubble'), el('span', displayTitle, 'session-title'));
    button.addEventListener('click', () => {
      if (!state.busy) selectSession(session.id).catch((error) => toast(error.message, true));
    });

    const delBtn = el('button', '×', 'session-delete');
    delBtn.type = 'button';
    delBtn.title = tr('del_sess_title', { title: displayTitle });
    delBtn.setAttribute('aria-label', tr('del_sess_title', { title: displayTitle }));
    delBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      if (!state.busy && !state.inFlight.has(session.id)) {
        deleteSession(session).catch((error) => toast(error.message, true));
      }
    });

    row.append(button, delBtn);
    list.append(row);
  }
  if (keyword && !list.childElementCount) list.append(el('p', tr('no_chat'), 'no-chat'));
}

function resetSessionSearch() {
  $('#sessionFilter').value = '';
  setPopover('searchSessions', false);
  renderSessions();
}

async function deleteSession(session) {
  const displayTitle = formatSessionTitle(session.title);
  const ok = window.confirm(tr('del_sess_confirm', { title: displayTitle }));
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
  const extra = res.removed_orphan_memories > 0 ? tr('del_sess_extra', { n: res.removed_orphan_memories }) : '';
  const rebuild = res.vectors_invalidated ? ' ' + tr('vector_notice', { n: res.vectors_invalidated }) : '';
  toast(tr('del_sess_done', { title: displayTitle, extra }) + rebuild);
}

function pendingStatusText(isRetry = false) {
  if (isRetry) return tr('msg_retrying');
  return state.mode === 'user'
    ? tr('pending_user')
    : state.workspace?.demo_only || state.settings.provider === 'demo'
      ? tr('pending_demo')
      : tr('pending_api');
}

function buildMessageActions(message, options = {}) {
  const actions = el('div', '', `message-actions${message.turn_status === 'failed' ? ' has-failed' : ''}`);

  const copyBtn = el('button', '', 'msg-action-btn msg-icon-btn');
  copyBtn.type = 'button';
  copyBtn.dataset.action = 'copy';
  copyBtn.title = tr('msg_copy');
  copyBtn.setAttribute('aria-label', tr('msg_copy'));
  copyBtn.append(svgIcon('copy'));
  copyBtn.addEventListener('click', () => copyText(message.content, copyBtn));
  actions.append(copyBtn);

  const turnId = options.turnId ?? message.turn_id ?? null;
  const isFailedUser = message.role === 'user' && message.turn_status === 'failed' && message.can_retry !== false;
  const canRetryAssistant = message.role === 'assistant' && Boolean(options.canRetry ?? message.can_retry) && Boolean(turnId);

  if (isFailedUser) {
    const retryBtn = el('button', '', 'msg-action-btn retry-failed');
    retryBtn.type = 'button';
    retryBtn.dataset.action = 'retry';
    retryBtn.title = tr('msg_retry_failed');
    retryBtn.setAttribute('aria-label', tr('msg_retry_failed'));
    retryBtn.append(svgIcon('retry'), el('span', tr('msg_retry'), 'retry-label'));
    retryBtn.addEventListener('click', () => {
      retryTurn({
        turnId,
        content: message.content,
        requestId: message.failed_turn_request_id || message.request_id,
        historyMode: message.history_mode,
        isFailedUser: true,
      }).catch((error) => toast(error.message, true));
    });
    actions.append(retryBtn);
  } else if (canRetryAssistant) {
    const retryBtn = el('button', '', 'msg-action-btn msg-icon-btn');
    retryBtn.type = 'button';
    retryBtn.dataset.action = 'retry';
    retryBtn.title = tr('msg_retry');
    retryBtn.setAttribute('aria-label', tr('msg_retry'));
    retryBtn.append(svgIcon('retry'));
    retryBtn.addEventListener('click', () => {
      retryTurn({ turnId, isFailedUser: false }).catch((error) => toast(error.message, true));
    });
    actions.append(retryBtn);
  }

  return actions;
}

function messageNode(message, options = {}) {
  const pending = Boolean(options.pending);
  const usedMemoriesCount = options.usedMemoriesCount ?? message.used_memories_count ?? 0;
  const turnId = options.turnId ?? message.turn_id ?? null;
  const node = el('article', '', `message ${message.role}${pending ? ' pending' : ''}`);
  if (message.id) node.dataset.messageId = message.id;
  if (turnId) node.dataset.turnId = turnId;
  if (message.role === 'assistant') {
    const avatar = el('div', '', 'avatar');
    avatar.setAttribute('aria-hidden', 'true');
    node.append(avatar);
  }
  const body = el('div', '', 'message-body');
  if (message.role === 'assistant') {
    body.append(el('div', tr('brand_name'), 'message-name'));
  }
  const contentBox = el('div', '', 'message-content');
  if (pending) {
    const row = el('div', '', 'thinking-row');
    const dots = el('span', '', 'thinking-dots');
    dots.append(el('i'), el('i'), el('i'));
    row.append(dots, el('span', message.content));
    contentBox.append(row);
    body.append(contentBox);
    node.append(body);
    return node;
  }
  if (message.role === 'assistant') {
    renderAssistantContent(contentBox, message.content);
    body.append(contentBox);
    if ((message.request_id || '').startsWith('proactive:')) {
      body.append(el('span', tr('proactive_tag'), 'proactive-tag dev-only'));
    }
    if (turnId) {
      const chip = el('button', tr('trace_chip', { n: usedMemoriesCount }), 'memory-trace-chip dev-only');
      chip.type = 'button';
      chip.dataset.memCount = String(usedMemoriesCount);
      if (turnId) chip.dataset.turnId = turnId;
      chip.addEventListener('click', () => {
        state.inspectedTurnId = turnId || null;
        showView('research', { keepInspectedTurn: Boolean(turnId) });
      });
      body.append(chip);
    }
    body.append(buildMessageActions(message, options));
    node.append(body);
    return node;
  }
  contentBox.textContent = message.content;
  body.append(contentBox);
  body.append(buildMessageActions(message, options));
  node.append(body);
  return node;
}

function renderSessionMessages(messages, sessionId) {
  const nodes = messages.map((item) => messageNode(item));
  const flight = state.inFlight.get(sessionId);
  if (flight) {
    const alreadyInDb =
      flight.mode === 'retry' ||
      messages.some((m) => m.role === 'user' && (m.request_id === flight.requestId || m.content === flight.content && m === messages[messages.length - 1]));
    if (!alreadyInDb && flight.content) {
      nodes.push(messageNode({ role: 'user', content: flight.content }));
    }
    nodes.push(messageNode({ role: 'assistant', content: pendingStatusText(flight.mode === 'retry') }, { pending: true }));
  }
  $('#messages').replaceChildren(...nodes);
  syncChatEmptyState(nodes.length > 0);
  $('#messages').scrollTop = $('#messages').scrollHeight;
}

function syncChatEmptyState(hasMessages) {
  $('#chatView').classList.toggle('is-empty', !hasMessages);
  $('#emptyChat').hidden = hasMessages;
  $('#messages').hidden = !hasMessages;
}

async function selectSession(id, keepInput = false) {
  const seq = ++sessionLoadSeq;
  if (state.session?.id !== id) {
    state.historyMode = 'auto';
    renderHistoryModeControls();
  }
  state.session = state.sessions.find((item) => item.id === id) || state.sessions[0];
  state.inspectedTurnId = null;
  state.retry = null;
  if (!keepInput) clearComposerInput();
  const location = new URL(window.location.href);
  location.searchParams.set('space', state.workspace.id);
  location.searchParams.set('chat', state.session.id);
  window.history.replaceState(null, '', location);
  renderSessions();
  syncComposerState();
  showView('chat');

  const wid = state.workspace.id;
  const sid = state.session.id;
  const [messages, debug] = await Promise.all([
    api(`/api/workspaces/${wid}/sessions/${sid}/messages`),
    api(`/api/workspaces/${wid}/sessions/${sid}/debug`),
  ]);
  if (seq !== sessionLoadSeq || state.workspace?.id !== wid || state.session?.id !== sid) {
    return;
  }
  state.debug = debug;
  renderSessionMessages(messages, sid);
  renderTurnNote();
  syncComposerState();
  if (!state.inFlight.has(sid)) {
    checkProactive(false).catch(() => {});
    checkDigitalLife(false).catch(() => {});
  }
}

async function checkDigitalLife(force = false) {
  if (!state.workspace) return;
  if (state.workspace.demo_only) {
    if (force) toast(tr('sample_only'));
    return;
  }
  if (!force && (state.workspace.strategy === 'none' || !state.settings.digital_life_enabled)) return;
  const wid = state.workspace.id;
  const res = await api(`/api/workspaces/${wid}/digital-life/refresh`, {
    method: 'POST',
    body: JSON.stringify({ force }),
  });
  if (state.workspace?.id !== wid) return;
  if ($('#digitalLifeStatus') && res.reason) {
    $('#digitalLifeStatus').textContent = res.reason;
  }
  if (force) {
    toast(res.reason || tr('dlife_refreshed'), res.action === 'FAILED');
    if ($('#researchView') && !$('#researchView').hidden) {
      await loadResearch();
    }
  }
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
    $('#proactiveStatus').textContent = tr('proactive_status_fmt', { action: res.action, reason: res.reason });
  }
  if (res.action === 'SPEAK' && res.message) {
    if (state.session?.id === sid && !$(`[data-message-id="${res.message.id}"]`)) {
      syncChatEmptyState(true);
      $('#messages').append(messageNode(res.message));
      $('#messages').scrollTop = $('#messages').scrollHeight;
    }
    state.sessions = await api(path('/sessions'));
    renderSessions();
    if (manual) toast(tr('proactive_toast_speak'));
  } else if (manual) {
    toast(tr('proactive_toast_silent', { reason: res.reason }));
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
    $('#turnNote').textContent = tr('turn_note_demo');
    return;
  }
  const persona = trMap('persona', state.debug.persona_mode, tr('turn_note_fixed'));
  const modeTag = state.debug.scene_label ? `${persona} [${state.debug.scene_label}]` : persona;
  const rewriteTag = state.debug.rewritten ? tr('turn_note_rewritten') : '';
  $('#turnNote').textContent = tr('turn_note_fmt', { model: state.debug.model, mode: modeTag, rewrite: rewriteTag });
}

async function newSession() {
  if (state.busy) return;
  resetSessionSearch();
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

async function finalizeBackgroundChat(wid, sid, result, error = null) {
  state.inFlight.delete(sid);
  const sameWorkspace = state.workspace?.id === wid;
  const sameSession = sameWorkspace && state.session?.id === sid;

  if (sameWorkspace) {
    try {
      state.sessions = await api(`/api/workspaces/${wid}/sessions`);
      if (sameSession) {
        state.session = state.sessions.find((s) => s.id === sid) || state.session;
      }
      renderSessions();
      await loadMemories();
    } catch {
      renderSessions();
    }
  } else {
    renderSessions();
  }

  if (error) {
    toast(tr('send_failed', { msg: error.message }), true);
  } else if (result?.debug?.warnings?.length) {
    toast(result.debug.warnings.join('\n'), true);
  }

  if (sameSession) {
    try {
      const [messages, debug] = await Promise.all([
        api(`/api/workspaces/${wid}/sessions/${sid}/messages`),
        api(`/api/workspaces/${wid}/sessions/${sid}/debug`),
      ]);
      if (state.workspace?.id === wid && state.session?.id === sid) {
        state.debug = result?.debug || debug;
        renderSessionMessages(messages, sid);
        renderTurnNote();
        updateHeaderTitle(state.view);
        if (state.view === 'research') {
          await loadResearch();
        }
      }
    } catch {
      // ignore reload race
    }
    syncComposerState();
    if (state.view === 'chat') $('#messageInput').focus();
  } else {
    syncComposerState();
  }
}

async function send() {
  if (state.busy || !state.session || state.inFlight.has(state.session.id)) return;
  const content = $('#messageInput').value.trim();
  if (!content) return;
  const requestId = state.retry?.content === content ? state.retry.requestId : crypto.randomUUID();
  const currentWorkspace = state.workspace.id;
  const currentSession = state.session.id;
  const historyMode = state.historyMode || 'auto';

  clearComposerInput();
  state.historyMode = 'auto';
  renderHistoryModeControls();
  state.retry = null;
  state.inFlight.set(currentSession, {
    workspaceId: currentWorkspace,
    sessionId: currentSession,
    requestId,
    content,
    mode: 'chat',
  });
  syncComposerState();
  renderSessions();
  syncChatEmptyState(true);

  const userNode = messageNode({ role: 'user', content });
  const pendingNode = messageNode({ role: 'assistant', content: pendingStatusText(false) }, { pending: true });
  $('#messages').append(userNode, pendingNode);
  $('#messages').scrollTop = $('#messages').scrollHeight;

  try {
    const result = await api(`/api/workspaces/${currentWorkspace}/sessions/${currentSession}/chat`, {
      method: 'POST',
      body: JSON.stringify({ content, request_id: requestId, history_mode: historyMode }),
    });
    await finalizeBackgroundChat(currentWorkspace, currentSession, result, null);
  } catch (error) {
    await finalizeBackgroundChat(currentWorkspace, currentSession, null, error);
  }
}

async function retryTurn({ turnId, content = '', requestId = '', isFailedUser = false, historyMode }) {
  if (state.busy || !state.workspace || !state.session) return;
  const currentWorkspace = state.workspace.id;
  const currentSession = state.session.id;
  if (state.inFlight.has(currentSession)) return;

  state.inFlight.set(currentSession, {
    workspaceId: currentWorkspace,
    sessionId: currentSession,
    requestId: requestId || crypto.randomUUID(),
    content,
    mode: 'retry',
    turnId,
  });
  syncComposerState();
  renderSessions();

  if (state.session?.id === currentSession) {
    if (!isFailedUser && turnId) {
      const prevAssistant = document.querySelector(`.message.assistant[data-turn-id="${turnId}"]`);
      if (prevAssistant) prevAssistant.remove();
    } else if (isFailedUser) {
      const failedBtn = document.querySelector('.msg-action-btn.retry-failed');
      if (failedBtn) failedBtn.remove();
    }
    const pendingNode = messageNode({ role: 'assistant', content: pendingStatusText(true) }, { pending: true });
    $('#messages').append(pendingNode);
    $('#messages').scrollTop = $('#messages').scrollHeight;
  }

  try {
    let result;
    if (turnId) {
      result = await api(`/api/workspaces/${currentWorkspace}/sessions/${currentSession}/turns/${turnId}/retry`, {
        method: 'POST',
      });
    } else {
      result = await api(`/api/workspaces/${currentWorkspace}/sessions/${currentSession}/chat`, {
        method: 'POST',
        body: JSON.stringify({ content, request_id: requestId || crypto.randomUUID(),
          history_mode: historyMode || 'current_only' }),
      });
    }
    await finalizeBackgroundChat(currentWorkspace, currentSession, result, null);
  } catch (error) {
    await finalizeBackgroundChat(currentWorkspace, currentSession, null, error);
  }
}

async function loadMemories() {
  const wid = state.workspace.id;
  const fetches = [api(path('/memories'))];
  if (state.workspace?.strategy === 'summary') fetches.push(api('/api/workspaces'));
  const [memories, workspaces] = await Promise.all(fetches);
  if (state.workspace?.id !== wid) return;
  state.memories = memories;
  if (workspaces) {
    state.workspaces = workspaces;
    state.workspace = workspaces.find((w) => w.id === state.workspace?.id) || state.workspace;
  }
  $('#memoryCount').textContent = state.memories.filter((item) => item.status === 'active').length;
  renderMemories();
  await Promise.all([loadProfile(), loadHolistic()]);
}

let profileSeq = 0;
async function loadProfile() {
  const seq = ++profileSeq;
  const wid = state.workspace.id;
  const panel = $('#profilePanel');
  if (state.workspace.strategy !== 'lifecycle') {
    panel.hidden = true;
    return;
  }
  const data = await api(path('/profile'));
  if (state.workspace?.id !== wid || seq !== profileSeq) return;
  panel.hidden = false;
  $('#profileEnabled').checked = data.enabled;
  $('#profileImport').hidden = !data.enabled || Boolean(state.workspace.demo_only);
  $('#profileInfo').textContent = tr(!data.enabled ? 'profile_off' :
    state.settings.persona_mode === 'v1_calm' && !state.workspace.demo_only ? 'profile_v1' : 'profile_info');
  const columns = $('#profileSummary');
  const proof = $('#profileEvidence');
  columns.replaceChildren();
  proof.replaceChildren();
  $('#profileDetails').hidden = !data.enabled || !data.items.length;
  if (!data.enabled) return;
  const column = (title) => {
    const section = el('section', '', 'profile-column');
    section.append(el('h4', tr(title)));
    columns.append(section);
    return section;
  };
  const about = column('profile_about');
  const us = column('profile_us');
  const voice = column('profile_voice');
  const evidence = new Map();
  for (const item of data.items) {
    const label = tr('signal_' + item.signal);
    const scope = item.scope !== 'general' ? tr('domain_' + item.scope) + ' · ' : '';
    const line = scope + label;
    const target = ['approach', 'taste'].includes(item.group) ? about : us;
    if (item.basis === 'inferred' || item.basis === 'stated') {
      target.append(el('small', tr('profile_' + item.basis, { n: item.count })), el('p', line));
    }
    for (const source of item.sources) {
      if (!evidence.has(source.message_id)) evidence.set(source.message_id, { source, labels: [] });
      const desc = item.basis === 'pending' ? tr('profile_pending', { n: item.count, min: data.required })
        : item.basis === 'previous' ? tr('profile_previous') : '';
      evidence.get(source.message_id).labels.push(line + desc);
    }
  }
  for (const target of [about, us]) {
    if (target.childElementCount === 1) target.append(el('p', tr('profile_empty')));
  }
  voice.append(el('p', tr('profile_self')));
  const stance = state.memories.find(m => m.kind === 'agent_stance' && m.status === 'active');
  if (stance) voice.append(el('small', tr('profile_stance')), el('p', stance.content));
  $('#profileCount').textContent = tr('profile_sources', { n: evidence.size });
  for (const { source, labels } of evidence.values()) {
    const row = el('div', '', 'profile-proof');
    const info = el('div');
    info.append(el('small', date(source.created_at) + ' · ' + labels.join(' / ')), el('p', source.quote));
    const drop = el('button', tr('profile_drop'), 'subtle-button');
    drop.type = 'button';
    drop.addEventListener('click', async () => {
      if (state.workspace?.id !== wid || !confirm(tr('profile_confirm'))) return;
      try {
        await api(path('/profile/' + source.message_id), { method: 'DELETE' });
        await loadProfile();
      } catch (error) { toast(error.message, true); }
    });
    row.append(info, drop);
    proof.append(row);
  }
}

let holisticSeq = 0;
async function loadHolistic() {
  const seq = ++holisticSeq;
  const wid = state.workspace.id;
  const panel = $('#holisticPanel');
  if (!panel) return;
  if (state.workspace.strategy !== 'holistic') {
    panel.hidden = true;
    return;
  }
  const data = await api(path('/holistic'));
  if (state.workspace?.id !== wid || seq !== holisticSeq) return;
  panel.hidden = false;
  const rs = data.review_status || {};
  const statusNote = data.reviewing
    ? tr('holistic_reviewing_note')
    : rs.state === 'failed'
      ? tr('holistic_failed_note')
      : data.dirty
        ? tr('holistic_dirty_note')
        : '';
  $('#holisticMeta').textContent = tr('holistic_meta_fmt', {
    used: data.budget.blocks_used,
    total: data.budget.total_limit,
    ver: data.version,
    pending: data.pending_messages,
    dirty: statusNote,
  });
  const grid = $('#holisticGrid');
  grid.replaceChildren();
  const blocks = [
    ['user_model', 'holistic_user'],
    ['relationship_model', 'holistic_rel'],
    ['self_model', 'holistic_self'],
    ['recent_digest', 'holistic_recent'],
  ];
  for (const [field, titleKey] of blocks) {
    const card = el('section', '', 'profile-column holistic-card');
    const head = el('div', '', 'holistic-card-head');
    head.append(
      el('h4', tr(titleKey)),
      el('small', `${data.budget.blocks[field] || 0} / ${data.budget.block_caps[field]}`, 'dev-only'),
    );
    const body = el('p', data[field] || tr('holistic_empty_block'), 'holistic-text');
    card.append(head, body);
    grid.append(card);
  }
  const proof = $('#holisticEvidence');
  proof.replaceChildren();
  const evList = data.evidence || [];
  $('#holisticDetails').hidden = !evList.length;
  $('#holisticCount').textContent = tr('holistic_sources', { n: evList.length });
  for (const ev of evList) {
    const row = el('div', '', 'profile-proof');
    const info = el('div');
    const secLabel = tr(
      ev.section === 'relationship_model' ? 'holistic_rel'
        : ev.section === 'self_model' ? 'holistic_self'
        : ev.section === 'recent_digest' ? 'holistic_recent'
        : 'holistic_user',
    );
    info.append(
      el('small', `${date(ev.created_at)} · ${secLabel} · ${ev.claim}`),
      el('p', ev.quote),
    );
    const drop = el('button', tr('profile_drop'), 'subtle-button');
    drop.type = 'button';
    drop.addEventListener('click', async () => {
      if (state.workspace?.id !== wid || !confirm(tr('holistic_confirm_drop'))) return;
      try {
        await api(path('/holistic/evidence/' + ev.message_id), { method: 'DELETE' });
        await loadHolistic();
      } catch (error) { toast(error.message, true); }
    });
    row.append(info, drop);
    proof.append(row);
  }
}

function utf8Bytes(text) {
  return new TextEncoder().encode(text || '').length;
}

function renderMemories() {
  const isSummary = state.workspace?.strategy === 'summary';
  const summaryPanel = $('#summarySnapshotPanel');
  const summaryCaption = $('#summaryCardsCaption');
  if (summaryPanel) {
    summaryPanel.hidden = !isSummary;
    if (isSummary) {
      const summaryText = (state.workspace?.summary || '').trim();
      $('#summarySnapshotText').textContent = summaryText || tr('summary_empty');
      $('#summaryStatusBadge').textContent = state.workspace?.summary_dirty
        ? tr('summary_badge_dirty')
        : tr('summary_badge_synced');
      $('#summaryByteMeta').textContent = tr('summary_bytes_fmt', {
        used: utf8Bytes(summaryText),
        budget: 6000,
      });
    }
  }
  if (summaryCaption) summaryCaption.hidden = !isSummary;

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
    top.append(el('span', trMap('kind', memory.kind, memory.kind), badgeClass), el('span', date(memory.created_at)));

    let middleRow;
    if (isSummary) {
      middleRow = el(
        'div',
        memory.status === 'active' ? tr('card_summary_included') : tr('card_summary_excluded'),
        'summary-card-note',
      );
    } else {
      const pct = Math.round(Math.max(0, Math.min(1, memory.strength || 0)) * 100);
      middleRow = el('div', '', 'strength-row dev-only');
      const track = el('div', '', 'strength-track');
      const fill = el('div', '', `strength-fill${memory.status !== 'active' ? ' archived' : ''}`);
      fill.style.width = `${pct}%`;
      track.append(fill);
      middleRow.append(track, el('span', tr('card_strength', { pct, days: memory.half_life_days.toFixed(0) }), 'strength-val'));
    }

    const habitLabel = memory.habit_mode ? trMap('habitMode', memory.habit_mode, '') : '';
    const tagText = habitLabel || memory.emotion || memory.scope || trMap('status', memory.status, memory.status);
    const footer = el('div', '', 'card-bottom');
    footer.append(el('span', tagText), el('span', tr('card_edit_link')));

    card.append(top, el('p', memory.content), middleRow, footer);
    card.addEventListener('click', () => openMemory(memory.id).catch((error) => toast(error.message, true)));
    grid.append(card);
  }
}

function clampImportance(raw) {
  const num = Number(raw);
  if (!Number.isFinite(num)) return 0.5;
  return Math.round(Math.min(1, Math.max(0, num)) * 100) / 100;
}

function setImportanceControls(value) {
  const clamped = clampImportance(value);
  $('#detailImportance').value = clamped.toFixed(2);
  $('#detailImportanceNumber').value = clamped.toFixed(2);
}

async function openMemory(id) {
  state.detail = await api(path(`/memories/${id}`));
  const { memory, sources, changes } = state.detail;
  $('#detailKind').textContent = trMap('kind', memory.kind, memory.kind);
  $('#detailContent').value = memory.content;
  setImportanceControls(memory.importance);
  $('#detailStatus').value = memory.status;
  $('#saveMemory').disabled = memory.status === 'superseded';

  const extras = [];
  if (memory.habit_mode) {
    const hm = trMap('habitMode', memory.habit_mode, '');
    if (hm) extras.push(tr('meta_mode', { mode: hm }));
  }
  if (memory.interaction_note) extras.push(tr('meta_note', { note: memory.interaction_note }));
  if (state.workspace?.strategy === 'summary') extras.unshift(tr('meta_summary_mode'));
  $('#detailMeta').textContent = tr('meta_full', {
    strength: memory.strength.toFixed(3),
    days: memory.half_life_days.toFixed(1),
    conf: memory.confidence.toFixed(2),
    count: memory.retrieval_count,
    extra: extras.length ? ' · ' + extras.join(' · ') : '',
  });

  const sourceBox = $('#detailSources');
  sourceBox.replaceChildren();
  const tools = $('#evidenceTools');
  tools.replaceChildren();

  for (const source of sources) {
    const roleLabel = source.source_role === 'assistant' ? tr('source_role_ai') : tr('source_role_user');
    const card = el('div', '', 'source');
    card.append(
      el('small', `${date(source.created_at)} · ${roleLabel}`),
      el('p', source.original_content),
      el('small', tr('source_quote', { quote: source.quote })),
    );
    sourceBox.append(card);

    const row = el('div', '', 'evidence-row');
    const input = el('input');
    input.placeholder = tr('evidence_ph');
    input.maxLength = 100;
    input.setAttribute('aria-label', tr('evidence_aria'));
    const button = el(
      'button',
      source.independent ? tr('evidence_confirmed_btn', { id: source.event_id }) : tr('evidence_confirm_btn'),
    );
    button.type = 'button';
    button.disabled = !!source.independent;
    button.addEventListener('click', async () => {
      if (!input.value.trim()) {
        toast(tr('evidence_missing'), true);
        return;
      }
      try {
        await api(path(`/memories/${id}/evidence`), {
          method: 'POST',
          body: JSON.stringify({ source_id: source.id, event_id: input.value.trim() }),
        });
        await openMemory(id);
        await loadMemories();
        toast(tr('evidence_saved'));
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
    el('strong', trMap('action', change.action, change.action)),
    el('span', change.reason),
  );
  return node;
}

function bufferCardNode(item) {
  const card = el('div', '', 'buffer-card');
  const head = el('div', '', 'buffer-head');
  const badge = el('span', trMap('bufferState', item.window_state, item.window_state), `buffer-pill state-${item.window_state}`);
  head.append(el('strong', item.topic || item.loop_key), badge);
  card.append(head, el('p', item.summary, 'buffer-summary'));
  card.append(el('small', tr('buf_quote', { quote: item.evidence_quote }), 'buffer-meta'));
  card.append(
    el(
      'small',
      tr('buf_meta', { sal: Number(item.salience).toFixed(2), earliest: date(item.earliest_at), expires: date(item.expires_at) }),
      'buffer-meta',
    ),
  );
  if (item.decision_reason) {
    card.append(el('small', tr('buf_reason', { reason: item.decision_reason }), 'buffer-meta'));
  }
  if (item.status === 'pending') {
    const btn = el('button', tr('buf_dismiss'), 'subtle-button buffer-dismiss');
    btn.type = 'button';
    btn.addEventListener('click', async () => {
      await api(path(`/mind-buffer/${item.id}/dismiss`), { method: 'POST' });
      await loadResearch();
      toast(tr('buf_dismissed'));
    });
    card.append(btn);
  }
  return card;
}

function digitalLifeCardNode(note) {
  const card = el('div', '', 'buffer-card');
  const head = el('div', '', 'buffer-head');
  const titleWrap = el('div', '', 'dlife-title-wrap');
  titleWrap.append(el('strong', note.source_title));
  head.append(titleWrap, el('span', `${note.day_key} · ${note.source_name}`, 'buffer-pill'));
  card.append(head, el('p', note.thought || note.summary, 'buffer-summary'));
  if (note.summary && note.summary !== note.thought) {
    card.append(el('small', tr('dlife_summary_prefix', { summary: note.summary }), 'buffer-meta'));
  }
  const foot = el('div', '', 'dlife-card-foot');
  if (note.source_url && /^https?:\/\//i.test(note.source_url)) {
    const link = el('a', tr('dlife_source_link'), 'dlife-source-link');
    link.href = note.source_url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    foot.append(link);
  }
  const delBtn = el('button', tr('dlife_delete'), 'subtle-button buffer-dismiss');
  delBtn.type = 'button';
  delBtn.addEventListener('click', async () => {
    await api(path(`/digital-life/${note.id}`), { method: 'DELETE' });
    await loadResearch();
    toast(tr('dlife_deleted'));
  });
  foot.append(delBtn);
  card.append(foot);
  return card;
}

function explainPreference(report) {
  if (!report) return '';
  const item = report.decisions?.[0];
  if (!item) return report.temporary ? tr('habit_temporary') : '';
  const keys = {
    too_soon: 'habit_wait', duplicate: 'habit_again', retelling: 'habit_again',
    reinforced: 'habit_confirmed', current_turn_only: 'habit_temporary',
    created: item.mode === 'explicit' ? 'habit_explicit' : 'habit_new',
  };
  const key = keys[item.decision];
  if (!key) return '';
  return tr(key) + (report.alignment === 'from_quote' ? ' ' + tr('habit_rule') : '');
}

function renderLesson(debug, days) {
  const lesson = $('#demoLesson');
  lesson.hidden = !state.workspace?.demo_only;
  if (lesson.hidden) return;
  const recalled = debug?.selected_memories?.some(m => m.recalled_from_archive && m.source_quote);
  const step = state.workspace.name === '体验示例 · 跨话题理解' ? 'profile' :
    state.workspace.name === '体验示例 · 整体认识协同' ? 'holistic' :
    recalled ? 'proof' : days >= 90 ? 'ask' : 'clock';
  $('#lessonTitle').textContent = tr('lesson_' + step);
  $('#lessonBody').textContent = tr('lesson_' + step + '_body');
  const action = $('#lessonAction');
  action.dataset.step = step;
  action.textContent = tr('lesson_' + step + '_btn');
  action.hidden = step === 'clock' && days !== 0;
}

async function loadResearch() {
  const wid = state.workspace.id;
  const sid = state.session.id;
  const inspected = state.inspectedTurnId;
  const debugQuery = state.inspectedTurnId ? `?turn_id=${encodeURIComponent(state.inspectedTurnId)}` : '';
  const [stats, changes, debug, buffer, digitalNotes] = await Promise.all([
    api(path('/stats')),
    api(path('/changes')),
    api(path(`/sessions/${state.session.id}/debug${debugQuery}`)),
    api(path('/mind-buffer')),
    api(path('/digital-life')),
  ]);
  if (wid !== state.workspace?.id || sid !== state.session?.id || inspected !== state.inspectedTurnId) return;
  renderLesson(debug, stats.clock_days);
  if (debug?.holistic) {
    const h = debug.holistic;
    const lk = h.lookup || {};
    const tierKey = 'holistic_scene_' + (h.scene_tier || 'holistic');
    const tierLabel = tr(tierKey);
    const modeLabel = lk.mode || 'direct';
    $('#profileReason').hidden = false;
    $('#profileReason').textContent = lk.need_lookup
      ? tr('holistic_reason_lookup', {
          tier: tierLabel,
          mode: modeLabel,
          hits: (lk.hits || []).length,
          queries: (lk.queries || []).join(' / ') || '-',
          used: h.total_chars,
          total: h.budget_limit,
        })
      : tr((h.past_policy && h.past_policy !== 'normal') || h.temp_override ? 'holistic_reason_override' : 'holistic_reason_direct', {
          tier: tierLabel,
          mode: modeLabel,
          used: h.total_chars,
          total: h.budget_limit,
        });
  } else {
    $('#profileReason').hidden = !debug?.profile;
    $('#profileReason').textContent = debug?.profile ? tr('profile_reason_' + debug.profile.reason) : '';
  }
  const counts = Object.fromEntries(stats.memories.map((item) => [item.status, item.count]));
  const values = [
    [tr('stat_active'), counts.active || 0],
    [tr('stat_archived'), counts.archived || 0],
    [tr('stat_messages'), stats.messages.count],
    [tr('stat_calls'), stats.llm.calls],
  ];
  $('#statsGrid').replaceChildren(
    ...values.map(([label, value]) => {
      const node = el('div', '', 'stat');
      node.append(el('small', label), el('strong', String(value)));
      return node;
    }),
  );
  state.debug = debug;
  const archive = (debug?.selected_memories || []).filter(m => m.recalled_from_archive);
  const hasQuote = archive.some(m => m.source_quote);
  const explanation = $('#memoryExplanation');
  explanation.hidden = !debug || debug.strategy !== 'lifecycle';
  if (!explanation.hidden) {
    const cards = debug.selected_memories || [];
    let key = 'trace_empty';
    if (archive.length) key = hasQuote ? 'trace_archive_quote' : 'trace_archive';
    else if (debug.retrieval_report?.explicit_recall) key = 'trace_no_archive';
    else if (cards.some(m => m.kind === 'habit')) key = 'trace_habit';
    else if (cards.some(m => m.kind === 'impression')) key = 'trace_impression';
    else if (cards.length) key = 'trace_available';
    explanation.textContent = [explainPreference(debug.habit_report), tr(key, { n: archive.length })]
      .filter(Boolean).join(' ');
  }
  const ctxSections = [];
  if (debug?.memory_context) ctxSections.push(debug.memory_context);
  if (debug?.near_timeline_context) ctxSections.push(`${tr('ctx_block_near')}\n${debug.near_timeline_context}`);
  if (debug?.mid_timeline_context) ctxSections.push(`${tr('ctx_block_mid')}\n${debug.mid_timeline_context}`);
  if (debug?.digital_life_context) ctxSections.push(`${tr('ctx_block_dlife')}\n${debug.digital_life_context}`);
  $('#contextText').textContent = ctxSections.length ? ctxSections.join('\n\n') : tr('ctx_none');
  $('#contextMeta').textContent = debug
    ? (debug.strategy === 'holistic' && debug.holistic
        ? tr('holistic_ctx_meta_fmt', {
            strategy: trMap('strategy', debug.strategy, debug.strategy),
            used: debug.holistic.total_chars,
            budget: debug.holistic.budget_limit,
          })
        : tr('ctx_meta_fmt', {
            strategy: trMap('strategy', debug.strategy, debug.strategy),
            used: debug.memory_bytes,
            budget: debug.budget_bytes,
          }))
    : tr('ctx_no_turn');
  const suppressionEl = $('#contextSuppressionSummary');
  if (suppressionEl) {
    const sc = debug?.retrieval_report?.suppressed_counts;
    if (sc) {
      suppressionEl.textContent = tr('th_suppressed', {
        low: sc.low_relevance || 0,
        fade: sc.episode_fade || 0,
        cool: sc.session_cooldown || 0,
        trim: sc.budget_trimmed || 0,
      });
      suppressionEl.hidden = false;
    } else if (debug?.holistic) {
      const h = debug.holistic;
      const refs = (h.referenced_past_quotes || []).length
        ? h.referenced_past_quotes.join('；')
        : tr('th_ai_none');
      suppressionEl.textContent = tr('holistic_audit_line', {
        policy: h.past_policy || 'normal',
        source: h.policy_source || 'default',
        excluded: h.filtered_excluded_count ?? 0,
        refs,
      });
      suppressionEl.hidden = false;
    } else {
      suppressionEl.textContent = '';
      suppressionEl.hidden = true;
    }
  }
  if (debug) {
    const pMode = trMap('persona', debug.persona_mode, tr('turn_note_fixed'));
    const hits = debug.ai_ism_hits?.length
      ? `${debug.ai_ism_hits.join('、')}（${debug.rewritten ? tr('th_ai_rewritten') : tr('th_ai_kept')}）`
      : tr('th_ai_none');
    const fam = debug.familiarity;
    const sc = debug.retrieval_report?.suppressed_counts;
    const sampleNotes = (debug.retrieval_report?.suppressed_samples || [])
      .slice(0, 3)
      .map((s) => `${s.gate}: ${s.content} (${s.detail})`)
      .join('; ');
    const tl = debug.timeline_summary;
    const nearPreview = (debug.cross_session_tail_preview || [])
      .slice(-4)
      .map((m) => `[${m.role === 'assistant' ? tr('brand_name') : tr('source_role_user')}] ${m.content}`)
      .join(' ｜ ');
    const fpList = debug.timeline_footprints || [];
    const fpNotes = fpList
      .slice(-4)
      .map((fp) => `${fp.day_key} (${fp.vibe}): ${fp.summary}`)
      .join('; ');
    const thoughtParts = [
      tr('th_pipeline', { mode: pMode }),
      debug.provider === 'api'
        ? tr('th_temp', { temp: debug.temperature === null || debug.temperature === undefined ? tr('th_temp_default') : debug.temperature })
        : '',
      fam
        ? tr('th_stage', {
            stage: trMap('stage', fam.stage, fam.stage),
            days: fam.distinct_active_days,
            turns: fam.completed_turns,
            habits: fam.confirmed_habits,
            stances: fam.agent_stances ?? 0,
          })
        : '',
      debug.scene_label ? tr('th_scene', { label: debug.scene_label, scene: debug.scene }) : '',
      debug.response_posture ? tr('th_posture', { label: debug.response_posture_label || debug.response_posture, key: debug.response_posture }) : '',
      debug.retrieval_report?.selector_mode
        ? tr('th_selector_mode', {
            mode: trMap('selectorMode', debug.retrieval_report.selector_mode, debug.retrieval_report.selector_mode),
            reason: debug.retrieval_report.selector_reason ? `（${debug.retrieval_report.selector_reason}）` : '',
          })
        : '',
      tl
        ? tr('th_timeline', { near: tl.near_messages || 0, mid: tl.mid_days || 0, long: tl.long_memories || 0 })
        : debug.cross_session_tail_ids?.length
          ? tr('th_tail', { n: debug.cross_session_tail_ids.length })
          : '',
      nearPreview ? tr('th_near_preview', { notes: nearPreview }) : '',
      fpNotes ? tr('th_footprints', { notes: fpNotes }) : '',
      debug.agent_stance_ids?.length ? tr('th_stances', { n: debug.agent_stance_ids.length }) : '',
      sc
        ? tr('th_suppressed', {
            low: sc.low_relevance || 0,
            fade: sc.episode_fade || 0,
            cool: sc.session_cooldown || 0,
            trim: sc.budget_trimmed || 0,
          })
        : '',
      sampleNotes ? tr('th_samples', { notes: sampleNotes }) : '',
      debug.provider === 'api' && debug.persona_mode === 'v2_banter' ? tr('th_ai_monitor', { hits }) : '',
    ].filter(Boolean);
    $('#thoughtText').textContent = thoughtParts.join('\n');
  } else {
    $('#thoughtText').textContent = tr('ctx_no_turn');
  }
  $('#debugText').textContent = JSON.stringify(debug, null, 2);
  $('#clockStatus').textContent = tr('clock_status', {
    days: stats.clock_days,
    inTok: stats.llm.input_tokens ?? 0,
    outTok: stats.llm.output_tokens ?? 0,
  });
  $('#mindBufferList').replaceChildren(...buffer.map((item) => bufferCardNode(item)));
  if (!buffer.length) $('#mindBufferList').append(el('p', tr('empty_buffer'), 'muted'));
  if ($('#digitalLifeList')) {
    $('#digitalLifeList').replaceChildren(...digitalNotes.map((note) => digitalLifeCardNode(note)));
    if (!digitalNotes.length) $('#digitalLifeList').append(el('p', tr('empty_dlife'), 'muted'));
  }
  $('#changeList').replaceChildren(...changes.map((change) => changeNode(change)));
  if (!changes.length) $('#changeList').append(el('p', tr('empty_changes'), 'muted'));
}

async function openSettings() {
  state.settings = await api('/api/settings');
  $('#providerInput').value = state.settings.provider;
  $('#personaModeInput').value = state.settings.persona_mode === 'v1_calm' ? 'v1_calm' : 'v2_banter';
  $('#proactiveEnabledInput').checked = state.settings.proactive_enabled !== false;
  $('#digitalLifeEnabledInput').checked = Boolean(state.settings.digital_life_enabled);
  $('#baseUrlInput').value = state.settings.base_url;
  $('#modelInput').value = state.settings.model;
  $('#temperatureInput').value =
    state.settings.temperature === null || state.settings.temperature === undefined
      ? ''
      : String(state.settings.temperature);
  $('#reasoningEffortInput').value = state.settings.reasoning_effort || '';
  $('#apiKeyInput').value = '';
  $('#apiKeyInput').placeholder = state.settings.has_key ? tr('ph_apikey_saved') : tr('ph_apikey_new');
  $('#embeddingBaseUrlInput').value = state.settings.embedding_base_url || '';
  $('#embeddingModelInput').value = state.settings.embedding_model || '';
  $('#embeddingApiKeyInput').value = '';
  $('#embeddingApiKeyInput').placeholder = state.settings.has_embedding_key ? tr('ph_embed_key_saved') : tr('ph_embed_key_new');
  $('#rememberKeyInput').checked = state.settings.remember_key;
  $('#jsonModeInput').checked = state.settings.json_mode;
  $('#llmMemorySelectorInput').checked = Boolean(state.settings.llm_memory_selector);
  $('#apiFields').hidden = state.settings.provider !== 'api';
  $('#settingsFeedback').textContent = '';
  $('#settingsDialog').showModal();
}

async function saveSettings(mode = 'close') {
  const key = $('#apiKeyInput').value;
  const embKey = $('#embeddingApiKeyInput').value;
  const rawTemp = $('#temperatureInput').value.trim();
  const rawReasoning = $('#reasoningEffortInput').value.trim();
  state.settings = await api('/api/settings', {
    method: 'PUT',
    body: JSON.stringify({
      provider: $('#providerInput').value,
      persona_mode: $('#personaModeInput').value,
      proactive_enabled: $('#proactiveEnabledInput').checked,
      llm_memory_selector: $('#llmMemorySelectorInput').checked,
      digital_life_enabled: $('#digitalLifeEnabledInput').checked,
      base_url: $('#baseUrlInput').value.trim(),
      model: $('#modelInput').value.trim(),
      temperature: rawTemp === '' ? null : Number(rawTemp),
      reasoning_effort: rawReasoning || null,
      api_key: key || null,
      embedding_base_url: $('#embeddingBaseUrlInput').value.trim(),
      embedding_model: $('#embeddingModelInput').value.trim(),
      embedding_api_key: embKey || null,
      remember_key: $('#rememberKeyInput').checked,
      json_mode: $('#jsonModeInput').checked,
    }),
  });
  renderModeCopy();
  $('#apiKeyInput').value = '';
  $('#embeddingApiKeyInput').value = '';
  if (mode === 'test' || mode === true) {
    $('#settingsFeedback').textContent = tr('settings_testing');
    const result = await api('/api/settings/test', { method: 'POST' });
    $('#settingsFeedback').textContent = result.message;
  } else if (mode === 'reindex') {
    $('#settingsFeedback').textContent = tr('embed_reindexing');
    const res = await api(path('/memories/reindex-embeddings'), {
      method: 'POST',
      body: JSON.stringify({ force: false }),
    });
    $('#settingsFeedback').textContent = tr('embed_reindex_done', {
      updated: res.updated,
      skipped: res.skipped,
      model: res.model,
    });
  } else {
    $('#settingsDialog').close();
    toast(tr('settings_saved'));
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
    if ($('#messageInput').disabled) return;
    $('#messageInput').value = state.mode === 'dev' ? button.dataset.prompt : tr(button.dataset.draft);
    autoResizeInput();
    $('#messageInput').focus();
  });
}
for (const button of document.querySelectorAll('.lang-btn')) {
  button.addEventListener('click', () => setLang(button.dataset.lang));
}

for (const button of document.querySelectorAll('button[data-skin]')) {
  button.addEventListener('click', () => setSkin(button.dataset.skin));
}
for (const id of ['appearanceButton', 'emojiToggle']) {
  const button = $('#' + id);
  const menu = $('#' + button.getAttribute('aria-controls'));
  button.addEventListener('click', () => setPopover(id, menu.hidden));
  document.addEventListener('click', (e) => {
    if (!button.contains(e.target) && !menu.contains(e.target)) setPopover(id, false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !menu.hidden) {
      setPopover(id, false);
      button.focus();
    }
  });
}
for (const emoji of ['😂','😊','🙃','😭','😎','😅','😴','👀','🤝','👍','🤗','🎧','💙','✨','🎉','☕','🍜','🐱']) {
  const button = el('button', emoji);
  button.type = 'button';
  button.addEventListener('click', () => {
    const input = $('#messageInput');
    input.setRangeText(emoji, input.selectionStart, input.selectionEnd, 'end');
    setPopover('emojiToggle', false);
    autoResizeInput();
    input.focus();
  });
  $('#emojiMenu').append(button);
}
handle('#searchSessions', 'click', () => {
  if (!$('#sessionFilter').hidden) return resetSessionSearch();
  setPopover('searchSessions', true);
  $('#sessionFilter').focus();
});
handle('#sessionFilter', 'input', renderSessions);
handle('#sessionFilter', 'keydown', (e) => {
  if (e.key === 'Escape') {
    e.preventDefault();
    e.stopPropagation();
    resetSessionSearch();
    $('#searchSessions').focus();
  }
});
handle('#sidebarToggle', 'click', () => {
  setSidebar(true);
  $('#closeSidebar').focus();
});
for (const target of ['#closeSidebar', '#sidebarShade']) {
  handle(target, 'click', () => {
    setSidebar(false);
    $('#sidebarToggle').focus();
  });
}
smallScreen.addEventListener('change', () => setSidebar(!smallScreen.matches));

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
  if (e.key !== 'Escape' || $('dialog[open]')) return;
  if (!$('#workspacePopover').hidden) closeWorkspacePopover();
  else if (!$('#sidebarShade').hidden) {
    setSidebar(false);
    $('#sidebarToggle').focus();
  }
});

handle('#workspaceSelect', 'change', (e) => selectWorkspace(e.target.value));
handle('#newSession', 'click', newSession);
handle('#userNewSession', 'click', newSession);
handle('#modeToggleButton', 'click', () => {
  setMode(state.mode === 'dev' ? 'user' : 'dev');
});
handle('#themeToggleButton', 'click', () => {
  setTheme(state.theme === 'dark' ? 'light' : 'dark');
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
async function leaveDemoOrConnect() {
  if (!state.workspace?.demo_only) return openSettings();
  const target = state.workspaces.find(w => w.id === state.lastWorkspaceId && !w.demo_only)
    || state.workspaces.find(w => !w.demo_only);
  if (!target) {
    setMode('dev');
    $('#workspaceDialog').showModal();
    return;
  }
  await selectWorkspace(target.id);
  setMode('user');
}
handle('#bannerSettings', 'click', leaveDemoOrConnect);
handle('#footAction', 'click', leaveDemoOrConnect);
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
    await saveSettings('test');
  } catch (error) {
    $('#settingsFeedback').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
handle('#reindexEmbeddingsButton', 'click', async () => {
  const button = $('#reindexEmbeddingsButton');
  button.disabled = true;
  try {
    await saveSettings('reindex');
  } catch (error) {
    $('#settingsFeedback').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
handle('#addWorkspace', 'click', () => {
  closeWorkspacePopover();
  $('#workspaceName').value = '';
  $('#strategyInput').value = 'holistic';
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
  const importanceVal = clampImportance($('#detailImportanceNumber').value || $('#detailImportance').value);
  setImportanceControls(importanceVal);
  await api(path(`/memories/${state.detail.memory.id}`), {
    method: 'PATCH',
    body: JSON.stringify({
      content: $('#detailContent').value.trim(),
      importance: importanceVal,
      status: $('#detailStatus').value,
    }),
  });
  $('#memoryDialog').close();
  await loadMemories();
  toast(tr('mem_saved'));
});
handle('#detailImportance', 'input', () => {
  $('#detailImportanceNumber').value = clampImportance($('#detailImportance').value).toFixed(2);
});
handle('#detailImportanceNumber', 'input', () => {
  const raw = $('#detailImportanceNumber').value.trim();
  if (raw === '' || raw === '.') return;
  const num = Number(raw);
  if (Number.isFinite(num)) {
    $('#detailImportance').value = Math.min(1, Math.max(0, num)).toFixed(2);
  }
});
handle('#detailImportanceNumber', 'blur', () => {
  setImportanceControls($('#detailImportanceNumber').value);
});
handle('#deleteMemory', 'click', async () => {
  if (!confirm(tr('mem_del_confirm'))) return;
  await api(path(`/memories/${state.detail.memory.id}`), { method: 'DELETE' });
  $('#memoryDialog').close();
  await loadMemories();
  toast(tr('mem_deleted'));
});
async function advanceClock(days) {
  if ($('#maintenanceButton').disabled) return;
  const wid = state.workspace.id;
  $('#maintenanceButton').disabled = $('#lessonAction').disabled = true;
  try {
    const result = await api(path('/maintenance'), {
      method: 'POST', body: JSON.stringify({ advance_days: days }),
    });
    if (state.workspace?.id !== wid) return;
    state.workspace.clock_days = result.clock_days;
    $('#advanceDays').value = '0';
    await loadResearch();
    await loadMemories();
    toast(tr('maintain_done', { n: result.archived.length }));
  } finally {
    $('#maintenanceButton').disabled = $('#lessonAction').disabled = false;
  }
}
handle('#maintenanceButton', 'click', () => advanceClock(Number($('#advanceDays').value)));
handle('#lessonAction', 'click', async () => {
  if (!state.workspace?.demo_only || state.busy) return;
  const step = $('#lessonAction').dataset.step;
  if (step === 'profile' || step === 'holistic') return showView('memories');
  if (step === 'clock' && state.workspace.clock_days === 0) return advanceClock(90);
  if (step === 'proof') {
    $('#memoryFilter').value = 'archived';
    $('#memorySearch').value = '';
    return showView('memories');
  }
  if (step === 'ask') {
    const wid = state.workspace.id;
    await newSession();
    if (state.workspace?.id !== wid) return;
    $('#messageInput').value = '你还记得我之前说过的考试吗？';
    autoResizeInput();
    $('#messageInput').focus();
  }
});
handle('#proactiveCheckButton', 'click', () => checkProactive(true));
handle('#digitalLifeRefreshButton', 'click', async () => {
  const btn = $('#digitalLifeRefreshButton');
  btn.disabled = true;
  try {
    await checkDigitalLife(true);
  } finally {
    btn.disabled = false;
  }
});
handle('#openProfile', 'click', () => {
  showView('memories');
});
handle('#userBackToChat', 'click', () => {
  showView('chat');
});
for (const btn of document.querySelectorAll('[data-history-mode]')) {
  btn.addEventListener('click', () => setHistoryMode(btn.dataset.historyMode));
}
handle('#profileEnabled', 'change', async e => {
  const box = e.target;
  box.disabled = true;
  const wid = state.workspace.id;
  try {
    const data = await api(path('/profile'), { method: 'PUT', body: JSON.stringify({enabled: box.checked}) });
    if (state.workspace.id === wid) {
      state.workspace.profile_enabled = Number(data.enabled);
      await loadProfile();
    }
  } catch (error) {
    box.checked = !box.checked;
    throw error;
  } finally { box.disabled = false; }
});
handle('#profileImport', 'click', async () => {
  if (!confirm(tr('profile_import_confirm'))) return;
  const data = await api(path('/profile/import'), {method: 'POST'});
  toast(tr('profile_import_done', {n: data.added}));
  await loadProfile();
});
async function startDemo(endpoint) {
  if (state.busy) return;
  lock(true);
  try {
    const result = await api(endpoint, { method: 'POST' });
    state.workspaces.push(result.workspace);
    await selectWorkspace(result.workspace.id, result.session.id, true);
    $('#messageInput').value = result.suggested_message;
    autoResizeInput();
    $('#messageInput').focus();
  } finally {
    lock(false);
  }
}
handle('#demoButton', 'click', () => startDemo('/api/demo'));
handle('#profileDemo', 'click', () => startDemo('/api/demo/profile'));
handle('#holisticDemo', 'click', () => startDemo('/api/demo/holistic'));
handle('#holisticDemoAlt', 'click', () => startDemo('/api/demo/holistic'));
handle('#holisticReviewBtn', 'click', async () => {
  const btn = $('#holisticReviewBtn');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  try {
    const res = await api(path('/holistic/review'), { method: 'POST', body: JSON.stringify({ force: true }) });
    toast(res.review_mode === 'rejected' ? tr('holistic_review_rejected')
      : tr('holistic_review_done', { ver: res.version }));
    await loadHolistic();
  } finally {
    btn.disabled = false;
  }
});

(async function init() {
  try {
    const location = new URL(window.location.href);
    let storedLang = null;
    try {
      storedLang = localStorage.getItem(LANG_STORAGE_KEY);
    } catch {
      storedLang = null;
    }
    const initialLang = location.searchParams.get('lang') || storedLang || 'zh';
    let storedTheme = null;
    try {
      storedTheme = localStorage.getItem(THEME_STORAGE_KEY);
    } catch {
      storedTheme = null;
    }
    const initialTheme = location.searchParams.get('theme') || storedTheme || 'light';
    let skin = location.searchParams.get('skin');
    try { skin ||= localStorage.getItem(SKIN_STORAGE_KEY); } catch { /* private window */ }
    setSkin(skin, false);
    setSidebar(!smallScreen.matches);
    setTheme(initialTheme, false);
    setLang(initialLang, false);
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
    toast(tr('init_failed', { msg: error.message }), true);
  }
})();
