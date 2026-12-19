const mainStage = document.getElementById("main-stage");
const sidebar = document.getElementById("sidebar");
const chatScroll = document.getElementById("chat-scroll");
const chatThread = document.getElementById("chat-thread");
const form = document.getElementById("ask-form");
const input = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const quickToggle = document.getElementById("quick-toggle");
const whatCanBtn = document.getElementById("what-can-btn");
const suggestionsPopover = document.getElementById("suggestions-popover");
const composerFootnote = document.getElementById("composer-footnote");
const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const historySection = document.getElementById("history-section");
const historyList = document.getElementById("history-list");

const ABSTENTION_LABELS = {
  kb_not_connected: "Official university data isn't connected yet",
  low_retrieval_score: "Could not verify from available official sources",
  unsupported_by_context: "Could not verify from available official sources",
  llm_unavailable: "Assistant is temporarily unavailable",
};

const CHATS_KEY = "uniassist_chats_v1";
const MAX_CHATS = 20;

let chats = [];
let activeChatId = null;
let suggestionsOpen = false;

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderSafeMarkdown(rawText) {
  const safe = escapeHtml(rawText || "");
  const formatInline = (line) =>
    line
      .replace(/&lt;br\s*\/?&gt;/gi, "<br>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>");

  const isTableSep = (line) => /^\|?[\s:-]+\|[\s|:-]+\|?$/.test(line);
  const parseTableRow = (line) =>
    line
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => formatInline(cell.trim()));

  const lines = safe.split(/\r?\n/);
  let html = "";
  let inList = false;
  let inOl = false;
  let i = 0;

  const closeLists = () => {
    if (inList) {
      html += "</ul>";
      inList = false;
    }
    if (inOl) {
      html += "</ol>";
      inOl = false;
    }
  };

  while (i < lines.length) {
    const rawLine = lines[i];
    const line = rawLine.trim();
    if (!line) {
      closeLists();
      i++;
      continue;
    }

    // Horizontal rule
    if (/^[-*_]{3,}$/.test(line)) {
      closeLists();
      html += '<hr class="md-hr" />';
      i++;
      continue;
    }

    // Markdown table block
    if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1].trim())) {
      closeLists();
      const headers = parseTableRow(line);
      html += '<div class="table-wrap"><table><thead><tr>';
      for (const h of headers) html += `<th>${h}</th>`;
      html += "</tr></thead><tbody>";
      i += 2;
      while (i < lines.length && lines[i].trim().includes("|")) {
        const row = parseTableRow(lines[i].trim());
        html += "<tr>";
        for (const cell of row) html += `<td>${cell}</td>`;
        html += "</tr>";
        i++;
      }
      html += "</tbody></table></div>";
      continue;
    }

    // Heading
    const headingMatch = line.match(/^#{1,3}\s+(.*)$/);
    if (headingMatch) {
      closeLists();
      html += `<h3>${formatInline(headingMatch[1])}</h3>`;
      i++;
      continue;
    }

    // Unordered list
    const bulletMatch = line.match(/^[-•*]\s+(.*)$/);
    if (bulletMatch) {
      if (inOl) {
        html += "</ol>";
        inOl = false;
      }
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      html += `<li>${formatInline(bulletMatch[1])}</li>`;
      i++;
      continue;
    }

    // Ordered list
    const olMatch = line.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      if (!inOl) {
        html += "<ol>";
        inOl = true;
      }
      html += `<li>${formatInline(olMatch[1])}</li>`;
      i++;
      continue;
    }

    closeLists();
    html += `<p>${formatInline(line)}</p>`;
    i++;
  }

  closeLists();
  return html || `<p>${formatInline(safe)}</p>`;
}

function scrollToBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function setSuggestionsOpen(open) {
  suggestionsOpen = Boolean(open);
  suggestionsPopover.hidden = !suggestionsOpen;
  quickToggle.setAttribute("aria-expanded", String(suggestionsOpen));
  whatCanBtn.setAttribute("aria-expanded", String(suggestionsOpen));
}

function enterChatMode() {
  mainStage.classList.add("has-messages");
  chatScroll.hidden = false;
  composerFootnote.hidden = false;
  setSuggestionsOpen(false);
}

function startNewChat() {
  activeChatId = null;
  chatThread.innerHTML = "";
  mainStage.classList.remove("has-messages");
  chatScroll.hidden = true;
  composerFootnote.hidden = true;
  setSuggestionsOpen(false);
  input.value = "";
  input.style.height = "auto";
  sidebar.classList.remove("open");
  renderHistory();
  input.focus();
}

function loadChats() {
  try {
    const raw = localStorage.getItem(CHATS_KEY);
    chats = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(chats)) chats = [];
  } catch {
    chats = [];
  }
}

function persistChats() {
  try {
    localStorage.setItem(CHATS_KEY, JSON.stringify(chats.slice(0, MAX_CHATS)));
  } catch {
    // ignore storage errors
  }
}

function getOrCreateActiveChat(firstQuestion) {
  if (activeChatId) {
    const existing = chats.find((c) => c.id === activeChatId);
    if (existing) return existing;
  }
  const chat = {
    id: `chat_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    title: firstQuestion.slice(0, 48),
    messages: [],
    updatedAt: Date.now(),
  };
  chats.unshift(chat);
  chats = chats.slice(0, MAX_CHATS);
  activeChatId = chat.id;
  persistChats();
  renderHistory();
  return chat;
}

function touchChat(chat) {
  chat.updatedAt = Date.now();
  // Move active chat to top only if needed
  chats = [chat, ...chats.filter((c) => c.id !== chat.id)].slice(0, MAX_CHATS);
  persistChats();
  renderHistory();
}

function deleteChat(chatId) {
  chats = chats.filter((c) => c.id !== chatId);
  persistChats();
  if (activeChatId === chatId) {
    startNewChat();
  } else {
    renderHistory();
  }
}

function openChat(chatId) {
  const chat = chats.find((c) => c.id === chatId);
  if (!chat) return;
  activeChatId = chat.id;
  sidebar.classList.remove("open");
  chatThread.innerHTML = "";
  enterChatMode();

  for (const msg of chat.messages) {
    if (msg.role === "user") {
      appendUserMessage(msg.text);
    } else if (msg.role === "bot") {
      const wrap = appendLoadingMessage();
      renderBotMessage(wrap, msg.data);
    } else if (msg.role === "error") {
      const wrap = appendLoadingMessage();
      renderErrorMessage(wrap, msg.text);
    }
  }
  renderHistory();
  scrollToBottom();
}

function renderHistory() {
  if (!chats.length) {
    historySection.hidden = true;
    return;
  }
  historySection.hidden = false;
  historyList.innerHTML = "";

  for (const chat of chats) {
    const wrap = document.createElement("div");
    wrap.className = "history-item-wrap" + (chat.id === activeChatId ? " active" : "");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.title = chat.title;
    btn.textContent = chat.title;
    btn.addEventListener("click", () => openChat(chat.id));

    const del = document.createElement("button");
    del.type = "button";
    del.className = "history-del";
    del.title = "Delete chat";
    del.setAttribute("aria-label", `Delete chat ${chat.title}`);
    del.textContent = "×";
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteChat(chat.id);
    });

    wrap.appendChild(btn);
    wrap.appendChild(del);
    historyList.appendChild(wrap);
  }
}

async function fetchHealth() {
  if (!statusDot || !statusText) return;
  try {
    const res = await fetch("/health");
    const data = await res.json();

    if (data.status === "ok" && data.kb_ready && data.llm_configured) {
      statusDot.className = "status-dot ok";
      statusText.textContent = "Online · Ready";
    } else if (data.status === "ok" && data.llm_configured) {
      statusDot.className = "status-dot ok";
      statusText.textContent = "Online · General Q&A";
    } else {
      statusDot.className = "status-dot warn";
      statusText.textContent = "Limited mode";
    }
  } catch {
    statusDot.className = "status-dot warn";
    statusText.textContent = "Offline";
  }
}

function appendUserMessage(text) {
  const wrap = document.createElement("div");
  wrap.className = "msg-user";
  wrap.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  chatThread.appendChild(wrap);
  scrollToBottom();
}

function appendLoadingMessage() {
  const wrap = document.createElement("div");
  wrap.className = "msg-bot";
  wrap.innerHTML = `
    <div class="bot-avatar" aria-hidden="true">U</div>
    <div class="bot-body">
      <div class="answer-text" style="color: var(--text-muted);">Thinking<span class="loading-dots"></span></div>
    </div>`;
  chatThread.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

const ROUTE_LABELS = {
  A: "A (No Retrieval)",
  B: "B (Single-Step RAG)",
  C: "C (Multi-Step RAG)",
};

function renderBotMessage(targetWrap, data) {
  const abstainBanner = data.abstained
    ? `<div class="abstain-banner">${escapeHtml(ABSTENTION_LABELS[data.abstention_reason] || "Could not verify from available sources")}</div>`
    : "";

  let clfFooter = "";
  if (data.route) {
    const label = ROUTE_LABELS[data.route] || data.route;
    clfFooter = `
      <div class="clf-footer">
        <span class="clf-badge clf-${escapeHtml(data.route)}">Classifier: ${escapeHtml(label)}</span>
      </div>`;
  }

  targetWrap.innerHTML = `
    <div class="bot-avatar" aria-hidden="true">U</div>
    <div class="bot-body">
      ${abstainBanner}
      <div class="answer-text">${renderSafeMarkdown(data.answer || "")}</div>
      ${clfFooter}
    </div>`;
  scrollToBottom();
}

function renderErrorMessage(targetWrap, message) {
  targetWrap.innerHTML = `
    <div class="bot-avatar" aria-hidden="true">U</div>
    <div class="bot-body">
      <div class="abstain-banner">Request error</div>
      <div class="answer-text"><p>${escapeHtml(message)}</p></div>
    </div>`;
  scrollToBottom();
}

async function submitQuestion(q) {
  const question = q.trim();
  if (!question) return;

  enterChatMode();
  const chat = getOrCreateActiveChat(question);
  const historyPayload = chat.messages
    .filter((m) => m.role === "user" || m.role === "bot")
    .slice(-10)
    .map((m) =>
      m.role === "user"
        ? { role: "user", content: m.text }
        : { role: "assistant", content: (m.data && m.data.answer) || "" }
    )
    .filter((m) => m.content.trim().length > 0);

  chat.messages.push({ role: "user", text: question });
  touchChat(chat);

  appendUserMessage(question);
  input.value = "";
  input.style.height = "auto";
  sendBtn.disabled = true;

  const loadingWrap = appendLoadingMessage();
  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: historyPayload }),
    });
    const data = await res.json();
    if (!res.ok) {
      const errMsg = data.detail || "Something went wrong.";
      renderErrorMessage(loadingWrap, errMsg);
      chat.messages.push({ role: "error", text: errMsg });
    } else {
      renderBotMessage(loadingWrap, data);
      chat.messages.push({
        role: "bot",
        data: {
          answer: data.answer,
          abstained: data.abstained,
          abstention_reason: data.abstention_reason,
          sources: data.sources || [],
          route: data.route,
          raw_classifier_route: data.raw_classifier_route,
          confidence: data.confidence,
          probs: data.probs || {},
          escalated_by_threshold: data.escalated_by_threshold,
        },
      });
    }
    persistChats();
  } catch (err) {
    const errMsg = `Could not reach UniAssist: ${err.message}`;
    renderErrorMessage(loadingWrap, errMsg);
    chat.messages.push({ role: "error", text: errMsg });
    persistChats();
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(input.value);
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

document.getElementById("new-chat-btn").addEventListener("click", startNewChat);
document.getElementById("brand-btn").addEventListener("click", startNewChat);
document.getElementById("mobile-new-chat").addEventListener("click", startNewChat);
document.getElementById("menu-toggle").addEventListener("click", () => {
  sidebar.classList.toggle("open");
});

quickToggle.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  setSuggestionsOpen(!suggestionsOpen);
});

whatCanBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  setSuggestionsOpen(!suggestionsOpen);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && suggestionsOpen) {
    setSuggestionsOpen(false);
  }
});

document.getElementById("help-btn").addEventListener("click", () => {
  sidebar.classList.remove("open");
  enterChatMode();
  const wrap = document.createElement("div");
  wrap.className = "msg-bot";
  wrap.innerHTML = `
    <div class="bot-avatar" aria-hidden="true">U</div>
    <div class="bot-body">
      <div class="answer-text">
        <p><strong>Welcome to UniAssist!</strong> You can ask in English, বাংলা, or Banglish:</p>
        <ul>
          <li><strong>General admission questions</strong> (e.g., semester vs trimester, credit hours, study tips)</li>
          <li><strong>Specific university policies</strong> (fees, waivers, eligibility, deadlines — once the official database is connected)</li>
          <li><strong>Comparisons &amp; planning</strong> (comparing multiple universities with your GPA or budget)</li>
        </ul>
        <p><em>Always double-check final deadlines and tuition fees on the official university website.</em></p>
      </div>
    </div>`;
  chatThread.appendChild(wrap);
  scrollToBottom();
});

document.querySelectorAll("[data-prompt]").forEach((btn) => {
  btn.addEventListener("click", () => {
    sidebar.classList.remove("open");
    submitQuestion(btn.dataset.prompt || "");
  });
});

document.querySelectorAll(".suggestion-chip").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.preventDefault();
    setSuggestionsOpen(false);
    submitQuestion(btn.dataset.q || "");
  });
});

loadChats();
renderHistory();
fetchHealth();
input.focus();
