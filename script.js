/* ================================================================
   AI Agent — Client-side JavaScript
   Handles: SSE streaming, markdown rendering, file upload,
            tool activity display, session management
   ================================================================ */

const API_BASE = "";   // same origin — FastAPI serves everything

// ── State ────────────────────────────────────────────────────────
let sessionId        = null;
let isStreaming      = false;
let pendingFile      = null;     // File object waiting to be uploaded
let activeToolCards  = {};       // tool_id → DOM element

// ── DOM refs ─────────────────────────────────────────────────────
const messagesEl     = document.getElementById("messages");
const welcomeEl      = document.getElementById("welcome");
const userInputEl    = document.getElementById("userInput");
const sendBtn        = document.getElementById("sendBtn");
const newChatBtn     = document.getElementById("newChatBtn");
const clearBtn       = document.getElementById("clearBtn");
const menuBtn        = document.getElementById("menuBtn");
const sidebar        = document.getElementById("sidebar");
const overlay        = document.getElementById("overlay");
const fileInput      = document.getElementById("fileInput");
const uploadStrip    = document.getElementById("uploadStrip");
const uploadFileName = document.getElementById("uploadFileName");
const uploadCancel   = document.getElementById("uploadCancel");
const toolActivity   = document.getElementById("toolActivity");
const toolActivityIn = document.getElementById("toolActivityInner");
const docListEl      = document.getElementById("docList");

// ── Marked.js config ─────────────────────────────────────────────
marked.setOptions({
  breaks: true,
  gfm: true,
  highlight: (code, lang) => {
    if (lang && hljs.getLanguage(lang)) {
      return hljs.highlight(code, { language: lang }).value;
    }
    return hljs.highlightAuto(code).value;
  },
});

// ── Helpers ──────────────────────────────────────────────────────

function renderMarkdown(text) {
  const html = marked.parse(text);
  return html;
}

function scrollToBottom(smooth = true) {
  messagesEl.scrollTo({
    top: messagesEl.scrollHeight,
    behavior: smooth ? "smooth" : "instant",
  });
}

function hideWelcome() {
  if (welcomeEl) {
    welcomeEl.style.display = "none";
  }
}

function showNotification(msg, color = "var(--green)") {
  const el = document.createElement("div");
  el.className = "upload-progress";
  el.style.borderColor = color;
  el.style.color = color;
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

// ── Message rendering ─────────────────────────────────────────────

function addUserMessage(text) {
  hideWelcome();
  const msg = document.createElement("div");
  msg.className = "msg user";
  msg.innerHTML = `
    <div class="msg-avatar">U</div>
    <div class="msg-body">
      <div class="msg-bubble">${escapeHtml(text)}</div>
    </div>
  `;
  messagesEl.appendChild(msg);
  scrollToBottom();
  return msg;
}

function createAIMessage() {
  hideWelcome();
  const msg = document.createElement("div");
  msg.className = "msg ai";
  msg.innerHTML = `
    <div class="msg-avatar">AI</div>
    <div class="msg-body">
      <div class="msg-bubble">
        <span class="cursor"></span>
      </div>
    </div>
  `;
  messagesEl.appendChild(msg);
  scrollToBottom(false);
  return msg;
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Tool activity ─────────────────────────────────────────────────

const TOOL_LABELS = {
  web_search:       "🌐 Searching the web",
  execute_code:     "💻 Executing code",
  search_documents: "📚 Searching documents",
  read_file:        "📄 Reading file",
};

function showToolActivity(toolName) {
  toolActivity.style.display = "block";
  toolActivityIn.innerHTML = `
    <div class="activity-dot"></div>
    <span>${TOOL_LABELS[toolName] || "🔧 Using tool: " + toolName}…</span>
  `;
  // Highlight sidebar pill
  const pill = document.getElementById(`pill-${toolName}`);
  if (pill) pill.classList.add("active");
}

function hideToolActivity(toolName) {
  toolActivity.style.display = "none";
  toolActivityIn.innerHTML = "";
  const pill = document.getElementById(`pill-${toolName}`);
  if (pill) setTimeout(() => pill.classList.remove("active"), 600);
}

function addToolCard(bubble, toolName, done = false) {
  const id = `tc-${toolName}-${Date.now()}`;
  const label = TOOL_LABELS[toolName] || toolName;
  const card = document.createElement("div");
  card.className = "tool-card" + (done ? " done" : "");
  card.id = id;
  card.innerHTML = done
    ? `<span class="tool-check">✓</span><span>${label}</span>`
    : `<div class="tool-spinner"></div><span>${label}…</span>`;
  // Insert before the cursor
  const cursor = bubble.querySelector(".cursor");
  if (cursor) bubble.insertBefore(card, cursor);
  else bubble.appendChild(card);
  return { id, card };
}

function completeToolCard(card) {
  if (!card) return;
  card.classList.add("done");
  card.innerHTML = `<span class="tool-check">✓</span><span>${card.querySelector("span:last-child")?.textContent?.replace("…", "")}</span>`;
}

// ── Main send function ────────────────────────────────────────────

async function sendMessage() {
  const text = userInputEl.value.trim();
  if (!text || isStreaming) return;

  // Upload file first if pending
  if (pendingFile) {
    await uploadFile(pendingFile);
    pendingFile = null;
    uploadStrip.style.display = "none";
  }

  isStreaming = true;
  userInputEl.value = "";
  userInputEl.style.height = "auto";
  sendBtn.disabled = true;
  sendBtn.classList.add("loading");

  addUserMessage(text);

  const aiMsg = createAIMessage();
  const bubble = aiMsg.querySelector(".msg-bubble");

  let accText = "";
  let activeToolName = null;
  let activeCard = null;

  try {
    const resp = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });

    if (!resp.ok) {
      throw new Error(`Server error: ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop(); // keep incomplete

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;

        let event;
        try { event = JSON.parse(raw); } catch { continue; }

        switch (event.type) {
          case "session":
            sessionId = event.session_id;
            document.getElementById("chatTitle").textContent = "Conversation";
            break;

          case "text":
            accText += event.content;
            // Update bubble with markdown
            const rendered = renderMarkdown(accText);
            bubble.innerHTML = rendered + '<span class="cursor"></span>';
            // Syntax highlight
            bubble.querySelectorAll("pre code").forEach(el => hljs.highlightElement(el));
            scrollToBottom(false);
            break;
            
          default:
            // DEBUG: Render raw events to the screen if they are not tool/done/session/text
            if (!["tool_start", "tool_running", "tool_end", "done", "session"].includes(event.type)) {
                bubble.innerHTML += `<div style="color: yellow; font-size: 10px;">Event: ${JSON.stringify(event)}</div>`;
            }

          case "tool_start":
            activeToolName = event.tool;
            showToolActivity(activeToolName);
            const tc = addToolCard(bubble, activeToolName, false);
            activeCard = tc.card;
            activeToolCards[event.id || activeToolName] = activeCard;
            scrollToBottom(false);
            break;

          case "tool_running":
            if (!activeToolName) {
              activeToolName = event.tool;
              showToolActivity(activeToolName);
              const tc2 = addToolCard(bubble, activeToolName, false);
              activeCard = tc2.card;
            }
            break;

          case "tool_end":
            hideToolActivity(event.tool);
            if (activeCard) {
              completeToolCard(activeCard);
              activeCard = null;
            }
            activeToolName = null;
            break;

          case "done":
            // Remove cursor
            const cur = bubble.querySelector(".cursor");
            if (cur) cur.remove();
            // Final render
            bubble.innerHTML = renderMarkdown(accText);
            bubble.querySelectorAll("pre code").forEach(el => hljs.highlightElement(el));
            scrollToBottom();
            break;
        }
      }
    }
    
    // DEBUG: If stream ended but accText is empty
    if (!accText) {
       bubble.innerHTML += `<div style="color: orange; font-size: 10px;">Stream ended, but no text was received.</div>`;
    }

  } catch (err) {
    console.error("Stream error:", err);
    bubble.innerHTML = `<span style="color:var(--red)">Error: ${err.message}. Make sure the backend is running on port 8000.</span>`;
    const cur = bubble.querySelector(".cursor");
    if (cur) cur.remove();
  } finally {
    isStreaming = false;
    sendBtn.disabled = false;
    sendBtn.classList.remove("loading");
    toolActivity.style.display = "none";
    updateSendBtn();
  }
}

// ── File upload ───────────────────────────────────────────────────

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  showNotification(`📤 Uploading ${file.name}…`);

  try {
    const resp = await fetch(`${API_BASE}/api/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await resp.json();
    if (resp.ok) {
      showNotification(`✅ ${file.name} ingested (${data.chunks} chunks)`);
      loadDocuments();
    } else {
      showNotification(`❌ ${data.detail || "Upload failed"}`, "var(--red)");
    }
  } catch (e) {
    showNotification(`❌ Upload error: ${e.message}`, "var(--red)");
  }
}

async function loadDocuments() {
  try {
    const resp = await fetch(`${API_BASE}/api/documents`);
    const data = await resp.json();
    const docs = data.documents || [];
    if (docs.length === 0) {
      docListEl.innerHTML = '<div class="doc-empty">No documents yet</div>';
    } else {
      docListEl.innerHTML = docs.map(d => `
        <div class="doc-item">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
            <polyline points="14 2 14 8 20 8"/>
          </svg>
          <span>${d}</span>
        </div>
      `).join("");
    }
  } catch (e) { /* backend not running */ }
}

// ── Input handling ────────────────────────────────────────────────

function updateSendBtn() {
  sendBtn.disabled = !userInputEl.value.trim() || isStreaming;
}

userInputEl.addEventListener("input", () => {
  updateSendBtn();
  // Auto-resize
  userInputEl.style.height = "auto";
  userInputEl.style.height = Math.min(userInputEl.scrollHeight, 200) + "px";
});

userInputEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) sendMessage();
  }
});

sendBtn.addEventListener("click", sendMessage);

// ── New chat / clear ──────────────────────────────────────────────

function startNewChat() {
  if (sessionId) {
    fetch(`${API_BASE}/api/history/${sessionId}`, { method: "DELETE" }).catch(() => {});
  }
  sessionId = null;
  messagesEl.innerHTML = "";
  messagesEl.appendChild(welcomeEl);
  welcomeEl.style.display = "flex";
  document.getElementById("chatTitle").textContent = "New Conversation";
  activeToolCards = {};
  toolActivity.style.display = "none";
}

newChatBtn.addEventListener("click", startNewChat);
clearBtn.addEventListener("click", startNewChat);

// ── File input ────────────────────────────────────────────────────

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) {
    pendingFile = fileInput.files[0];
    uploadFileName.textContent = pendingFile.name;
    uploadStrip.style.display = "flex";
  }
  fileInput.value = "";
});

uploadCancel.addEventListener("click", () => {
  pendingFile = null;
  uploadStrip.style.display = "none";
});

// Drag & drop onto messages area
messagesEl.addEventListener("dragover", e => {
  e.preventDefault();
  messagesEl.style.outline = "2px dashed var(--green)";
});
messagesEl.addEventListener("dragleave", () => {
  messagesEl.style.outline = "";
});
messagesEl.addEventListener("drop", async e => {
  e.preventDefault();
  messagesEl.style.outline = "";
  const file = e.dataTransfer.files[0];
  if (file) {
    pendingFile = file;
    uploadFileName.textContent = file.name;
    uploadStrip.style.display = "flex";
  }
});

// ── Mobile sidebar ────────────────────────────────────────────────

menuBtn.addEventListener("click", () => {
  sidebar.classList.toggle("open");
  overlay.classList.toggle("show");
});

overlay.addEventListener("click", () => {
  sidebar.classList.remove("open");
  overlay.classList.remove("show");
});

// ── Quick prompt buttons ──────────────────────────────────────────

document.querySelectorAll(".quick-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    userInputEl.value = btn.dataset.prompt;
    updateSendBtn();
    userInputEl.focus();
    // Auto-send
    sendMessage();
    // Close mobile sidebar
    sidebar.classList.remove("open");
    overlay.classList.remove("show");
  });
});

// ── Init ──────────────────────────────────────────────────────────

loadDocuments();
userInputEl.focus();
