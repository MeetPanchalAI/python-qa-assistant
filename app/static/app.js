/* PyTutor chat client — vanilla JS, no build step.
 * Threads a conversation via conversation_id (server keeps the real history) and
 * mirrors the transcript in localStorage so a reload continues the same chat. */

function highlightCodeBlocks(root) {
  if (typeof hljs === "undefined") return;
  root.querySelectorAll("pre code").forEach((block) => hljs.highlightElement(block));
}

marked.setOptions({ gfm: true, breaks: true });

const LAYERS = [
  { key: "unblock", icon: "🚀", label: "Unblock" },
  { key: "understand", icon: "💡", label: "Understand" },
  { key: "grow", icon: "🌱", label: "Grow" },
];

const STORE_KEY = "pytutor.chat.v1";

const thread = document.getElementById("thread");
const welcome = document.getElementById("welcome");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");

let conversationId = null;
let history = []; // [{role:"user", text} | {role:"bot", data}]
let busy = false;

/* ---- persistence (continue the chat across reloads) ---- */

function persist() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify({ conversationId, history }));
  } catch (_) {
    /* storage unavailable (private mode) — chat still works for this session */
  }
}

function restore() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
  } catch (_) {
    saved = null;
  }
  if (!saved || !Array.isArray(saved.history) || saved.history.length === 0) return;
  conversationId = saved.conversationId || null;
  history = saved.history;
  for (const m of history) {
    if (m.role === "user") addMessage("user").textContent = m.text;
    else renderAnswer(addMessage("bot"), m.data);
  }
}

/* ---- helpers ---- */

function el(tag, cls, html) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html !== undefined) n.innerHTML = html;
  return n;
}

function scrollDown() {
  thread.scrollTop = thread.scrollHeight;
}

function md(text) {
  const frag = el("div", "layer-body");
  frag.innerHTML = marked.parse(text || "");
  highlightCodeBlocks(frag);
  return frag;
}

function addMessage(role) {
  if (welcome && welcome.parentNode) welcome.remove();
  const msg = el("div", `msg ${role}`);
  const bubble = el("div", "bubble");
  msg.appendChild(bubble);
  thread.appendChild(msg);
  scrollDown();
  return bubble;
}

/* ---- rendering the agent answer ---- */

function renderAnswer(bubble, data) {
  bubble.innerHTML = "";

  if (data.needs_clarification) {
    const c = el("div", "clarify");
    c.appendChild(el("span", "dot", "🤔"));
    c.appendChild(el("div", "q", data.needs_clarification));
    bubble.appendChild(c);
  } else {
    for (const { key, icon, label } of LAYERS) {
      const text = (data.answer && data.answer[key]) || "";
      if (!text.trim()) continue;
      const layer = el("div", "layer");
      const head = el("div", "layer-head");
      head.appendChild(el("span", "dot", icon));
      head.appendChild(el("span", null, label));
      layer.appendChild(head);
      layer.appendChild(md(text));
      bubble.appendChild(layer);
    }
  }

  // meta pills
  const meta = el("div", "meta");
  if (data.confidence) {
    meta.appendChild(el("span", `pill conf-${data.confidence}`, `${data.confidence} confidence`));
  }
  meta.appendChild(
    el("span", `pill ${data.grounded ? "grounded" : ""}`,
      data.grounded ? "📚 grounded in sources" : "💭 general knowledge")
  );
  bubble.appendChild(meta);

  // sources
  if (data.sources && data.sources.length) {
    const det = el("details", "sources");
    det.appendChild(el("summary", null, `${data.sources.length} source${data.sources.length > 1 ? "s" : ""}`));
    for (const s of data.sources) {
      const a = el("a", "source");
      a.href = s.url || "#";
      a.target = "_blank";
      a.rel = "noopener";
      a.appendChild(el("div", "t", escapeHtml(s.title || "Untitled")));
      const bits = [];
      if (s.score != null) bits.push(`score ${s.score}`);
      if (s.date) bits.push(s.date);
      a.appendChild(el("div", "s", bits.join(" · ") || "Stack Overflow"));
      det.appendChild(a);
    }
    bubble.appendChild(det);
  }
  scrollDown();
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

/* ---- send flow ---- */

async function send(text) {
  if (busy || !text.trim()) return;
  busy = true;
  sendBtn.disabled = true;

  addMessage("user").textContent = text;
  history.push({ role: "user", text });
  persist();
  input.value = "";
  input.style.height = "auto";

  const botBubble = addMessage("bot");
  botBubble.appendChild(el("div", "typing", "<i></i><i></i><i></i>"));

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: text, conversation_id: conversationId }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    conversationId = data.conversation_id || conversationId;
    renderAnswer(botBubble, data);
    history.push({ role: "bot", data });
    persist();
  } catch (err) {
    botBubble.innerHTML = "";
    botBubble.appendChild(el("div", "error", "⚠️ " + escapeHtml(err.message)));
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

/* ---- events ---- */

sendBtn.addEventListener("click", () => send(input.value));

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send(input.value);
  }
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
});

document.getElementById("examples")?.addEventListener("click", (e) => {
  if (e.target.classList.contains("chip")) send(e.target.textContent);
});

document.getElementById("new-chat").addEventListener("click", () => {
  conversationId = null;
  history = [];
  persist();
  thread.innerHTML = "";
  thread.appendChild(welcome);
  input.focus();
});

/* ---- boot: restore any prior conversation ---- */
restore();
