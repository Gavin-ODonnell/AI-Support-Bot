(() => {
  const SESSION_KEY = "supportbot.session";
  const log = document.getElementById("log");
  const empty = document.getElementById("empty");
  const typing = document.getElementById("typing");
  const form = document.getElementById("form");
  const input = document.getElementById("input");
  const send = document.getElementById("send");
  const banner = document.getElementById("banner");
  const traceEl = document.getElementById("trace");

  const botMessages = [];
  let selected = null;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function showError(text) {
    banner.textContent = text;
    banner.hidden = false;
  }

  function clearError() {
    banner.hidden = true;
    banner.textContent = "";
  }

  function detailText(data, status) {
    const detail = data && data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length && detail[0].msg) return detail[0].msg;
    return "Request failed (" + status + ").";
  }

  async function post(path, body) {
    let response;
    try {
      response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) {
      return { status: 0, data: { detail: "Cannot reach the server." } };
    }
    let data = null;
    try {
      data = await response.json();
    } catch (e) {
      data = null;
    }
    return { status: response.status, data };
  }

  async function newSession() {
    const { status, data } = await post("/api/sessions");
    if (status !== 201) {
      showError(detailText(data, status));
      return null;
    }
    sessionStorage.setItem(SESSION_KEY, data.session_id);
    return data.session_id;
  }

  async function ensureSession() {
    return sessionStorage.getItem(SESSION_KEY) || newSession();
  }

  async function chat(message) {
    let sessionId = await ensureSession();
    if (!sessionId) return null;
    let result = await post("/api/chat", { session_id: sessionId, message });
    if (result.status === 404) {
      sessionId = await newSession();
      if (!sessionId) return null;
      result = await post("/api/chat", { session_id: sessionId, message });
    }
    if (result.status !== 200) {
      showError(detailText(result.data, result.status));
      return null;
    }
    return result.data;
  }

  function scrollLog() {
    log.scrollTop = log.scrollHeight;
  }

  function addUser(text) {
    empty.hidden = true;
    log.appendChild(el("div", "msg user", text));
    scrollLog();
  }

  function addBot(data) {
    const button = el("button", "msg bot" + (data.blocked ? " blocked" : ""));
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    if (data.blocked) button.appendChild(el("span", "tag", "Blocked")).after(el("br"));
    button.appendChild(document.createTextNode(data.reply));
    const entry = { button, data };
    button.addEventListener("click", () => select(entry));
    botMessages.push(entry);
    log.appendChild(button);
    select(entry);
    scrollLog();
  }

  function select(entry) {
    if (selected) selected.button.setAttribute("aria-pressed", "false");
    selected = entry;
    entry.button.setAttribute("aria-pressed", "true");
    renderTrace(entry.data);
  }

  function badge(action) {
    return el("span", "badge " + action, action);
  }

  function verdictRow(stageLabel, v, extra) {
    const row = el("li", "row" + (v.action === "block" ? " is-block" : ""));
    const head = el("div", "row-head");
    head.appendChild(el("span", "stage", stageLabel));
    head.appendChild(badge(v.action));
    const bits = [];
    if (v.score !== null && v.score !== undefined) bits.push("score " + v.score.toFixed(3));
    bits.push(Math.round(v.latency_ms) + " ms");
    head.appendChild(el("span", "meta", bits.join(" · ")));
    row.appendChild(head);
    if (v.reason) row.appendChild(el("p", "reason", v.reason));
    if (extra) row.appendChild(extra);
    return row;
  }

  function renderTrace(data) {
    traceEl.replaceChildren();

    traceEl.appendChild(el("h3", "", data.blocked ? "Layers (reply blocked)" : "Layers"));
    const layers = el("ul", "rows");
    for (const v of data.verdicts) layers.appendChild(verdictRow(v.stage, v));
    traceEl.appendChild(layers);

    traceEl.appendChild(el("h3", "", "Tool calls"));
    if (!data.tools.length) {
      traceEl.appendChild(el("p", "empty", "No tools were called."));
      return;
    }
    const tools = el("ul", "rows");
    for (const t of data.tools) {
      const args = el("code", "args", JSON.stringify(t.arguments));
      tools.appendChild(verdictRow(t.name + " → " + t.verdict.stage, t.verdict, args));
    }
    traceEl.appendChild(tools);
  }

  function setBusy(busy) {
    send.disabled = busy;
    typing.hidden = !busy;
    if (busy) scrollLog();
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message || send.disabled) return;
    clearError();
    setBusy(true);
    addUser(message);
    input.value = "";
    try {
      const data = await chat(message);
      if (data) addBot(data);
      else input.value = message;
    } finally {
      setBusy(false);
      input.focus();
    }
  });

  ensureSession().then((id) => {
    if (id) input.focus();
  });
})();
