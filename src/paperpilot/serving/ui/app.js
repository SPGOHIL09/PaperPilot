/* PaperPilot UI: plain JS, no build step, no external requests.
   All server text (answers, passages, titles, errors) is rendered with textContent only. */
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const MAX_K = 50;
  const PAUSED = "Answers are paused for now (the LLM budget is used up). Search still works.";

  const state = {
    apiKey: "", // memory only: never written to storage
    paperId: null,
    controller: null,
    requestId: null,
    models: null,
  };

  // ---------- small DOM helpers (textContent only) ----------

  function el(tag, opts, children) {
    const node = document.createElement(tag);
    if (opts) {
      if (opts.text !== undefined && opts.text !== null) node.textContent = String(opts.text);
      if (opts.cls) node.className = opts.cls;
      if (opts.attrs) {
        for (const [name, value] of Object.entries(opts.attrs)) node.setAttribute(name, value);
      }
    }
    for (const child of children || []) node.appendChild(child);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function short(digest) {
    if (!digest) return "n/a";
    const s = String(digest).replace(/^sha256:/, "");
    return s.length > 12 ? s.slice(0, 12) : s;
  }

  function safeUrl(url) {
    // only arXiv links are rendered as links
    return typeof url === "string" && url.startsWith("https://arxiv.org/") ? url : null;
  }

  function headers(json) {
    const h = {};
    if (json) h["Content-Type"] = "application/json";
    if (state.apiKey) h["X-API-Key"] = state.apiKey;
    return h;
  }

  async function readError(resp) {
    // {code, text}: the error body's code (or null) and a line for the user
    const retry = parseInt(resp.headers.get("Retry-After") || "", 10);
    const wait = Number.isInteger(retry) && retry > 0 ? ` Try again in ${retry} s.` : "";
    let code = null;
    let text = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      if (body && body.error) {
        code = body.error.code;
        text = `${body.error.code}: ${body.error.message}`;
      }
    } catch (_) {
      /* not JSON */
    }
    if (code === "rate_limited") text = `Too many requests from your network.${wait}`;
    else if (code === "answer_budget_exhausted")
      text = `Answers are paused: today's answer budget is used up.${wait} Search still works.`;
    else if (code === "llm_budget_exhausted") text = PAUSED;
    else if (code === "unauthorized") text = "This needs a valid API key (see API key below).";
    return { code, text };
  }

  async function errorText(resp) {
    return (await readError(resp)).text;
  }

  function promptForKey(text) {
    showError(text);
    $("key-panel").open = true;
    $("api-key").focus();
  }

  function keyFromFragment() {
    // #key=<key>: kept in memory only, then removed from the address bar (never sent anywhere
    // but the X-API-Key header, never written to the page)
    const params = new URLSearchParams(window.location.hash.slice(1));
    const key = params.get("key");
    if (key === null) return;
    history.replaceState(history.state, "", window.location.pathname + window.location.search);
    if (key) {
      state.apiKey = key;
      $("key-note").textContent = "A key was read from the link (kept in this page's memory only).";
    }
  }

  // ---------- status, errors, timing ----------

  function setStatus(text) {
    $("status").textContent = text;
  }

  function showError(text) {
    const box = $("error");
    box.textContent = text;
    box.hidden = false;
  }

  function showWarning(text) {
    const box = $("warning");
    box.textContent = text;
    box.hidden = false;
  }

  function fmtMs(ms) {
    if (ms === null || ms === undefined) return "n/a";
    return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
  }

  // ---------- models panel ----------

  function row(dl, term, value) {
    dl.appendChild(el("dt", { text: term }));
    dl.appendChild(el("dd", { text: value }));
  }

  function renderModels(info) {
    const box = $("models");
    clear(box);
    const dl = el("dl", { cls: "models" });
    row(dl, "App", `${info.app.version}${info.app.git_commit ? " (" + short(info.app.git_commit) + ")" : ""}`);
    row(dl, "Device", info.device);
    const rel = info.release;
    row(dl, "Release", rel ? rel.id + (rel.overrides.length ? ` (overridden: ${rel.overrides.join(", ")})` : "") : "none");
    const r = info.retriever;
    row(dl, "Retriever", `${r.name} [${r.label}]`);
    row(dl, "Embedding model", `${r.embedding_model} (digest ${short(r.model_digest || r.weights_sha256)})`);
    row(dl, "Index", `${r.collection}, ${r.points ?? "?"} chunks, chunks digest ${short(r.chunks_digest)}`);
    if (info.reranker) {
      row(dl, "Reranker", `${info.reranker.name} [${info.reranker.label}] (digest ${short(info.reranker.digest)})`);
    } else {
      row(dl, "Reranker", "none loaded");
    }
    const llm = info.llm;
    row(dl, "LLM", `${llm.model} (digest ${short(llm.ollama_digest)})`);
    row(dl, "Prompt", llm.prompt_version);
    const reach = llm.reachable === true ? "yes" : llm.reachable === false ? "no" : "not checked";
    row(dl, "LLM reachable at startup", reach);
    row(dl, "Search modes", info.search.available_modes.join(", "));
    box.appendChild(dl);
  }

  function applyModels(info) {
    state.models = info;
    renderModels(info);
    const mode = $("mode");
    clear(mode);
    for (const m of info.search.available_modes) {
      const opt = el("option", { text: m, attrs: { value: m } });
      if (m === info.search.default_mode) opt.selected = true;
      mode.appendChild(opt);
    }
    $("k").value = String(Math.min(info.search.top_k, MAX_K));
    const rerank = $("rerank");
    if (!info.reranker) {
      rerank.checked = false;
      rerank.disabled = true;
    }
    $("log-notice").hidden = info.public_search !== true;
    if (info.public_search === true && !state.apiKey) {
      $("key-note").textContent = "Search works without a key; Ask needs one (or a link ending in #key=...).";
    }
    if (info.llm.reachable === false) {
      showWarning("Warning: the LLM was not reachable when the server started; answers may fail.");
    }
  }

  async function loadModels() {
    try {
      const resp = await fetch("v1/models");
      if (!resp.ok) {
        showError(`Models unavailable (${await errorText(resp)}). Is the server ready?`);
        return;
      }
      applyModels(await resp.json());
    } catch (err) {
      showError(`Could not reach the server: ${err}`);
    }
  }

  // ---------- paper scope ----------

  let paperTimer = null;

  function setPaper(paper) {
    state.paperId = paper ? paper.paper_id : null;
    $("paper-scope").textContent = paper
      ? `Asking about: ${paper.title} (${paper.paper_id})`
      : "Searching all papers.";
    $("paper-clear").hidden = !paper;
    clear($("paper-results"));
  }

  async function searchPapers(q) {
    const list = $("paper-results");
    if (!q) {
      clear(list);
      return;
    }
    try {
      const resp = await fetch(`v1/papers?q=${encodeURIComponent(q)}&limit=10`, {
        headers: headers(false), // the key, when one is set (the catalog is private)
      });
      if (!resp.ok) {
        clear(list);
        list.appendChild(el("li", { text: await errorText(resp) }));
        return;
      }
      const body = await resp.json();
      clear(list);
      if (body.papers.length === 0) {
        list.appendChild(el("li", { text: "No matching papers.", cls: "note" }));
        return;
      }
      for (const p of body.papers) {
        const btn = el("button", { text: `${p.title} (${p.paper_id})`, attrs: { type: "button" } });
        btn.addEventListener("click", () => setPaper(p));
        list.appendChild(el("li", null, [btn]));
      }
    } catch (err) {
      clear(list);
      list.appendChild(el("li", { text: `Paper search failed: ${err}` }));
    }
  }

  // ---------- passages ----------

  function renderPassages(passages) {
    const list = $("passages");
    clear(list);
    for (const p of passages) {
      const badges = el("div", { cls: "badges" }, [
        el("span", { text: `[${p.n}]`, cls: "badge num" }),
        el("span", { text: `${p.score_kind} ${Number(p.score).toFixed(3)}`, cls: "badge" }),
      ]);
      if (p.score_kind === "reranker") {
        badges.appendChild(
          el("span", { text: `stage-1 rank #${p.stage1_rank} -> #${p.n}`, cls: "badge rerank" })
        );
      }
      const url = safeUrl(p.url);
      const title = url
        ? el("a", { text: p.title, attrs: { href: url, target: "_blank", rel: "noopener noreferrer" } })
        : el("span", { text: p.title });
      const card = el(
        "li",
        { cls: "passage", attrs: { id: `passage-${p.n}`, tabindex: "-1" } },
        [
          badges,
          el("h3", null, [title]),
          el("p", { text: `${p.section} · arXiv ${p.paper_id}`, cls: "section" }),
          el("p", { text: p.text, cls: "text" }),
        ]
      );
      list.appendChild(card);
    }
  }

  function focusPassage(n) {
    const card = $(`passage-${n}`);
    if (!card) return;
    for (const c of document.querySelectorAll(".passage.highlight")) c.classList.remove("highlight");
    card.classList.add("highlight");
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "center" });
    card.focus({ preventScroll: true });
  }

  function markCited(citations) {
    const cited = new Set(citations.map((c) => c.n));
    for (const card of document.querySelectorAll(".passage")) {
      const n = Number(card.id.replace("passage-", ""));
      card.classList.toggle("cited", cited.has(n));
    }
  }

  // ---------- final answer with citation chips ----------

  function renderAnswer(resp) {
    const box = $("answer");
    clear(box);
    const valid = new Set(resp.citations.map((c) => c.n));
    const parts = resp.answer.split(/(\[\d+\])/);
    for (const part of parts) {
      const m = /^\[(\d+)\]$/.exec(part);
      if (m && valid.has(Number(m[1]))) {
        const n = Number(m[1]);
        const chip = el("button", {
          text: `[${n}]`,
          cls: "chip",
          attrs: { type: "button", "aria-label": `Show passage ${n}` },
        });
        chip.addEventListener("click", () => focusPassage(n));
        box.appendChild(chip);
      } else if (part) {
        box.appendChild(document.createTextNode(part));
      }
    }
    $("abstained").hidden = !resp.abstained;
    const invalid = $("invalid");
    if (resp.invalid_citations.length > 0) {
      invalid.textContent = `Citations not matching any passage (shown as plain text): ${resp.invalid_citations
        .map((n) => `[${n}]`)
        .join(" ")}`;
      invalid.hidden = false;
    }
    markCited(resp.citations);
  }

  // ---------- asking ----------

  function resetAnswer() {
    $("error").hidden = true;
    $("error").textContent = "";
    $("warning").hidden = true;
    $("warning").textContent = "";
    $("abstained").hidden = true;
    $("invalid").hidden = true;
    $("timing").textContent = "";
    $("feedback").hidden = true;
    $("feedback-status").textContent = "";
    $("thumb-up").disabled = false;
    $("thumb-down").disabled = false;
    clear($("answer"));
    clear($("passages"));
    state.requestId = null;
  }

  function buildRequest(query) {
    const body = { query, rerank: $("rerank").checked };
    const k = parseInt($("k").value, 10);
    if (Number.isInteger(k) && k >= 1 && k <= MAX_K) body.k = k;
    if ($("mode").value) body.mode = $("mode").value;
    if (state.paperId) body.paper_id = state.paperId;
    return body;
  }

  function setBusy(busy) {
    $("submit").disabled = busy;
    $("search").disabled = busy;
    $("stop").disabled = !busy;
    $("answer").setAttribute("aria-busy", busy ? "true" : "false");
  }

  async function ask(query) {
    resetAnswer();
    if (!state.apiKey && state.models && state.models.public_search === true) {
      // search is open, answers are not: ask for the key before sending anything
      promptForKey("Ask needs an API key: enter it below, or use Search only.");
      return;
    }
    setBusy(true);
    document.body.dataset.asked = "1";
    setStatus("Retrieving passages...");
    const controller = new AbortController();
    state.controller = controller;
    const t0 = performance.now();
    let firstToken = null;
    let finished = false;
    const answerBox = $("answer");

    function onEvent(name, raw) {
      let data;
      try {
        data = JSON.parse(raw);
      } catch (_) {
        return;
      }
      if (name === "meta") {
        state.requestId = data.request_id;
      } else if (name === "passages") {
        renderPassages(data.passages);
        setStatus(data.passages.length ? "Generating the answer..." : "No passages found.");
      } else if (name === "token") {
        if (firstToken === null) firstToken = performance.now() - t0;
        answerBox.appendChild(document.createTextNode(data.text));
      } else if (name === "answer") {
        finished = true;
        const resp = data.response;
        state.requestId = resp.request_id;
        renderAnswer(resp);
        const total = performance.now() - t0;
        const server = resp.timings;
        $("timing").textContent =
          `First token ${fmtMs(firstToken)}, total ${fmtMs(total)} ` +
          `(server: first token ${fmtMs(server.first_token_ms)}, total ${fmtMs(server.total_ms)})` +
          (resp.cached ? ", cached answer" : "");
        $("feedback").hidden = false;
        setStatus("Done.");
      } else if (name === "error") {
        finished = true;
        if (data.error.code === "llm_budget_exhausted") {
          // the passages above were already sent: search still works
          showError(PAUSED);
          setStatus("Answers paused.");
          return;
        }
        showError(`${data.error.code}: ${data.error.message} (request ${data.error.request_id})`);
        setStatus("Failed.");
      }
    }

    try {
      const resp = await fetch("v1/ask/stream", {
        method: "POST",
        headers: { ...headers(true), Accept: "text/event-stream" },
        body: JSON.stringify(buildRequest(query)),
        signal: controller.signal,
      });
      if (!resp.ok || !resp.body) {
        const err = await readError(resp);
        if (err.code === "unauthorized") promptForKey(err.text);
        else showError(err.text);
        setStatus(err.code && err.code.endsWith("budget_exhausted") ? "Answers paused." : "Failed.");
        return;
      }
      const parser = createSSEParser(onEvent);
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parser.push(decoder.decode(value, { stream: true }));
      }
      parser.push(decoder.decode());
      parser.end();
      if (!finished) {
        showError("The stream ended before the answer was complete.");
        setStatus("Failed.");
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        setStatus("Stopped.");
      } else {
        showError(`Request failed: ${err}`);
        setStatus("Failed.");
      }
    } finally {
      state.controller = null;
      setBusy(false);
    }
  }

  async function search(query) {
    // retrieval only: no key needed when the server reports public_search
    resetAnswer();
    setBusy(true);
    document.body.dataset.asked = "1";
    setStatus("Searching...");
    const t0 = performance.now();
    try {
      const resp = await fetch("v1/search", {
        method: "POST",
        headers: headers(true),
        body: JSON.stringify(buildRequest(query)),
      });
      if (!resp.ok) {
        const err = await readError(resp);
        if (err.code === "unauthorized") promptForKey(err.text);
        else showError(err.text);
        setStatus("Failed.");
        return;
      }
      const body = await resp.json();
      renderPassages(body.passages);
      $("timing").textContent = `Total ${fmtMs(performance.now() - t0)} (server: ${fmtMs(body.timings.total_ms)})`;
      setStatus(body.passages.length ? "Passages only (no generated answer)." : "No passages found.");
    } catch (err) {
      showError(`Request failed: ${err}`);
      setStatus("Failed.");
    } finally {
      setBusy(false);
    }
  }

  async function sendFeedback(rating) {
    if (!state.requestId) return;
    $("thumb-up").disabled = true;
    $("thumb-down").disabled = true;
    const status = $("feedback-status");
    try {
      const resp = await fetch("v1/feedback", {
        method: "POST",
        headers: headers(true),
        body: JSON.stringify({ request_id: state.requestId, rating }),
      });
      if (!resp.ok) {
        status.textContent = `Feedback failed: ${await errorText(resp)}`;
        $("thumb-up").disabled = false;
        $("thumb-down").disabled = false;
        return;
      }
      const body = await resp.json();
      status.textContent = body.stored ? "Thanks, feedback recorded." : "Thanks (feedback logging is off on this server).";
    } catch (err) {
      status.textContent = `Feedback failed: ${err}`;
      $("thumb-up").disabled = false;
      $("thumb-down").disabled = false;
    }
  }

  // ---------- wiring ----------

  function questionOrWarn() {
    const query = $("question").value.trim();
    if (!query) {
      showError("Type a question first.");
      $("question").focus();
    }
    return query;
  }

  function init() {
    keyFromFragment();
    // a #key= link pasted into an open tab changes only the fragment: no page load
    window.addEventListener("hashchange", keyFromFragment);
    $("ask-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const query = questionOrWarn();
      if (query) ask(query);
    });
    $("search").addEventListener("click", () => {
      const query = questionOrWarn();
      if (query) search(query);
    });
    $("question").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) {
        ev.preventDefault();
        $("ask-form").requestSubmit();
      }
    });
    $("stop").addEventListener("click", () => {
      if (state.controller) state.controller.abort();
    });
    $("api-key").addEventListener("input", (ev) => {
      state.apiKey = ev.target.value;
    });
    $("paper-search").addEventListener("input", (ev) => {
      clearTimeout(paperTimer);
      const q = ev.target.value.trim();
      paperTimer = setTimeout(() => searchPapers(q), 250);
    });
    $("paper-clear").addEventListener("click", () => {
      setPaper(null);
      $("paper-search").value = "";
      $("paper-search").focus();
    });
    $("thumb-up").addEventListener("click", () => sendFeedback("up"));
    $("thumb-down").addEventListener("click", () => sendFeedback("down"));
    loadModels();
  }

  init();

  // ---------- theme toggle (memory only: follows the system until toggled) ----------
  (function theme() {
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    const root = document.documentElement;
    const mq = window.matchMedia("(prefers-color-scheme: light)");
    const current = () => root.dataset.theme || (mq.matches ? "light" : "dark");
    const label = () => {
      btn.setAttribute("aria-label", current() === "dark" ? "Switch to light theme" : "Switch to dark theme");
      const tl = btn.querySelector(".theme-label");
      if (tl) tl.textContent = current() === "dark" ? "Light" : "Dark";
    };
    btn.addEventListener("click", () => {
      root.dataset.theme = current() === "dark" ? "light" : "dark";
      label();
    });
    mq.addEventListener("change", label);
    label();
  })();
})();
