(() => {
  "use strict";

  const ORDER = ["data", "model", "train", "sample", "scale"];
  const TITLES = {
    data: "01 数据 · 训练舱", model: "02 结构 · 训练舱", train: "03 训练 · 训练舱",
    sample: "04 生成 · 训练舱", scale: "05 放大 · 训练舱",
  };
  const STATE_LABEL = {
    idle: "未开始", preparing: "准备中", training: "训练中", finishing: "收尾中", done: "已完成", error: "出错",
  };
  const BLANK = "先完成第 3 课的真实训练，这里会出现它写的字。";

  const state = {
    course: null, status: null, samples: null, current: "data",
    sampleIdx: 0, promptIdx: 0, maskRow: 3, starting: false,
    samplesKey: "", tabsKey: "",
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const setText = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };
  const pad2 = (n) => String(n).padStart(2, "0");

  async function fetchJSON(url, options) {
    const response = await fetch(url, { cache: "no-store", ...(options || {}) });
    let payload = null;
    try { payload = await response.json(); } catch (_) {}
    if (!response.ok) {
      throw new Error((payload && (payload.error || payload.message)) || ("请求失败 " + response.status));
    }
    return payload;
  }

  async function init() {
    bindEvents();
    updateCalc();
    try {
      await Promise.all([loadCourse(), loadSamples()]);
    } catch (error) {
      console.error(error);
      setText("machineChipText", "界面后端未连接");
    }
    renderMask();
    renderSamples();
    routeFromHash();
    await refreshStatus();
    setInterval(() => { refreshStatus().catch(() => {}); }, 900);
    window.addEventListener("resize", () => { if (state.current === "train") drawLossChart(); });
  }

  function bindEvents() {
    document.addEventListener("click", (event) => {
      const goto = event.target.closest("[data-goto]");
      if (goto) navigate(goto.dataset.goto);
    });
    window.addEventListener("hashchange", routeFromHash);

    const nextSample = document.getElementById("nextSample");
    if (nextSample) nextSample.addEventListener("click", () => {
      if (!state.course) return;
      state.sampleIdx = (state.sampleIdx + 1) % state.course.contexts.length;
      renderSample();
    });

    const maskGrid = document.getElementById("maskGrid");
    if (maskGrid) maskGrid.addEventListener("click", (event) => {
      const cell = event.target.closest(".mask-cell");
      if (!cell) return;
      state.maskRow = Number(cell.dataset.row);
      renderMask();
      const current = $(".mask-cell.is-current", maskGrid);
      if (current) current.focus({ preventScroll: true });
    });

    const startBtn = document.getElementById("startBtn");
    if (startBtn) startBtn.addEventListener("click", startTraining);
    const postBtn = document.getElementById("postTrainBtn");
    if (postBtn) postBtn.addEventListener("click", () => navigate("sample"));

    const tabs = document.getElementById("sampleTabs");
    if (tabs) tabs.addEventListener("click", (event) => {
      const tab = event.target.closest(".sample-tab");
      if (!tab || tab.disabled) return;
      state.promptIdx = Number(tab.dataset.index);
      renderSamples();
    });

    ["calcN", "calcD"].forEach((id) => {
      const input = document.getElementById(id);
      if (input) input.addEventListener("input", updateCalc);
    });
  }

  /* ── navigation ───────────────────────── */
  function navigate(id) {
    if (!ORDER.includes(id)) return;
    if (location.hash === "#" + id) routeFromHash();
    else location.hash = id;
  }

  function routeFromHash() {
    let id = location.hash.replace(/^#/, "");
    if (!ORDER.includes(id)) {
      const queryLesson = new URLSearchParams(location.search).get("lesson");
      if (ORDER.includes(queryLesson)) id = queryLesson;
    }
    if (!ORDER.includes(id)) { id = "data"; history.replaceState(null, "", "#data"); }
    state.current = id;
    ORDER.forEach((key) => {
      const section = document.querySelector('[data-lesson="' + key + '"]');
      if (section) section.hidden = key !== id;
    });
    $$(".lesson-link, .stage-tab").forEach((button) => {
      const active = button.dataset.goto === id;
      button.classList.toggle("is-active", active);
      if (button.classList.contains("lesson-link")) button.setAttribute("aria-current", active ? "step" : "false");
    });
    document.title = TITLES[id] || TITLES.data;
    const main = document.getElementById("main");
    if (main) main.scrollTop = 0;
    window.scrollTo(0, 0);
    if (id === "train") requestAnimationFrame(drawLossChart);
    if (id === "sample") { loadSamples().catch(() => {}).finally(renderSamples); }
  }

  /* ── lesson 01: data & tokenizer ───────── */
  async function loadCourse() {
    state.course = await fetchJSON("/api/course");
    renderSample();
  }

  const glyphOf = (ch) => ch === "\n" ? "↵" : (ch === " " ? "·" : ch);

  function renderSample() {
    if (!state.course) return;
    const contexts = state.course.contexts;
    const raw = contexts[state.sampleIdx];
    const x = raw.slice(0, 12);
    const y = raw.slice(1, 13);
    const vocab = new Map([...state.course.vocab].map((ch, i) => [ch, i]));
    setText("sampleIndex", pad2(state.sampleIdx + 1) + " / " + pad2(contexts.length));
    setText("contextRaw", raw);
    fillTokens(document.getElementById("inputTokens"), x, vocab, "x");
    fillTokens(document.getElementById("targetTokens"), y, vocab, "y");
  }

  function fillTokens(container, text, vocab, cls) {
    if (!container) return;
    container.replaceChildren();
    container.classList.remove("x", "y");
    container.classList.add(cls);
    for (const ch of text) {
      const token = document.createElement("span");
      token.className = "token";
      token.title = JSON.stringify(ch);
      const glyph = document.createElement("span");
      glyph.className = "glyph";
      glyph.textContent = glyphOf(ch);
      const id = document.createElement("span");
      id.className = "id";
      id.textContent = String(vocab.get(ch));
      token.append(glyph, id);
      token.setAttribute("aria-label", "字符 " + (glyphOf(ch) === "·" ? "空格" : glyphOf(ch)) + "，编号 " + vocab.get(ch));
      container.append(token);
    }
  }

  /* ── lesson 02: causal mask ────────────── */
  function renderMask() {
    const grid = document.getElementById("maskGrid");
    if (!grid) return;
    const n = 8;
    const selected = state.maskRow;
    grid.replaceChildren();
    for (let row = 0; row < n; row++) {
      const label = document.createElement("span");
      label.className = "mask-rowlabel" + (row === selected ? " is-current" : "");
      label.textContent = String(row + 1);
      grid.append(label);
      for (let col = 0; col < n; col++) {
        const allowed = col <= row;
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "mask-cell " + (allowed ? "is-open" : "is-shut") + (row === selected ? " is-current" : "");
        cell.dataset.row = String(row);
        cell.tabIndex = row === selected ? 0 : -1;
        cell.textContent = allowed ? "●" : "·";
        cell.setAttribute("aria-label", "第 " + (row + 1) + " 个位置看第 " + (col + 1) + " 个位置：" + (allowed ? "可以关注" : "被遮住"));
        cell.title = "查询 " + (row + 1) + " → 键 " + (col + 1) + (allowed ? " · 可见" : " · 遮罩");
        grid.append(cell);
      }
    }
    setText("maskReadout", "第 " + (selected + 1) + " 个位置能看到第 1–" + (selected + 1) + " 位（含自己）。");
  }

  /* ── lesson 03: live training ──────────── */
  function formatTime(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    return pad2(Math.floor(s / 60)) + ":" + pad2(s % 60);
  }

  function formatTokens(n) {
    if (!n) return "0";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " k";
    return String(n);
  }

  async function refreshStatus() {
    try {
      const previous = state.status;
      const status = await fetchJSON("/api/status");
      state.status = status;
      renderStatus(status);
      if (status.state === "done" && (!previous || previous.state !== "done")) {
        await loadSamples().catch(() => {});
        renderSamples();
      }
    } catch (error) {
      setText("machineChipText", "界面后端未连接");
      console.error(error);
    }
  }

  function renderStatus(status) {
    if (!status) return;
    const s = status;
    const stateName = s.state || "idle";
    const active = ["training", "preparing", "finishing"].includes(stateName);
    const chip = document.getElementById("machineChip");
    if (chip) {
      chip.classList.toggle("is-training", active);
      chip.classList.toggle("is-done", stateName === "done");
      chip.classList.toggle("is-error", stateName === "error");
    }
    if (stateName === "training") setText("machineChipText", "本机 M3 Ultra · 训练中 " + s.step + "/" + s.total_steps);
    else if (stateName === "preparing") setText("machineChipText", "本机 M3 Ultra · 准备训练…");
    else if (stateName === "finishing") setText("machineChipText", "本机 M3 Ultra · 正在收尾…");
    else if (stateName === "done") setText("machineChipText", "本机 M3 Ultra · 训练完成");
    else if (stateName === "error") setText("machineChipText", "本机 M3 Ultra · 训练中断");
    else setText("machineChipText", "本机 M3 Ultra · MPS 就绪");

    const pill = document.getElementById("statusPill");
    if (pill) { pill.dataset.state = stateName; pill.textContent = STATE_LABEL[stateName] || stateName; }
    const loss = document.getElementById("lossValue");
    if (loss) {
      loss.classList.toggle("is-idle", stateName === "idle" || stateName === "error");
      const value = (typeof s.train_loss === "number") ? s.train_loss : (s.history && s.history[0] && s.history[0].loss) || 4.174;
      loss.textContent = (stateName === "preparing" && typeof s.train_loss !== "number") ? "—" : Number(value).toFixed(3);
    }
    const baseLoss = (s.history && s.history[0] && s.history[0].loss) || 4.174;
    let note = "这是随机猜 65 个字符的损失。";
    if (stateName === "preparing") note = "正在加载语料、生成训练前的样本…";
    else if (stateName === "training" && typeof s.train_loss === "number") {
      const down = Math.max(0, (1 - s.train_loss / baseLoss) * 100);
      note = "比随机猜低了 " + down.toFixed(0) + "%。曲线还在动。";
    } else if (stateName === "finishing") note = "正在保存最终权重，并生成训练后的样本。";
    else if (stateName === "done") {
      const down = Math.max(0, (1 - s.train_loss / baseLoss) * 100);
      note = "训练完成：比随机猜低了 " + down.toFixed(0) + "%。";
    } else if (stateName === "error") note = s.error || "训练进程异常退出，可以重试。";
    setText("lossNote", note);
    setText("stepValue", String(s.step || 0));
    setText("valValue", typeof s.val_loss === "number" ? s.val_loss.toFixed(3) : "—");
    setText("timeValue", formatTime(s.elapsed));
    setText("tokensValue", formatTokens(s.tokens_seen));
    const fill = document.getElementById("progressFill");
    if (fill) fill.style.width = Math.max(0, Math.min(100, (s.step / s.total_steps) * 100)) + "%";
    const hint = document.getElementById("chartHint");
    if (hint) hint.hidden = stateName !== "idle";

    const startBtn = document.getElementById("startBtn");
    const postBtn = document.getElementById("postTrainBtn");
    if (startBtn) {
      startBtn.disabled = false;
      if (stateName === "idle") startBtn.textContent = "开始 1,400 步训练";
      else if (stateName === "error") startBtn.textContent = "重新开始训练";
      else if (stateName === "preparing") { startBtn.disabled = true; startBtn.textContent = "正在准备模型和样本…"; }
      else if (stateName === "training") { startBtn.disabled = true; startBtn.textContent = "训练进行中…"; }
      else if (stateName === "finishing") { startBtn.disabled = true; startBtn.textContent = "正在保存最终样本…"; }
      else if (stateName === "done") { startBtn.hidden = true; }
      if (stateName !== "done") startBtn.hidden = false;
      if (state.starting && active) startBtn.disabled = true;
    }
    if (postBtn) postBtn.hidden = stateName !== "done";

    const headline = document.getElementById("trainHeadline");
    const subline = document.getElementById("trainSubline");
    if (headline) {
      if (stateName === "idle") headline.textContent = "准备好就按下去。";
      else if (stateName === "preparing") headline.textContent = "正在叫醒模型…";
      else if (stateName === "training") headline.textContent = "第 " + s.step + " 步，共 " + s.total_steps + " 步。";
      else if (stateName === "finishing") headline.textContent = "正在收尾：保存权重与生成样本。";
      else if (stateName === "done") headline.textContent = "训练完成。它已经准备好写字了。";
      else if (stateName === "error") headline.textContent = "训练中断了。可以再试一次。";
    }
    if (subline) {
      if (stateName === "idle") subline.textContent = "真实的前向、反向传播和参数更新会在这台 Mac 上发生。";
      else if (stateName === "training") subline.textContent = "每个 step 取 4,096 个 token；MPS 正在做矩阵乘法。";
      else if (stateName === "done") subline.textContent = "验证损失 " + (s.val_history && s.val_history[0] ? s.val_history[0].loss.toFixed(2) : "4.19") + " → " + (typeof s.val_loss === "number" ? s.val_loss.toFixed(2) : "—") + "。接下来，冷启动生成。";
      else if (stateName === "error") subline.textContent = "错误信息：" + (s.error || "请查看 train.log");
    }

    if (state.current === "train") drawLossChart();
  }

  async function startTraining() {
    const button = document.getElementById("startBtn");
    if (!button || button.disabled || state.starting) return;
    state.starting = true;
    button.disabled = true;
    button.textContent = "正在启动…";
    try {
      await fetchJSON("/api/train/start", { method: "POST" });
      setText("trainHeadline", "正在叫醒模型…");
      setText("trainSubline", "先加载语料、生成训练前的样本，然后把它们送上 MPS。");
      setTimeout(() => { refreshStatus().catch(() => {}); }, 260);
    } catch (error) {
      state.starting = false;
      button.disabled = false;
      button.textContent = "重新开始训练";
      setText("trainHeadline", "没能启动训练");
      setText("trainSubline", error.message || "请确认本地界面后端仍在运行。");
      return;
    }
    state.starting = false;
  }

  function drawLossChart() {
    const status = state.status;
    const canvas = document.getElementById("lossChart");
    if (!status || !canvas) return;
    const width = canvas.clientWidth;
    if (width < 20) return;
    const height = 270;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth; canvas.height = pixelHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const left = 42, right = 12, top = 16, bottom = 26;
    const plotW = width - left - right;
    const plotH = height - top - bottom;
    const total = status.total_steps || 1400;
    const yMin = 1.0, yMax = 4.5;
    const xScale = (step) => left + (Math.max(0, Math.min(total, step)) / total) * plotW;
    const yScale = (loss) => top + (1 - (Math.max(yMin, Math.min(yMax, loss)) - yMin) / (yMax - yMin)) * plotH;

    ctx.lineWidth = 1;
    ctx.font = '10px "SF Mono", Menlo, Monaco, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (const tick of [1, 2, 3, 4]) {
      const y = Math.round(yScale(tick)) + 0.5;
      ctx.strokeStyle = "rgba(201, 238, 212, .09)";
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
      ctx.fillStyle = "rgba(143, 167, 155, .92)";
      ctx.fillText(tick.toFixed(1), left - 9, y);
    }
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "center";
    for (const tick of [0, 350, 700, 1050, 1400]) {
      ctx.fillStyle = "rgba(143, 167, 155, .85)";
      ctx.fillText(String(tick), xScale(tick), height - 8);
    }

    const baseLoss = (status.history && status.history[0] && status.history[0].loss) || 4.174;
    if (baseLoss >= yMin && baseLoss <= yMax) {
      const by = yScale(baseLoss);
      ctx.save();
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = "rgba(242, 180, 95, .52)";
      ctx.beginPath(); ctx.moveTo(left, by); ctx.lineTo(width - right, by); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "rgba(242, 180, 95, .8)";
      ctx.textAlign = "right";
      ctx.font = '10px "SF Mono", Menlo, Monaco, monospace';
      ctx.fillText("随机猜 4.17", width - right, by - 7);
      ctx.textAlign = "center";
    }

    const hist = Array.isArray(status.history) ? status.history.filter((p) => Number.isFinite(p.loss)) : [];
    if (hist.length) {
      if (hist.length > 1) {
        ctx.beginPath();
        ctx.moveTo(xScale(hist[0].step), yScale(hist[0].loss));
        for (let i = 1; i < hist.length; i++) ctx.lineTo(xScale(hist[i].step), yScale(hist[i].loss));
        ctx.lineTo(xScale(hist[hist.length - 1].step), top + plotH);
        ctx.lineTo(xScale(hist[0].step), top + plotH);
        ctx.closePath();
        const gradient = ctx.createLinearGradient(0, top, 0, top + plotH);
        gradient.addColorStop(0, "rgba(216, 255, 102, .16)");
        gradient.addColorStop(1, "rgba(216, 255, 102, 0)");
        ctx.fillStyle = gradient;
        ctx.fill();
      }
      ctx.beginPath();
      hist.forEach((p, i) => { const x = xScale(p.step), y = yScale(p.loss); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.strokeStyle = "#d8ff66"; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.lineCap = "round";
      ctx.stroke();
      const last = hist[hist.length - 1];
      const lx = xScale(last.step), ly = yScale(last.loss);
      if (["training", "preparing", "finishing"].includes(status.state)) {
        ctx.beginPath(); ctx.arc(lx, ly, 7, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(216, 255, 102, .25)"; ctx.lineWidth = 1; ctx.stroke();
      }
      ctx.beginPath(); ctx.arc(lx, ly, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = "#d8ff66"; ctx.fill();
      ctx.strokeStyle = "#0d211a"; ctx.lineWidth = 2; ctx.stroke();
    }

    const val = Array.isArray(status.val_history) ? status.val_history.filter((p) => Number.isFinite(p.loss)) : [];
    if (val.length) {
      ctx.beginPath();
      val.forEach((p, i) => { const x = xScale(p.step), y = yScale(p.loss); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.strokeStyle = "#f2b45f"; ctx.lineWidth = 1.5; ctx.lineJoin = "round"; ctx.stroke();
      for (const p of val) {
        ctx.beginPath(); ctx.arc(xScale(p.step), yScale(p.loss), 3, 0, Math.PI * 2);
        ctx.fillStyle = "#07130f"; ctx.fill(); ctx.strokeStyle = "#f2b45f"; ctx.lineWidth = 1.5; ctx.stroke();
      }
    }
  }

  /* ── lesson 04: samples ────────────────── */
  async function loadSamples() {
    state.samples = await fetchJSON("/api/samples");
    return state.samples;
  }

  function shortPrompt(prompt) {
    const oneLine = String(prompt).replace(/\n/g, " ").trim();
    return oneLine.length > 22 ? oneLine.slice(0, 22) + "…" : oneLine;
  }

  function fillSample(element, sample) {
    if (!element || !sample) return;
    element.replaceChildren();
    const prompt = String(sample.prompt || "");
    const full = String(sample.text || "");
    if (full.startsWith(prompt) && prompt.length) {
      const promptSpan = document.createElement("span");
      promptSpan.className = "prompt-text";
      promptSpan.textContent = prompt;
      element.append(promptSpan, document.createTextNode(full.slice(prompt.length)));
    } else {
      element.textContent = full;
    }
  }

  function renderSamples() {
    const payload = state.samples;
    const initial = payload && payload.initial && payload.initial.samples;
    const final = payload && payload.final && payload.final.samples;
    const tabs = document.getElementById("sampleTabs");
    const before = document.getElementById("sampleBefore");
    const after = document.getElementById("sampleAfter");
    const status = state.status || {};
    if (!initial || !final || !final.length) {
      if (tabs) { tabs.replaceChildren(); state.tabsKey = ""; }
      if (before) before.textContent = BLANK;
      if (after) after.textContent = "完成第 3 课里 1,400 步训练后，这里会出现同一个开头在训练前后写出的两段话。";
      setText("afterLoss", "—"); setText("afterPpl", "—");
      setText("afterMeta", "step 1,400 · 等待训练");
      return;
    }

    state.promptIdx = Math.max(0, Math.min(final.length - 1, state.promptIdx));
    const key = final.map((s) => s.prompt).join("|");
    if (tabs && state.tabsKey !== key) {
      tabs.replaceChildren();
      final.forEach((sample, index) => {
        const tab = document.createElement("button");
        tab.type = "button"; tab.className = "sample-tab"; tab.dataset.index = String(index);
        tab.setAttribute("role", "tab"); tab.textContent = shortPrompt(sample.prompt);
        tabs.append(tab);
      });
      state.tabsKey = key;
    }
    if (tabs) {
      [...tabs.children].forEach((tab, index) => {
        const active = index === state.promptIdx;
        tab.classList.toggle("is-active", active);
        tab.setAttribute("aria-selected", active ? "true" : "false");
      });
    }
    fillSample(before, initial[state.promptIdx]);
    fillSample(after, final[state.promptIdx]);

    const valHistory = Array.isArray(status.val_history) ? status.val_history : [];
    const base = (valHistory[0] && Number(valHistory[0].loss)) || 4.1888;
    const done = typeof status.val_loss === "number";
    if (done) {
      setText("beforeLoss", base.toFixed(3));
      setText("afterLoss", status.val_loss.toFixed(3));
      setText("beforePpl", Math.exp(base).toFixed(1));
      setText("afterPpl", Math.exp(status.val_loss).toFixed(1));
      setText("afterMeta", "step " + Number(status.step || totalOr(status, 1400)).toLocaleString("en-US") + " · val loss " + status.val_loss.toFixed(3));
    }
  }

  function totalOr(status, fallback) { return status.total_steps || fallback; }

  /* ── lesson 05: compute calculator ─────── */
  function updateCalc() {
    const nInput = document.getElementById("calcN");
    const dInput = document.getElementById("calcD");
    const out = document.getElementById("calcOut");
    if (!nInput || !dInput || !out) return;
    const n = Number(nInput.value);
    const d = Number(dInput.value);
    if (!Number.isFinite(n) || !Number.isFinite(d) || n <= 0 || d <= 0) {
      out.textContent = "请输入正数";
      return;
    }
    const zettaFlops = 6 * n * d;
    const formatted = zettaFlops >= 100
      ? zettaFlops.toLocaleString("en-US", { maximumFractionDigits: 0 })
      : zettaFlops.toLocaleString("en-US", { maximumFractionDigits: 2 });
    out.textContent = formatted + " ZFLOPs";
  }

  init();
})();