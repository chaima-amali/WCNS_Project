/* ==========================================================================
   AMC Signal Lab — Client Controller & High-DPI RF Canvas Renderers
   ========================================================================== */

(() => {
  const state = {
    info: null,
    payload: null,
    displayMode: "compare", // "compare" | "single"
    activeModelId: null,
    hoverSampleIdx: null,
    simTimer: null,
  };

  const els = {
    pills: document.getElementById("loaded-models-pills"),
    testCount: document.getElementById("test-split-count"),
    themeToggle: document.getElementById("theme-toggle"),
    sunIcon: document.getElementById("theme-icon-sun"),
    moonIcon: document.getElementById("theme-icon-moon"),

    tabs: Array.from(document.querySelectorAll('[role="tab"]')),
    panels: Array.from(document.querySelectorAll('[role="tabpanel"]')),

    testMod: document.getElementById("test-mod-select"),
    testSnrSlider: document.getElementById("test-snr-slider"),
    testSnrVal: document.getElementById("test-snr-value"),
    sampleTargetedBtn: document.getElementById("sample-targeted-btn"),
    sampleRandomBtn: document.getElementById("sample-random-btn"),
    spotlightList: document.getElementById("spotlight-buttons"),

    simMod: document.getElementById("sim-mod-select"),
    simSnrSlider: document.getElementById("sim-snr-slider"),
    simSnrVal: document.getElementById("sim-snr-value"),
    simPhaseSlider: document.getElementById("sim-phase-slider"),
    simPhaseVal: document.getElementById("sim-phase-value"),
    simCfoSlider: document.getElementById("sim-cfo-slider"),
    simCfoVal: document.getElementById("sim-cfo-value"),
    simGenBtn: document.getElementById("sim-generate-btn"),

    uploadTrueMod: document.getElementById("upload-true-mod"),
    uploadFile: document.getElementById("upload-file-input"),
    uploadJson: document.getElementById("upload-json-text"),
    uploadBtn: document.getElementById("upload-classify-btn"),
    uploadErr: document.getElementById("upload-error"),

    metaSource: document.getElementById("meta-source"),
    metaId: document.getElementById("meta-id"),
    metaTrue: document.getElementById("meta-true"),
    metaSnr: document.getElementById("meta-snr"),
    metaCv: document.getElementById("meta-cv"),
    metaPapr: document.getElementById("meta-papr"),

    hoverReadout: document.getElementById("hover-readout"),
    toggleEnvelope: document.getElementById("toggle-envelope"),
    canvasTime: document.getElementById("canvas-time"),
    canvasConst: document.getElementById("canvas-constellation"),
    canvasFft: document.getElementById("canvas-fft"),

    modeCompareBtn: document.getElementById("mode-compare-btn"),
    modeSingleBtn: document.getElementById("mode-single-btn"),
    singlePicker: document.getElementById("single-model-picker"),
    activeModelSelect: document.getElementById("active-model-select"),
    predictionsList: document.getElementById("predictions-container"),
    liveStatus: document.getElementById("live-status"),

    openBatchBtn: document.getElementById("open-batch-btn"),
    closeBatchBtn: document.getElementById("close-batch-btn"),
    batchDialog: document.getElementById("batch-dialog"),
    batchSnrSelect: document.getElementById("batch-snr-select"),
    batchSizeSelect: document.getElementById("batch-size-select"),
    runBatchBtn: document.getElementById("run-batch-btn"),
    batchResults: document.getElementById("batch-results"),
    benchmarkTbody: document.getElementById("benchmark-tbody"),
  };

  // ---------- Helpers ----------
  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function syncRangeSlider(slider) {
    slider.style.setProperty("--attr-min", slider.min || 0);
    slider.style.setProperty("--attr-max", slider.max || 100);
    slider.style.setProperty("--control-value", slider.value);
    const min = parseFloat(slider.min || "0");
    const max = parseFloat(slider.max || "100");
    const val = parseFloat(slider.value || "0");
    const pct = ((val - min) / Math.max(max - min, 1e-9)) * 100;
    slider.style.setProperty("--slider-progress", `${pct.toFixed(2)}%`);
  }

  function formatSignedDb(val) {
    const num = Number(val);
    return `${num >= 0 ? "+" : "−"}${Math.abs(num)} dB`;
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Request failed");
    }
    return res.json();
  }

  // ---------- Theme Toggle ----------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const isLight = theme === "light";
    els.themeToggle.setAttribute("aria-pressed", String(isLight));
    els.themeToggle.setAttribute("aria-label", isLight ? "Switch to dark mode" : "Switch to light mode");
    els.sunIcon.hidden = isLight;
    els.moonIcon.hidden = !isLight;
    renderCharts();
  }

  els.themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // ---------- Accessible Tablist ----------
  function activateTab(tab) {
    els.tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
    });
    els.panels.forEach((p) => {
      p.hidden = p.id !== tab.getAttribute("aria-controls");
    });
  }

  els.tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => {
      activateTab(tab);
      if (tab.id === "tab-sim") runSimulator();
    });
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = els.tabs[(idx + 1) % els.tabs.length];
        activateTab(next);
        next.focus();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = els.tabs[(idx - 1 + els.tabs.length) % els.tabs.length];
        activateTab(prev);
        prev.focus();
      }
    });
  });

  // ---------- Canvas Setup & Drawing ----------
  function setupCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawTimeDomain() {
    if (!state.payload) return;
    const { ctx, w, h } = setupCanvas(els.canvasTime);
    const { i, q, amp } = state.payload.signal;
    const pad = { left: 42, right: 14, top: 12, bottom: 24 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const maxAbs = Math.max(0.18, ...i.map(Math.abs), ...q.map(Math.abs), ...amp) * 1.1;
    const xMap = (idx) => pad.left + (idx / (i.length - 1)) * pw;
    const yMap = (val) => pad.top + ((maxAbs - val) / (2 * maxAbs)) * ph;

    // Grid
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const y = pad.top + (k / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();
    }
    for (let n = 0; n <= 128; n += 16) {
      const x = pad.left + (Math.min(n, 127) / 127) * pw;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, h - pad.bottom);
      ctx.stroke();
    }

    // Zero line
    ctx.strokeStyle = cssVar("--grid-axis");
    ctx.beginPath();
    ctx.moveTo(pad.left, yMap(0));
    ctx.lineTo(w - pad.right, yMap(0));
    ctx.stroke();

    // Axis ticks
    ctx.fillStyle = cssVar("--text-muted");
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`+${maxAbs.toFixed(2)}`, pad.left - 6, pad.top + 4);
    ctx.fillText("0.00", pad.left - 6, yMap(0));
    ctx.fillText(`-${maxAbs.toFixed(2)}`, pad.left - 6, h - pad.bottom - 2);

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [0, 32, 64, 96, 127].forEach((n) => {
      ctx.fillText(String(n), xMap(n), h - pad.bottom + 6);
    });

    const strokeSeries = (arr, color, width, dash = []) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      arr.forEach((v, idx) => {
        const x = xMap(idx);
        const y = yMap(v);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    if (els.toggleEnvelope.checked) {
      strokeSeries(amp, cssVar("--text-muted"), 1.2, [4, 4]);
    }
    strokeSeries(q, cssVar("--amber"), 1.65);
    strokeSeries(i, cssVar("--accent"), 1.85);

    // Interactive hover marker
    if (state.hoverSampleIdx !== null) {
      const idx = state.hoverSampleIdx;
      const hx = xMap(idx);
      ctx.strokeStyle = cssVar("--border-strong");
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, h - pad.bottom);
      ctx.stroke();

      [
        [i[idx], cssVar("--accent")],
        [q[idx], cssVar("--amber")],
      ].forEach(([val, col]) => {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(hx, yMap(val), 3.6, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  function drawConstellation() {
    if (!state.payload) return;
    const { ctx, w, h } = setupCanvas(els.canvasConst);
    const { i, q } = state.payload.signal;
    const pad = 26;
    const side = Math.min(w, h) - pad * 2;
    const cx = w / 2;
    const cy = h / 2;
    const maxR = Math.max(0.18, ...i.map(Math.abs), ...q.map(Math.abs)) * 1.12;
    const scale = (side / 2) / maxR;

    // Crosshairs & reference RMS circle
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.lineWidth = 1;
    const rms = Math.sqrt(i.reduce((acc, v, k) => acc + v * v + q[k] * q[k], 0) / i.length);
    ctx.beginPath();
    ctx.arc(cx, cy, rms * scale, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = cssVar("--grid-axis");
    ctx.beginPath();
    ctx.moveTo(cx - side / 2, cy);
    ctx.lineTo(cx + side / 2, cy);
    ctx.moveTo(cx, cy - side / 2);
    ctx.lineTo(cx, cy + side / 2);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = cssVar("--text-muted");
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText("I", cx + side / 2 - 2, cy - 4);
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("Q", cx + 6, cy - side / 2 + 2);

    // Points
    const ptColor = cssVar("--accent");
    i.forEach((iv, idx) => {
      const px = cx + iv * scale;
      const py = cy - q[idx] * scale;
      ctx.fillStyle = idx === state.hoverSampleIdx ? cssVar("--amber") : ptColor;
      ctx.globalAlpha = idx === state.hoverSampleIdx ? 1.0 : 0.72;
      ctx.beginPath();
      ctx.arc(px, py, idx === state.hoverSampleIdx ? 4.4 : 2.6, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1.0;
  }

  function drawFft() {
    if (!state.payload) return;
    const { ctx, w, h } = setupCanvas(els.canvasFft);
    const { freqs, fft_db } = state.payload.signal;
    const pad = { left: 42, right: 14, top: 14, bottom: 24 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const minDb = Math.max(-75, Math.floor(Math.min(...fft_db) / 10) * 10);
    const maxDb = Math.ceil(Math.max(-5, ...fft_db) / 5) * 5;
    const xMap = (f) => pad.left + ((f + 0.5) / 1.0) * pw;
    const yMap = (db) => pad.top + ((maxDb - db) / Math.max(maxDb - minDb, 10)) * ph;

    // Grid
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const y = pad.top + (k / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();
    }
    [-0.5, -0.25, 0, 0.25, 0.5].forEach((f) => {
      const x = xMap(f);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, h - pad.bottom);
      ctx.stroke();
    });

    // Ticks
    ctx.fillStyle = cssVar("--text-muted");
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`${maxDb}dB`, pad.left - 5, pad.top + 4);
    ctx.fillText(`${Math.round((maxDb + minDb) / 2)}`, pad.left - 5, pad.top + ph / 2);
    ctx.fillText(`${minDb}`, pad.left - 5, h - pad.bottom - 2);

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [-0.5, -0.25, 0, 0.25, 0.5].forEach((f) => {
      ctx.fillText(f.toFixed(2), xMap(f), h - pad.bottom + 5);
    });

    // Area fill
    ctx.beginPath();
    freqs.forEach((f, idx) => {
      const x = xMap(f);
      const y = yMap(fft_db[idx]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(xMap(freqs[freqs.length - 1]), h - pad.bottom);
    ctx.lineTo(xMap(freqs[0]), h - pad.bottom);
    ctx.closePath();
    ctx.fillStyle = cssVar("--accent-soft");
    ctx.fill();

    // Curve
    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    freqs.forEach((f, idx) => {
      const x = xMap(f);
      const y = yMap(fft_db[idx]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Peak marker
    let peakIdx = 0;
    for (let k = 1; k < fft_db.length; k++) {
      if (fft_db[k] > fft_db[peakIdx]) peakIdx = k;
    }
    ctx.fillStyle = cssVar("--amber");
    ctx.beginPath();
    ctx.arc(xMap(freqs[peakIdx]), yMap(fft_db[peakIdx]), 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  function renderCharts() {
    drawTimeDomain();
    drawConstellation();
    drawFft();
  }

  // Hover interaction on time canvas
  els.canvasTime.addEventListener("mousemove", (e) => {
    if (!state.payload) return;
    const rect = els.canvasTime.getBoundingClientRect();
    const padLeft = 42;
    const padRight = 14;
    const relX = e.clientX - rect.left - padLeft;
    const pw = rect.width - padLeft - padRight;
    const frac = Math.min(1, Math.max(0, relX / Math.max(pw, 1)));
    const idx = Math.round(frac * 127);
    state.hoverSampleIdx = idx;
    const { i, q, amp } = state.payload.signal;
    els.hoverReadout.textContent = `n=${String(idx).padStart(3, "0")} | I=${i[idx].toFixed(3)} | Q=${q[idx].toFixed(3)} | |z|=${amp[idx].toFixed(3)}`;
    drawTimeDomain();
    drawConstellation();
  });

  els.canvasTime.addEventListener("mouseleave", () => {
    state.hoverSampleIdx = null;
    els.hoverReadout.textContent = "Hover waveform for sample values";
    drawTimeDomain();
    drawConstellation();
  });

  els.toggleEnvelope.addEventListener("change", drawTimeDomain);
  window.addEventListener("resize", renderCharts);

  // ---------- Render Telemetry & Predictions ----------
  function renderPayload(data) {
    state.payload = data;
    els.metaSource.textContent = data.source || "—";
    els.metaId.textContent = data.frame_id !== null && data.frame_id !== undefined ? `#${data.frame_id}` : "Custom/Sim";
    els.metaTrue.textContent = data.true_modulation || "Unknown";
    els.metaSnr.textContent = data.snr_db !== null && data.snr_db !== undefined ? formatSignedDb(data.snr_db) : "—";
    els.metaCv.textContent = data.signal.envelope_cv.toFixed(4);
    els.metaPapr.textContent = `${data.signal.papr_db.toFixed(2)} dB`;

    renderCharts();
    renderPredictions();
  }

  function renderPredictions() {
    if (!state.payload) return;
    let preds = state.payload.predictions || [];
    if (state.displayMode === "single" && state.activeModelId) {
      preds = preds.filter((p) => p.id === state.activeModelId);
    }

    els.predictionsList.innerHTML = "";
    const statusParts = [];

    preds.forEach((p) => {
      const card = document.createElement("article");
      card.className = `model-card ${p.id === "conv_transformer" ? "best-model" : ""}`;

      let badgeHtml = `<span class="badge badge-neutral">Blind Inference</span>`;
      if (p.is_correct === true) {
        badgeHtml = `<span class="badge badge-ok"><span aria-hidden="true">✓</span> Match</span>`;
      } else if (p.is_correct === false) {
        badgeHtml = `<span class="badge badge-err"><span aria-hidden="true">✕</span> Miss (${p.true_prob ?? 0}% true)</span>`;
      }

      const barsHtml = p.top5
        .map((row) => {
          const isMissTrue = row.is_true && row.modulation !== p.predicted;
          return `
            <div class="prob-row">
              <span class="prob-label ${row.is_true ? "is-true" : ""}" title="${row.modulation}">${row.modulation}</span>
              <div class="prob-track" aria-hidden="true">
                <div class="prob-fill ${isMissTrue ? "is-true-miss" : ""}" style="width: ${Math.max(1.5, row.prob)}%"></div>
              </div>
              <span class="prob-num">${row.prob.toFixed(1)}%</span>
            </div>
          `;
        })
        .join("");

      card.innerHTML = `
        <div class="model-card-head">
          <div>
            <h3 class="model-name">${p.name}</h3>
            <div class="model-sub">${p.family} · ${(p.params / 1e3).toFixed(0)}K params · ${p.benchmark_acc}% test acc</div>
          </div>
          <span class="latency-chip">${p.latency_ms.toFixed(2)} ms</span>
        </div>
        <div class="verdict-row">
          <div class="pred-main">
            <span class="pred-class">${p.predicted}</span>
            <span class="pred-conf">${p.confidence.toFixed(1)}%</span>
          </div>
          ${badgeHtml}
        </div>
        <div class="prob-bars">${barsHtml}</div>
      `;
      els.predictionsList.appendChild(card);
      statusParts.push(`${p.short} predicted ${p.predicted} at ${p.confidence.toFixed(1)} percent`);
    });

    els.liveStatus.textContent = statusParts.join(". ");
  }

  // ---------- Mode Switch (Compare vs Single) ----------
  function setDisplayMode(mode) {
    state.displayMode = mode;
    const isCompare = mode === "compare";
    els.modeCompareBtn.classList.toggle("active", isCompare);
    els.modeSingleBtn.classList.toggle("active", !isCompare);
    els.modeCompareBtn.setAttribute("aria-pressed", String(isCompare));
    els.modeSingleBtn.setAttribute("aria-pressed", String(!isCompare));
    els.singlePicker.hidden = isCompare;
    renderPredictions();
  }

  els.modeCompareBtn.addEventListener("click", () => setDisplayMode("compare"));
  els.modeSingleBtn.addEventListener("click", () => setDisplayMode("single"));
  els.activeModelSelect.addEventListener("change", (e) => {
    state.activeModelId = e.target.value;
    renderPredictions();
  });

  // ---------- API Actions ----------
  async function loadSample(opts) {
    try {
      const data = await postJson("/api/sample", opts);
      renderPayload(data);
    } catch (err) {
      console.error(err);
    }
  }

  async function runSimulator() {
    try {
      const data = await postJson("/api/synthetic", {
        modulation: els.simMod.value,
        snr_db: Number(els.simSnrSlider.value),
        phase_deg: Number(els.simPhaseSlider.value),
        cfo_norm: Number(els.simCfoSlider.value),
      });
      renderPayload(data);
    } catch (err) {
      console.error(err);
    }
  }

  function scheduleSimUpdate() {
    clearTimeout(state.simTimer);
    state.simTimer = setTimeout(runSimulator, 110);
  }

  // Bind controls
  els.testSnrSlider.addEventListener("input", () => {
    syncRangeSlider(els.testSnrSlider);
    els.testSnrVal.textContent = formatSignedDb(els.testSnrSlider.value);
  });
  els.testSnrSlider.addEventListener("change", () => {
    loadSample({ mode: "targeted", modulation: els.testMod.value, snr: Number(els.testSnrSlider.value) });
  });
  els.testMod.addEventListener("change", () => {
    loadSample({ mode: "targeted", modulation: els.testMod.value, snr: Number(els.testSnrSlider.value) });
  });
  els.sampleTargetedBtn.addEventListener("click", () => {
    loadSample({ mode: "targeted", modulation: els.testMod.value, snr: Number(els.testSnrSlider.value) });
  });
  els.sampleRandomBtn.addEventListener("click", () => {
    loadSample({ mode: "random" });
  });

  [
    [els.simSnrSlider, els.simSnrVal, (v) => formatSignedDb(v)],
    [els.simPhaseSlider, els.simPhaseVal, (v) => `${v}°`],
    [els.simCfoSlider, els.simCfoVal, (v) => Number(v).toFixed(3)],
  ].forEach(([slider, out, fmt]) => {
    slider.addEventListener("input", () => {
      syncRangeSlider(slider);
      out.textContent = fmt(slider.value);
      scheduleSimUpdate();
    });
  });
  els.simMod.addEventListener("change", runSimulator);
  els.simGenBtn.addEventListener("click", runSimulator);

  // Upload / Custom JSON
  els.uploadBtn.addEventListener("click", async () => {
    els.uploadErr.hidden = true;
    const trueMod = els.uploadTrueMod.value || null;
    try {
      if (els.uploadFile.files && els.uploadFile.files.length > 0) {
        const fd = new FormData();
        fd.append("file", els.uploadFile.files[0]);
        const url = trueMod ? `/api/classify-upload?true_label=${encodeURIComponent(trueMod)}` : "/api/classify-upload";
        const res = await fetch(url, { method: "POST", body: fd });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || "Upload failed");
        }
        renderPayload(await res.json());
        return;
      }

      const rawTxt = els.uploadJson.value.trim();
      if (!rawTxt) {
        throw new Error("Select a .npy/.json/.csv file or paste a 2x128 JSON payload.");
      }
      const parsed = JSON.parse(rawTxt);
      const iq = Array.isArray(parsed) ? parsed : parsed.iq;
      const data = await postJson("/api/classify-json", { iq, true_label: trueMod });
      renderPayload(data);
    } catch (err) {
      els.uploadErr.textContent = err.message;
      els.uploadErr.hidden = false;
    }
  });

  // ---------- Batch Audit Native <dialog> ----------
  els.openBatchBtn.addEventListener("click", () => {
    els.batchDialog.showModal();
  });
  els.closeBatchBtn.addEventListener("click", () => {
    els.batchDialog.close();
  });
  els.batchDialog.addEventListener("click", (e) => {
    if (e.target === els.batchDialog) els.batchDialog.close();
  });

  els.runBatchBtn.addEventListener("click", async () => {
    els.runBatchBtn.disabled = true;
    els.runBatchBtn.textContent = "Running...";
    try {
      const data = await postJson("/api/batch-eval", {
        snr: els.batchSnrSelect.value,
        n_frames: Number(els.batchSizeSelect.value),
      });
      renderBatchResults(data);
    } catch (err) {
      els.batchResults.innerHTML = `<p class="error-inline">${err.message}</p>`;
    } finally {
      els.runBatchBtn.disabled = false;
      els.runBatchBtn.textContent = "Run Live Batch";
    }
  });

  function renderBatchResults(data) {
    els.batchResults.innerHTML = "";
    const mods = data.modulations;
    data.models.forEach((m) => {
      const card = document.createElement("div");
      card.className = "batch-card";
      const headerCells = mods.map((lbl) => `<th scope="col">${lbl.slice(0, 4)}</th>`).join("");
      const bodyRows = m.confusion_pct
        .map((row, rIdx) => {
          const cells = row
            .map((val, cIdx) => {
              const alpha = Math.min(0.85, val / 100);
              const bg = rIdx === cIdx ? `rgba(18, 181, 199, ${alpha.toFixed(2)})` : `rgba(242, 140, 40, ${(alpha * 0.7).toFixed(2)})`;
              return `<td style="background:${bg}">${Math.round(val)}</td>`;
            })
            .join("");
          return `<tr><th scope="row">${mods[rIdx].slice(0, 4)}</th>${cells}</tr>`;
        })
        .join("");

      card.innerHTML = `
        <h4 class="model-name">${m.name}</h4>
        <div class="batch-card-stats">
          <span>Acc: <strong>${m.accuracy.toFixed(2)}%</strong></span>
          <span>Macro F1: <strong>${m.macro_f1.toFixed(2)}%</strong></span>
          <span>${m.ms_per_frame.toFixed(3)} ms/frame</span>
        </div>
        <div class="cm-mini-wrap">
          <table class="cm-mini">
            <thead><tr><th></th>${headerCells}</tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
      `;
      els.batchResults.appendChild(card);
    });
  }

  // ---------- Bootstrap ----------
  async function init() {
    const res = await fetch("/api/info");
    const info = await res.json();
    state.info = info;

    els.testCount.textContent = `${info.test_total.toLocaleString()} test frames`;

    // Model pills & single selector
    info.models.forEach((m, idx) => {
      const pill = document.createElement("span");
      pill.className = "status-pill";
      pill.innerHTML = `<i class="status-dot" aria-hidden="true"></i><span>${m.short}</span><span class="mono">${m.test_acc}%</span>`;
      els.pills.appendChild(pill);

      const opt = new Option(`${m.name} (${m.test_acc}%)`, m.id);
      els.activeModelSelect.add(opt);
      if (idx === 0) state.activeModelId = m.id;
    });

    // Modulation selects
    info.modulations.forEach((m) => {
      els.testMod.add(new Option(m, m));
      els.simMod.add(new Option(m, m));
      els.uploadTrueMod.add(new Option(m, m));
    });
    if (info.modulations.includes("QAM64")) els.testMod.value = "QAM64";
    if (info.modulations.includes("QPSK")) els.simMod.value = "QPSK";

    // Batch SNR options
    [...info.snrs].reverse().forEach((s) => {
      els.batchSnrSelect.add(new Option(formatSignedDb(s), String(s)));
    });
    els.batchSnrSelect.value = "18";

    // Spotlights
    info.spotlights.forEach((sp) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "spotlight-btn";
      btn.innerHTML = `<span>${sp.label}</span><span aria-hidden="true">→</span>`;
      btn.addEventListener("click", () => loadSample({ mode: "spotlight", spotlight_type: sp.id }));
      els.spotlightList.appendChild(btn);
    });

    // Unified Benchmark Table inside modal
    els.benchmarkTbody.innerHTML = info.benchmarks
      .map((r) => {
        const lat = r["Latency (ms/frame)"] !== "" ? `${Number(r["Latency (ms/frame)"]).toFixed(4)} ms` : "—";
        return `
          <tr>
            <td><strong>${r["Model"]}</strong></td>
            <td class="mono">${Number(r["Params"]).toLocaleString()}</td>
            <td class="mono">${Number(r["Accuracy (%)"]).toFixed(2)}%</td>
            <td class="mono">${Number(r["Macro F1 (%)"]).toFixed(2)}%</td>
            <td class="mono">${lat}</td>
            <td>${r["Evaluation"]}</td>
          </tr>
        `;
      })
      .join("");

    // Sync initial sliders
    [els.testSnrSlider, els.simSnrSlider, els.simPhaseSlider, els.simCfoSlider].forEach(syncRangeSlider);

    // Load initial spotlight showcasing Conv-Transformer vs VT-CNN2 on QAM64 @ +18 dB
    await loadSample({ mode: "spotlight", spotlight_type: "qam_disagreement" });
  }

  init();
})();
