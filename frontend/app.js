/* SmartAgri AI — Interactive Frontend Controller */

(() => {
  "use strict";

  // ==================== STATE ====================
  const state = {
    view: "diagnose",
    selectedFile: null,
    selectedPreviewUrl: null,
    currentResult: null,
    weather: null, // live Open-Meteo response
    irrigation: "Medium",
    allDiseases: [],
    libType: "all",
    webcamStream: null,
    health: null,
  };

  // ==================== DOM SHORTCUTS ====================
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const VIEW_META = {
    diagnose: [
      "Diagnose Studio",
      "Upload a leaf photo for real-time bacterial, fungal & viral disease detection with visual explainability.",
    ],
    advisor: [
      "Crop & Seed Advisor",
      "Live weather integration & climate-soil modeling to rank optimal crops, seed varieties, and disease risks.",
    ],
    library: [
      "Disease Encyclopedia",
      "Reference pathology library covering all 38 bacterial, fungal, oomycete, viral, pest, and healthy classes.",
    ],
    history: [
      "Scan History",
      "Persistent diagnostic log with pathogen analytics, confidence tracking, and printable field reports.",
    ],
  };

  // ==================== HELPERS ====================
  function escapeHtml(str) {
    if (str == null) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pathogenClass(type) {
    const t = String(type || "").toLowerCase();
    if (t.includes("bac")) return "bacterial";
    if (t.includes("fung")) return "fungal";
    if (t.includes("oomy")) return "oomycete";
    if (t.includes("vir")) return "viral";
    if (t.includes("pest") || t.includes("mite")) return "pest";
    return "healthy";
  }

  function pathogenColor(type) {
    const map = {
      bacterial: "#b9382c",
      fungal: "#a35a08",
      oomycete: "#0c6b66",
      viral: "#4338ca",
      pest: "#862e9c",
      healthy: "#157347",
    };
    return map[pathogenClass(type)] || "#0f3d2e";
  }

  function severityClass(sev) {
    const s = String(sev || "none").toLowerCase();
    if (s === "critical") return "critical";
    if (s === "high") return "high";
    if (s === "moderate") return "moderate";
    if (s === "low") return "low";
    return "none";
  }

  function toast(msg, isError = false) {
    const el = document.createElement("div");
    el.className = "toast" + (isError ? " error" : "");
    el.textContent = msg;
    $("#toasts").appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  function fmtDate(iso) {
    if (!iso) return "—";
    try {
      const d = new Date(iso);
      return d.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  }

  function dayLabel(dateStr) {
    try {
      const d = new Date(dateStr + "T12:00:00");
      return d.toLocaleDateString(undefined, { weekday: "short" });
    } catch {
      return dateStr.slice(5);
    }
  }

  function weatherEmoji(icon) {
    const m = { sun: "☀️", "cloud-sun": "⛅", cloud: "☁️", rain: "🌧️", storm: "⛈️", snow: "❄️" };
    return m[icon] || "🌤️";
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let msg = `Request failed (${resp.status})`;
      try {
        const err = await resp.json();
        if (err.detail) msg = err.detail;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return resp.json();
  }

  // ==================== NAVIGATION ====================
  function switchView(view) {
    if (!VIEW_META[view]) return;
    state.view = view;
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
    $("#pageTitle").textContent = VIEW_META[view][0];
    $("#pageSubtitle").textContent = VIEW_META[view][1];
    $("#sidebar").classList.remove("open");

    if (view === "library" && state.allDiseases.length === 0) loadLibrary();
    if (view === "history") loadHistory();
    if (view === "advisor") runCropAdvisor();
  }

  function bindNav() {
    $$(".nav-btn").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.view))
    );
    $("#mobileMenuBtn").addEventListener("click", () =>
      $("#sidebar").classList.toggle("open")
    );
    $("#topWeatherChip").addEventListener("click", () => {
      switchView("advisor");
      setTimeout(() => $("#cityInput").focus(), 120);
    });
  }

  // ==================== HEALTH & SAMPLES ====================
  async function loadHealth() {
    try {
      const data = await apiJson("/api/health");
      state.health = data;
      const dot = $("#modelDot");
      if (data.model && data.model.loaded) {
        dot.className = "dot online";
        $("#modelStatusLabel").textContent = "AI Engine Ready";
        $("#modelStatusMeta").textContent =
          `MobileNetV2 · ${data.model.num_classes} classes · ${data.model.model_size_mb} MB`;
      } else {
        dot.className = "dot offline";
        $("#modelStatusLabel").textContent = "Model Not Loaded";
        $("#modelStatusMeta").textContent =
          (data.model && data.model.error) || "Run scripts/setup_model.py";
      }
    } catch {
      $("#modelDot").className = "dot offline";
      $("#modelStatusLabel").textContent = "Backend Offline";
      $("#modelStatusMeta").textContent = "Check server status";
    }
  }

  async function loadSamples() {
    try {
      const data = await apiJson("/api/samples");
      const grid = $("#sampleGrid");
      if (!data.samples || data.samples.length === 0) {
        $("#samplesCard").classList.add("hidden");
        return;
      }
      grid.innerHTML = data.samples
        .map(
          (s) => `
          <button type="button" class="sample-tile" data-file="${escapeHtml(s.file)}" title="Run real AI detection on ${escapeHtml(s.title)}">
            <img src="/samples/${encodeURIComponent(s.file)}" alt="${escapeHtml(s.title)}" loading="lazy" />
            <span>${escapeHtml(s.title)}</span>
          </button>`
        )
        .join("");

      $$(".sample-tile").forEach((tile) =>
        tile.addEventListener("click", () => runSamplePrediction(tile.dataset.file))
      );
    } catch {
      $("#samplesCard").classList.add("hidden");
    }
  }

  // ==================== DIAGNOSE STUDIO ====================
  function setSelectedFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      toast("Please choose an image file (JPG, PNG, WebP).", true);
      return;
    }
    state.selectedFile = file;
    if (state.selectedPreviewUrl) URL.revokeObjectURL(state.selectedPreviewUrl);
    state.selectedPreviewUrl = URL.createObjectURL(file);
    $("#previewImg").src = state.selectedPreviewUrl;
    $("#dropzone").classList.add("hidden");
    $("#previewBox").classList.remove("hidden");
    $("#analyzeBtn").disabled = false;
  }

  function clearSelectedFile() {
    state.selectedFile = null;
    if (state.selectedPreviewUrl) {
      URL.revokeObjectURL(state.selectedPreviewUrl);
      state.selectedPreviewUrl = null;
    }
    $("#fileInput").value = "";
    $("#previewBox").classList.add("hidden");
    $("#dropzone").classList.remove("hidden");
    $("#analyzeBtn").disabled = true;
  }

  async function runPrediction() {
    if (!state.selectedFile) return;
    showDiagnoseLoading();

    const fd = new FormData();
    fd.append("file", state.selectedFile);
    fd.append("include_heatmap", $("#heatmapToggle").checked ? "true" : "false");
    fd.append("save_to_history", "true");
    if (state.weather) {
      fd.append("location_name", state.weather.location_name);
      fd.append("temperature_c", String(state.weather.current.temperature_c ?? ""));
      fd.append("humidity_pct", String(state.weather.current.humidity_pct ?? ""));
    }

    try {
      const result = await apiJson("/api/predict", { method: "POST", body: fd });
      state.currentResult = result;
      renderDiagnosisResult(result);
      toast(`Detected: ${result.disease.disease_name} (${result.confidence_pct.toFixed(1)}%)`);
    } catch (err) {
      $("#loadingResult").classList.add("hidden");
      $("#emptyResult").classList.remove("hidden");
      toast(err.message || "Prediction failed", true);
    }
  }

  async function runSamplePrediction(filename) {
    showDiagnoseLoading();
    $("#previewImg").src = `/samples/${encodeURIComponent(filename)}`;
    $("#dropzone").classList.add("hidden");
    $("#previewBox").classList.remove("hidden");

    const params = new URLSearchParams();
    if (state.weather) {
      params.set("location_name", state.weather.location_name);
      if (state.weather.current.temperature_c != null)
        params.set("temperature_c", String(state.weather.current.temperature_c));
      if (state.weather.current.humidity_pct != null)
        params.set("humidity_pct", String(state.weather.current.humidity_pct));
    }
    const qs = params.toString() ? `?${params.toString()}` : "";

    try {
      const result = await apiJson(
        `/api/predict/sample/${encodeURIComponent(filename)}${qs}`,
        { method: "POST" }
      );
      state.currentResult = result;
      renderDiagnosisResult(result);
      toast(`Sample analyzed: ${result.disease.disease_name}`);
    } catch (err) {
      $("#loadingResult").classList.add("hidden");
      $("#emptyResult").classList.remove("hidden");
      toast(err.message || "Sample analysis failed", true);
    }
  }

  function showDiagnoseLoading() {
    $("#emptyResult").classList.add("hidden");
    $("#activeResult").classList.add("hidden");
    $("#loadingResult").classList.remove("hidden");
  }

  function renderDiagnosisResult(res) {
    const d = res.disease;
    const pCls = pathogenClass(d.pathogen_type);
    const pColor = pathogenColor(d.pathogen_type);
    const sCls = severityClass(d.severity);
    const pct = Math.max(0, Math.min(100, res.confidence_pct));
    const r = 44;
    const circ = 2 * Math.PI * r;
    const dashOffset = circ * (1 - pct / 100);

    const warningsHtml = (res.quality?.warnings || []).length
      ? `<div class="callout callout-warn">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4M12 17h.01"/></svg>
          <div><strong>Image Quality Advisory:</strong> ${res.quality.warnings.map(escapeHtml).join(" · ")}</div>
        </div>`
      : "";

    const lowConfHtml =
      res.confidence_band === "Low"
        ? `<div class="callout callout-danger">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/></svg>
            <div><strong>Low Confidence Prediction (${pct.toFixed(1)}%):</strong> The model sees ambiguity among multiple classes (entropy ${res.entropy_uncertainty}). Upload a closer, sharper single-leaf photo or compare the top-5 differential diagnoses below.</div>
          </div>`
        : "";

    const wxHtml =
      res.weather_risk_context && res.weather_risk_context.active_risk
        ? `<div class="callout callout-danger">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0Z"/></svg>
            <div><strong>Live Weather Outbreak Alert:</strong> Your current conditions (${res.weather_risk_context.temperature_c}°C, ${res.weather_risk_context.humidity_pct}% RH) fall directly inside the favorable window (${escapeHtml(res.weather_risk_context.temp_window)}) for <em>${escapeHtml(d.disease_name)}</em>. ${escapeHtml(res.weather_risk_context.note)}</div>
          </div>`
        : res.weather_risk_context
          ? `<div class="callout callout-info">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>
              <div><strong>Weather Context:</strong> Current conditions (${res.weather_risk_context.temperature_c}°C, ${res.weather_risk_context.humidity_pct}% RH) are outside the peak outbreak window (${escapeHtml(res.weather_risk_context.temp_window)}), though monitoring remains wise.</div>
            </div>`
          : "";

    const hm = res.heatmap;
    const xaiBlock = hm
      ? `<div class="card card-pad">
          <div class="card-header" style="margin-bottom:10px;">
            <div>
              <h3 class="card-title">Explainable AI Attention Map</h3>
              <p class="card-subtitle">Occlusion sensitivity · highlights regions driving prediction</p>
            </div>
            <div class="seg-group" id="xaiModeGroup">
              <button type="button" class="seg-btn active" data-mode="overlay">Overlay</button>
              <button type="button" class="seg-btn" data-mode="original">Original</button>
              <button type="button" class="seg-btn" data-mode="heat">Heatmap</button>
            </div>
          </div>
          <div class="xai-stage">
            <img id="xaiBaseImg" src="${hm.preview_b64}" alt="Cropped leaf input" />
            <img id="xaiHeatImg" src="${hm.heatmap_b64}" alt="Attention saliency map" style="opacity:0.85;" />
          </div>
          <div class="slider-inline">
            <span>Opacity</span>
            <input type="range" id="xaiOpacity" min="0" max="100" value="85" />
            <span class="mono" id="xaiOpacityVal">85%</span>
          </div>
          <div class="heat-legend">
            <span>Low relevance</span>
            <div class="heat-bar"></div>
            <span>High relevance</span>
          </div>
          <div style="font-size:12px; color:var(--text-muted); margin-top:8px;">
            Peak neural signal localized in the <strong>${escapeHtml(hm.focus_region)}</strong> (occluding it lowers confidence by <strong class="mono">${hm.peak_drop_pct}%</strong>).
          </div>
        </div>`
      : `<div class="card card-pad">
          <h3 class="card-title">Specimen Preview</h3>
          <p class="card-subtitle" style="margin-bottom:10px;">Enable "Compute Explainable AI heatmap" for lesion attribution.</p>
          <img src="${escapeHtml(res.thumbnail_b64 || "")}" alt="Specimen" style="width:100%; border-radius:10px; max-height:280px; object-fit:contain; background:#111;" />
        </div>`;

    const top5Html = (res.top_predictions || [])
      .map((p) => {
        const pc = pathogenColor(p.pathogen_type);
        const cls = pathogenClass(p.pathogen_type);
        return `
          <div class="prob-item" data-label="${escapeHtml(p.label)}" title="Click to inspect full monograph">
            <div class="prob-row">
              <span>${escapeHtml(p.disease_name)} <span class="prob-sub">· ${escapeHtml(p.crop_name)}</span></span>
              <span class="mono" style="color:${pc};">${p.confidence_pct.toFixed(1)}%</span>
            </div>
            <div style="display:flex; align-items:center; gap:8px;">
              <div class="prob-track" style="flex:1;">
                <div class="prob-fill" style="width:${Math.max(2, p.confidence_pct)}%; background:${pc};"></div>
              </div>
              <span class="badge badge-${cls}" style="font-size:10px; padding:1px 7px;">${escapeHtml(p.pathogen_type)}</span>
            </div>
          </div>`;
      })
      .join("");

    const container = $("#activeResult");
    container.innerHTML = `
      <!-- Hero Diagnosis Card -->
      <div class="card card-pad result-hero type-${pCls}">
        <div>
          <div class="result-badges">
            <span class="badge badge-${pCls}">${escapeHtml(d.pathogen_type)}</span>
            <span class="badge badge-neutral">${escapeHtml(d.crop_name)}</span>
            <span class="badge badge-sev-${sCls}">Severity: ${escapeHtml(d.severity)}</span>
          </div>
          <h2 class="result-title">${escapeHtml(d.disease_name)}</h2>
          <div class="result-scientific">Causal agent: ${escapeHtml(d.scientific_name)}</div>
          <p class="result-summary">${escapeHtml(d.summary)}</p>
          <div class="result-meta-strip">
            <span>Confidence band: <strong>${escapeHtml(res.confidence_band)}</strong></span>
            <span>Inference: <strong class="mono">${res.inference_ms} ms</strong></span>
            <span>Quality score: <strong class="mono">${res.quality?.quality_score ?? "—"}/100</strong></span>
            <button type="button" class="btn btn-ghost btn-sm no-print" id="printReportBtn" style="margin-left:auto;">Print Field Report</button>
          </div>
        </div>
        <div class="conf-ring-wrap">
          <div class="conf-ring">
            <svg width="104" height="104" viewBox="0 0 104 104">
              <circle cx="52" cy="52" r="${r}" fill="none" stroke="#e6ece4" stroke-width="9"/>
              <circle cx="52" cy="52" r="${r}" fill="none" stroke="${pColor}" stroke-width="9"
                stroke-linecap="round" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${dashOffset.toFixed(1)}"/>
            </svg>
            <div class="conf-ring-text">
              <span class="conf-ring-pct">${pct.toFixed(1)}%</span>
              <span class="conf-ring-lbl">Match</span>
            </div>
          </div>
          <span style="font-size:11.5px; color:var(--text-subtle);">MobileNetV2 ONNX</span>
        </div>
      </div>

      ${lowConfHtml}
      ${warningsHtml}
      ${wxHtml}

      <!-- XAI + Top-5 -->
      <div class="xai-diff-grid">
        ${xaiBlock}
        <div class="card card-pad">
          <div class="card-header" style="margin-bottom:10px;">
            <div>
              <h3 class="card-title">Top-5 Differential Diagnosis</h3>
              <p class="card-subtitle">Click any candidate to read its pathology monograph</p>
            </div>
          </div>
          <div class="prob-list">${top5Html}</div>
        </div>
      </div>

      <!-- Structured Monograph Tabs -->
      <div class="card">
        <div class="tabs-bar" id="monoTabs">
          <button type="button" class="tab-btn active" data-tab="causes">Causes &amp; Symptoms</button>
          <button type="button" class="tab-btn" data-tab="prevention">Prevention Methods</button>
          <button type="button" class="tab-btn" data-tab="treatment">Treatment Solutions</button>
          <button type="button" class="tab-btn" data-tab="seeds">Resistant Seeds</button>
        </div>

        <div class="tab-panel active" id="tab-causes">
          <div class="two-col-lists">
            <div class="list-box">
              <h4>Causes &amp; Transmission</h4>
              <ul class="clean-list">${d.causes.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>
            </div>
            <div class="list-box">
              <h4>Diagnostic Symptoms</h4>
              <ul class="clean-list">${d.symptoms.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>
            </div>
          </div>
        </div>

        <div class="tab-panel" id="tab-prevention">
          <div class="list-box">
            <h4>Proactive Cultural &amp; Field Prevention</h4>
            <ul class="clean-list">${d.prevention.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>
          </div>
        </div>

        <div class="tab-panel" id="tab-treatment">
          <div class="two-col-lists">
            <div class="list-box organic">
              <h4>Organic &amp; Biological Control</h4>
              <ul class="clean-list">${d.treatments_organic.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>
            </div>
            <div class="list-box chemical">
              <h4>Chemical &amp; Conventional Options</h4>
              <ul class="clean-list">${d.treatments_chemical.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>
            </div>
          </div>
          <div class="callout callout-info" style="margin-top:14px;">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>
            <div style="font-size:12.5px;">Always rotate active ingredient FRAC/IRAC groups to prevent resistance, wear PPE during mixing/spraying, protect pollinators, and honor pre-harvest interval (PHI) labels.</div>
          </div>
        </div>

        <div class="tab-panel" id="tab-seeds">
          <div style="margin-bottom:12px; font-size:13.5px; color:var(--text-muted);">
            Disease-resistant and field-tolerant varieties recommended for <strong>${escapeHtml(d.crop_name)}</strong>:
          </div>
          <div class="variety-chips">
            ${d.resistant_varieties.map((v) => `<span class="variety-chip">${escapeHtml(v)}</span>`).join("")}
          </div>
          <div style="margin-top:16px;">
            <button type="button" class="btn btn-secondary btn-sm no-print" id="jumpAdvisorBtn">Open Climate Crop &amp; Seed Advisor →</button>
          </div>
        </div>
      </div>
    `;

    $("#loadingResult").classList.add("hidden");
    container.classList.remove("hidden");

    // Wire tabs
    $$("#monoTabs .tab-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        $$("#monoTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        $$("#activeResult .tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`#tab-${btn.dataset.tab}`).classList.add("active");
      })
    );

    // Wire XAI controls
    if (hm) {
      const heatImg = $("#xaiHeatImg");
      const baseImg = $("#xaiBaseImg");
      const slider = $("#xaiOpacity");
      const valLbl = $("#xaiOpacityVal");

      slider.addEventListener("input", () => {
        heatImg.style.opacity = String(Number(slider.value) / 100);
        valLbl.textContent = `${slider.value}%`;
      });

      $$("#xaiModeGroup .seg-btn").forEach((b) =>
        b.addEventListener("click", () => {
          $$("#xaiModeGroup .seg-btn").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
          const m = b.dataset.mode;
          if (m === "original") {
            baseImg.style.opacity = "1";
            heatImg.style.opacity = "0";
          } else if (m === "heat") {
            baseImg.style.opacity = "0.18";
            heatImg.style.opacity = "1";
          } else {
            baseImg.style.opacity = "1";
            heatImg.style.opacity = String(Number(slider.value) / 100);
          }
        })
      );
    }

    // Wire differential diagnosis clicks
    $$("#activeResult .prob-item").forEach((item) =>
      item.addEventListener("click", () => openDiseaseModalByKey(item.dataset.label))
    );

    // Wire Print & Jump Advisor
    $("#printReportBtn")?.addEventListener("click", () => window.print());
    $("#jumpAdvisorBtn")?.addEventListener("click", () => switchView("advisor"));
  }

  function bindUploadControls() {
    const fileInput = $("#fileInput");
    const dropzone = $("#dropzone");

    $("#browseBtn").addEventListener("click", () => fileInput.click());
    $("#clearImgBtn").addEventListener("click", clearSelectedFile);
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) setSelectedFile(fileInput.files[0]);
    });

    ["dragenter", "dragover"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      })
    );
    dropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) setSelectedFile(f);
    });

    $("#analyzeBtn").addEventListener("click", runPrediction);

    // Camera modal
    $("#cameraBtn").addEventListener("click", openCamera);
    $("#closeCameraBtn").addEventListener("click", closeCamera);
    $("#cancelCameraBtn").addEventListener("click", closeCamera);
    $("#snapPhotoBtn").addEventListener("click", snapCameraPhoto);
  }

  async function openCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      toast("Camera capture is not supported in this browser.", true);
      return;
    }
    try {
      state.webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
      });
      $("#webcamVideo").srcObject = state.webcamStream;
      $("#cameraModal").classList.remove("hidden");
    } catch {
      toast("Could not access camera. Check browser permissions.", true);
    }
  }

  function closeCamera() {
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
    }
    $("#webcamVideo").srcObject = null;
    $("#cameraModal").classList.add("hidden");
  }

  function snapCameraPhoto() {
    const video = $("#webcamVideo");
    const canvas = $("#webcamCanvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (blob) {
          const f = new File([blob], "leaf_capture.jpg", { type: "image/jpeg" });
          setSelectedFile(f);
        }
        closeCamera();
      },
      "image/jpeg",
      0.92
    );
  }

  // ==================== CROP & SEED ADVISOR ====================
  function bindAdvisorControls() {
    const sliderPairs = [
      ["#slTemp", "#lblTemp", (v) => `${v}°C`],
      ["#slHum", "#lblHum", (v) => `${v}%`],
      ["#slRain", "#lblRain", (v) => `${v} mm`],
      ["#slPh", "#lblPh", (v) => Number(v).toFixed(1)],
    ];
    let debounceTimer = null;
    sliderPairs.forEach(([sel, lbl, fmt]) => {
      $(sel).addEventListener("input", () => {
        $(lbl).textContent = fmt($(sel).value);
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(runCropAdvisor, 220);
      });
    });

    $("#selSoil").addEventListener("change", runCropAdvisor);
    $("#selSeason").addEventListener("change", runCropAdvisor);
    $("#runAdvisorBtn").addEventListener("click", runCropAdvisor);

    $$("#irrigationGroup .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        $$("#irrigationGroup .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.irrigation = b.dataset.val;
        runCropAdvisor();
      })
    );

    // Location search
    let searchTimer = null;
    const cityInput = $("#cityInput");
    cityInput.addEventListener("input", () => {
      clearTimeout(searchTimer);
      const q = cityInput.value.trim();
      if (q.length < 2) {
        $("#cityResults").classList.add("hidden");
        return;
      }
      searchTimer = setTimeout(() => searchCity(q), 300);
    });
    $("#citySearchBtn").addEventListener("click", () => {
      const q = cityInput.value.trim();
      if (q.length >= 2) searchCity(q);
    });
    cityInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        const q = cityInput.value.trim();
        if (q.length >= 2) searchCity(q);
      }
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-wrap")) $("#cityResults").classList.add("hidden");
    });

    $("#geoLocateBtn").addEventListener("click", () => {
      if (!navigator.geolocation) {
        toast("Geolocation is unavailable in this browser.", true);
        return;
      }
      toast("Fetching your coordinates…");
      navigator.geolocation.getCurrentPosition(
        (pos) => fetchLiveWeather(pos.coords.latitude, pos.coords.longitude, "My Location"),
        () => toast("Location permission denied.", true)
      );
    });
  }

  async function searchCity(q) {
    const box = $("#cityResults");
    try {
      const data = await apiJson(`/api/weather/search?q=${encodeURIComponent(q)}`);
      const results = data.results || [];
      if (results.length === 0) {
        box.innerHTML = `<div style="padding:12px 14px; font-size:12.5px; color:var(--text-subtle);">No matching locations found.</div>`;
        box.classList.remove("hidden");
        return;
      }
      box.innerHTML = results
        .map(
          (r) => `
          <button type="button" class="search-option" data-lat="${r.latitude}" data-lon="${r.longitude}" data-name="${escapeHtml(r.display_name)}">
            <strong>${escapeHtml(r.name)}</strong>
            <small>${escapeHtml(r.display_name)} · ${r.latitude.toFixed(2)}°, ${r.longitude.toFixed(2)}°</small>
          </button>`
        )
        .join("");
      box.classList.remove("hidden");
      $$("#cityResults .search-option").forEach((opt) =>
        opt.addEventListener("click", () => {
          $("#cityInput").value = opt.dataset.name;
          box.classList.add("hidden");
          fetchLiveWeather(Number(opt.dataset.lat), Number(opt.dataset.lon), opt.dataset.name);
        })
      );
    } catch (err) {
      toast(err.message || "Location search failed", true);
    }
  }

  async function fetchLiveWeather(lat, lon, name) {
    try {
      const data = await apiJson(
        `/api/weather?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}&name=${encodeURIComponent(name)}`
      );
      state.weather = data;

      // Update topbar chip
      $("#topWeatherText").textContent =
        `${data.location_name.split(",")[0]} · ${data.current.temperature_c}°C · ${data.current.humidity_pct}% RH`;

      // Render weather card
      $("#weatherPlaceholder").classList.add("hidden");
      $("#weatherDisplay").classList.remove("hidden");
      $("#wxLocName").textContent = data.location_name;
      $("#wxTemp").textContent = `${data.current.temperature_c}°C`;
      $("#wxCondition").textContent = `${weatherEmoji(data.current.icon)} ${data.current.condition}`;
      $("#wxHum").textContent = `${data.current.humidity_pct}%`;
      $("#wxRain").textContent = `${data.summary_7d.total_precip_mm} mm`;
      $("#wxWind").textContent = `${data.current.wind_speed_kmh} km/h`;
      $("#wxAvgT").textContent = `${data.summary_7d.avg_temp_c}°C`;
      $("#wxAvgH").textContent = `${data.summary_7d.avg_humidity_pct}%`;
      $("#wxMoRain").textContent = `${Math.round(data.summary_7d.est_monthly_precip_mm)} mm`;

      $("#forecastStrip").innerHTML = (data.forecast || [])
        .map(
          (f) => `
          <div class="fc-day" title="${escapeHtml(f.condition)}">
            <div class="fc-lbl">${escapeHtml(dayLabel(f.date))}</div>
            <div>${weatherEmoji(f.icon)}</div>
            <div class="fc-t">${Math.round(f.temp_max_c)}° / ${Math.round(f.temp_min_c)}°</div>
            <div class="fc-r">${f.precip_mm > 0 ? `${f.precip_mm}mm` : "0mm"}</div>
          </div>`
        )
        .join("");

      // Sync sliders to live 7-day climate snapshot
      const t = Math.max(2, Math.min(44, Math.round(data.summary_7d.avg_temp_c * 2) / 2));
      const h = Math.max(10, Math.min(100, Math.round(data.summary_7d.avg_humidity_pct)));
      const rm = Math.max(0, Math.min(350, Math.round(data.summary_7d.est_monthly_precip_mm / 5) * 5));

      $("#slTemp").value = t;
      $("#lblTemp").textContent = `${t}°C`;
      $("#slHum").value = h;
      $("#lblHum").textContent = `${h}%`;
      $("#slRain").value = rm;
      $("#lblRain").textContent = `${rm} mm`;

      runCropAdvisor();
      toast(`Live weather synced for ${data.location_name.split(",")[0]}`);
    } catch (err) {
      toast(err.message || "Could not load live weather", true);
    }
  }

  async function runCropAdvisor() {
    const payload = {
      temperature_c: Number($("#slTemp").value),
      humidity_pct: Number($("#slHum").value),
      monthly_rainfall_mm: Number($("#slRain").value),
      soil_ph: Number($("#slPh").value),
      soil_type: $("#selSoil").value,
      season: $("#selSeason").value,
      irrigation: state.irrigation,
      top_n: 12,
    };

    try {
      const data = await apiJson("/api/recommend-crops", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      $("#climateSummaryLine").textContent = data.climate_zone_summary;
      $("#cropCountBadge").textContent = `${data.recommendations.length} ranked crops`;

      // Outbreak Alerts
      const alerts = data.disease_risk_alerts || [];
      if (alerts.length > 0) {
        $("#riskAlertsSection").classList.remove("hidden");
        $("#riskStrip").innerHTML = alerts
          .map((a) => {
            const cls = pathogenClass(a.pathogen_type);
            return `
              <div class="risk-card risk-${cls}" data-label="${escapeHtml(a.label_key)}">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:4px;">
                  <span class="badge badge-${cls}" style="font-size:10px; padding:1px 7px;">${escapeHtml(a.pathogen_type)}</span>
                  <span class="mono" style="font-size:11.5px; font-weight:700; color:${pathogenColor(a.pathogen_type)};">${a.risk_score}% risk</span>
                </div>
                <strong style="font-size:13px; display:block; color:var(--text);">${escapeHtml(a.disease_name)}</strong>
                <span style="font-size:11.5px; color:var(--text-muted);">${escapeHtml(a.crop_name)} · ${escapeHtml(a.risk_level)}</span>
              </div>`;
          })
          .join("");
        $$("#riskStrip .risk-card").forEach((c) =>
          c.addEventListener("click", () => openDiseaseModalByKey(c.dataset.label))
        );
      } else {
        $("#riskAlertsSection").classList.add("hidden");
      }

      // Ranked Crop Cards
      $("#cropsGrid").innerHTML = data.recommendations
        .map((c) => {
          const scoreCls = c.suitability_score >= 78 ? "" : c.suitability_score >= 60 ? "mid" : "low";
          return `
            <div class="card card-pad crop-card">
              <div class="crop-head">
                <div>
                  <span class="badge badge-neutral" style="margin-bottom:5px; font-size:10.5px;">${escapeHtml(c.category)}</span>
                  <h4 class="crop-name">${escapeHtml(c.name)}</h4>
                  <div style="font-size:12px; color:var(--text-muted); margin-top:2px;">${escapeHtml(c.fit_label)} · ${c.reasons.map(escapeHtml).join(" · ")}</div>
                </div>
                <div class="score-pill ${scoreCls}">
                  ${c.suitability_score}%
                  <div style="font-size:9px; font-weight:600; opacity:0.8; letter-spacing:0.04em;">FIT</div>
                </div>
              </div>

              <div class="mini-bars">
                <div class="mini-bar-item">
                  <span>Temp</span>
                  <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${c.breakdown.temperature}%"></div></div>
                </div>
                <div class="mini-bar-item">
                  <span>Humidity</span>
                  <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${c.breakdown.humidity}%"></div></div>
                </div>
                <div class="mini-bar-item">
                  <span>Rain</span>
                  <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${c.breakdown.rainfall}%"></div></div>
                </div>
                <div class="mini-bar-item">
                  <span>Soil pH</span>
                  <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${c.breakdown.soil_ph}%"></div></div>
                </div>
              </div>

              <div class="crop-specs">
                <div>Duration: <strong>${escapeHtml(c.duration_days)}</strong></div>
                <div>Water: <strong>${escapeHtml(c.water_need)}</strong></div>
                <div>Seed rate: <strong>${escapeHtml(c.seed_rate)}</strong></div>
                <div>Yield: <strong>${escapeHtml(c.yield_potential)}</strong></div>
                <div>Optimal Temp: <strong>${escapeHtml(c.optimal_temp)}</strong></div>
                <div>Soil pH: <strong>${escapeHtml(c.optimal_ph)}</strong></div>
              </div>

              <div style="font-size:11.5px; font-weight:700; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px;">Recommended Seed Varieties</div>
              <div class="seed-list">
                ${c.seed_varieties
                  .slice(0, 3)
                  .map(
                    (s) => `<div class="seed-item"><strong>${escapeHtml(s.name)}</strong><span>${escapeHtml(s.trait)}</span></div>`
                  )
                  .join("")}
              </div>
              <div style="font-size:11.5px; color:var(--text-subtle); margin-top:10px;">
                Monitor for: ${c.watch_diseases.map(escapeHtml).join(", ")}
              </div>
            </div>`;
        })
        .join("");
    } catch (err) {
      toast(err.message || "Could not load crop recommendations", true);
    }
  }

  // ==================== DISEASE ENCYCLOPEDIA ====================
  function bindLibraryControls() {
    $("#libSearch").addEventListener("input", renderLibraryGrid);
    $("#libCropFilter").addEventListener("change", renderLibraryGrid);
    $$("#libTypePills .pill-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        $$("#libTypePills .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.libType = btn.dataset.type;
        renderLibraryGrid();
      })
    );
  }

  async function loadLibrary() {
    try {
      const data = await apiJson("/api/diseases");
      state.allDiseases = data.diseases || [];
      const cropSel = $("#libCropFilter");
      cropSel.innerHTML =
        `<option value="all">All Crops (${data.crops.length})</option>` +
        data.crops.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
      renderLibraryGrid();
    } catch (err) {
      toast(err.message || "Failed to load disease encyclopedia", true);
    }
  }

  function renderLibraryGrid() {
    const q = ($("#libSearch").value || "").trim().toLowerCase();
    const crop = $("#libCropFilter").value;
    const t = state.libType;

    const filtered = state.allDiseases.filter((d) => {
      if (t !== "all" && d.pathogen_type !== t) return false;
      if (crop !== "all" && d.crop_name !== crop) return false;
      if (q) {
        const hay = `${d.crop_name} ${d.disease_name} ${d.scientific_name} ${d.pathogen_type} ${d.summary}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const grid = $("#diseaseGrid");
    if (filtered.length === 0) {
      grid.innerHTML = `<div class="card card-pad" style="grid-column:1/-1; text-align:center; color:var(--text-muted);">No matching diseases found. Try adjusting filters.</div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((d) => {
        const cls = pathogenClass(d.pathogen_type);
        const sCls = severityClass(d.severity);
        return `
          <button type="button" class="disease-card" data-label="${escapeHtml(d.label_key)}">
            <div style="display:flex; justify-content:space-between; gap:6px; align-items:center;">
              <span class="badge badge-${cls}">${escapeHtml(d.pathogen_type)}</span>
              <span class="badge badge-sev-${sCls}" style="font-size:10.5px;">${escapeHtml(d.severity)}</span>
            </div>
            <h3>${escapeHtml(d.disease_name)}</h3>
            <div class="sci">${escapeHtml(d.crop_name)} · ${escapeHtml(d.scientific_name)}</div>
            <p>${escapeHtml(d.summary)}</p>
          </button>`;
      })
      .join("");

    $$("#diseaseGrid .disease-card").forEach((c) =>
      c.addEventListener("click", () => {
        const found = state.allDiseases.find((x) => x.label_key === c.dataset.label);
        if (found) openDiseaseModal(found);
      })
    );
  }

  // ==================== MODAL ====================
  async function openDiseaseModalByKey(labelKey) {
    try {
      const info = await apiJson(`/api/diseases/${encodeURIComponent(labelKey)}`);
      openDiseaseModal(info);
    } catch {
      toast("Could not load disease monograph.", true);
    }
  }

  function openDiseaseModal(d) {
    const cls = pathogenClass(d.pathogen_type);
    const sCls = severityClass(d.severity);
    $("#modalBadges").innerHTML = `
      <span class="badge badge-${cls}">${escapeHtml(d.pathogen_type)}</span>
      <span class="badge badge-neutral">${escapeHtml(d.crop_name)}</span>
      <span class="badge badge-sev-${sCls}">Severity: ${escapeHtml(d.severity)}</span>
    `;
    $("#modalTitle").textContent = d.disease_name;
    $("#modalSci").textContent = `Causal agent: ${d.scientific_name}`;
    $("#modalBody").innerHTML = `
      <p style="margin-top:0; font-size:14px;">${escapeHtml(d.summary)}</p>
      ${
        d.favorable_weather
          ? `<div class="callout callout-info" style="margin-bottom:14px;">
              <div><strong>Favorable Conditions:</strong> ${d.favorable_weather.temp_min}–${d.favorable_weather.temp_max}°C · ${escapeHtml(d.favorable_weather.note)}</div>
            </div>`
          : ""
      }
      <div class="two-col-lists" style="margin-bottom:14px;">
        <div class="list-box">
          <h4>Causes</h4>
          <ul class="clean-list">${d.causes.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
        </div>
        <div class="list-box">
          <h4>Symptoms</h4>
          <ul class="clean-list">${d.symptoms.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
        </div>
      </div>
      <div class="list-box" style="margin-bottom:14px;">
        <h4>Prevention Methods</h4>
        <ul class="clean-list">${d.prevention.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
      </div>
      <div class="two-col-lists" style="margin-bottom:14px;">
        <div class="list-box organic">
          <h4>Organic / Biological</h4>
          <ul class="clean-list">${d.treatments_organic.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
        </div>
        <div class="list-box chemical">
          <h4>Chemical / Conventional</h4>
          <ul class="clean-list">${d.treatments_chemical.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
        </div>
      </div>
      <div>
        <div style="font-size:12px; font-weight:700; color:var(--text-muted); margin-bottom:7px; text-transform:uppercase; letter-spacing:0.05em;">Resistant Seed Varieties</div>
        <div class="variety-chips">
          ${d.resistant_varieties.map((v) => `<span class="variety-chip">${escapeHtml(v)}</span>`).join("")}
        </div>
      </div>
    `;
    $("#detailModal").classList.remove("hidden");
  }

  function bindModal() {
    $("#closeModalBtn").addEventListener("click", () => $("#detailModal").classList.add("hidden"));
    $("#detailModal").addEventListener("click", (e) => {
      if (e.target.id === "detailModal") $("#detailModal").classList.add("hidden");
    });
  }

  // ==================== SCAN HISTORY ====================
  function bindHistoryControls() {
    let t = null;
    $("#histSearch").addEventListener("input", () => {
      clearTimeout(t);
      t = setTimeout(loadHistory, 220);
    });
    $("#histType").addEventListener("change", loadHistory);
  }

  async function loadHistory() {
    const q = ($("#histSearch").value || "").trim();
    const t = $("#histType").value;
    const params = new URLSearchParams();
    if (q) params.set("search", q);
    if (t && t !== "all") params.set("pathogen_type", t);

    try {
      const data = await apiJson(`/api/history?${params.toString()}`);
      const a = data.analytics;

      $("#historyKpis").innerHTML = `
        <div class="card kpi-card"><div class="kpi-label">Total Scans</div><div class="kpi-value">${a.total_scans}</div></div>
        <div class="card kpi-card"><div class="kpi-label">Diseased Leaves</div><div class="kpi-value" style="color:var(--bac);">${a.diseased_scans}</div></div>
        <div class="card kpi-card"><div class="kpi-label">Healthy Leaves</div><div class="kpi-value" style="color:var(--ok);">${a.healthy_scans}</div></div>
        <div class="card kpi-card"><div class="kpi-label">Avg Confidence</div><div class="kpi-value">${a.total_scans ? (a.avg_confidence * 100).toFixed(1) + "%" : "—"}</div></div>
      `;

      renderDonut(a.by_pathogen_type || {});

      const tbody = $("#historyTbody");
      if (!data.scans || data.scans.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; padding:32px; color:var(--text-subtle);">No scans recorded yet. Analyze a leaf in Diagnose Studio to build your history.</td></tr>`;
        return;
      }

      tbody.innerHTML = data.scans
        .map((s) => {
          const cls = pathogenClass(s.pathogen_type);
          const thumb = s.thumbnail_b64
            ? `<img class="thumb-sm" src="${s.thumbnail_b64}" alt="Leaf" />`
            : `<div class="thumb-sm" style="background:var(--surface-tint); display:grid; place-items:center;">🌿</div>`;
          return `
            <tr>
              <td>${thumb}</td>
              <td>
                <strong style="color:var(--text);">${escapeHtml(s.disease_name)}</strong>
                <div style="font-size:11.5px; color:var(--text-muted);">${escapeHtml(s.crop_name)} · ${escapeHtml(s.filename)}</div>
              </td>
              <td><span class="badge badge-${cls}">${escapeHtml(s.pathogen_type)}</span></td>
              <td class="mono" style="font-weight:600;">${(s.confidence * 100).toFixed(1)}%</td>
              <td style="font-size:12px; color:var(--text-muted);">${escapeHtml(fmtDate(s.created_at))}</td>
              <td style="text-align:right; white-space:nowrap;">
                <button type="button" class="btn btn-ghost btn-sm" data-view-label="${escapeHtml(s.label_key)}">View</button>
                <button type="button" class="btn btn-danger-ghost btn-sm" data-del-id="${s.id}">Delete</button>
              </td>
            </tr>`;
        })
        .join("");

      $$("[data-view-label]").forEach((b) =>
        b.addEventListener("click", () => openDiseaseModalByKey(b.dataset.viewLabel))
      );
      $$("[data-del-id]").forEach((b) =>
        b.addEventListener("click", async () => {
          try {
            await apiJson(`/api/history/${b.dataset.delId}`, { method: "DELETE" });
            toast("Scan removed.");
            loadHistory();
          } catch (err) {
            toast(err.message, true);
          }
        })
      );
    } catch (err) {
      toast(err.message || "Could not load scan history", true);
    }
  }

  function renderDonut(byType) {
    const wrap = $("#donutWrap");
    const entries = Object.entries(byType);
    const total = entries.reduce((acc, [, v]) => acc + v, 0);
    if (total === 0) {
      wrap.innerHTML = `<div style="font-size:13px; color:var(--text-subtle); text-align:center;">Analyze leaves to see pathogen breakdown.</div>`;
      return;
    }

    const r = 64;
    const circ = 2 * Math.PI * r;
    let offset = 0;
    const segments = entries
      .map(([k, v]) => {
        const len = (v / total) * circ;
        const seg = `<circle cx="80" cy="80" r="${r}" fill="none" stroke="${pathogenColor(k)}" stroke-width="22"
          stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" />`;
        offset += len;
        return seg;
      })
      .join("");

    wrap.innerHTML = `
      <svg width="160" height="160" viewBox="0 0 160 160" style="transform:rotate(-90deg);">
        ${segments}
        <text x="80" y="80" text-anchor="middle" dominant-baseline="central" transform="rotate(90 80 80)"
          style="font-family:var(--font-mono); font-size:22px; font-weight:700; fill:var(--forest);">${total}</text>
      </svg>
      <div class="legend-list">
        ${entries
          .map(
            ([k, v]) => `
            <div class="legend-row">
              <span><span class="legend-swatch" style="background:${pathogenColor(k)};"></span>${escapeHtml(k)}</span>
              <strong class="mono">${v} (${Math.round((v / total) * 100)}%)</strong>
            </div>`
          )
          .join("")}
      </div>
    `;
  }

  // ==================== INIT ====================
  function init() {
    bindNav();
    bindUploadControls();
    bindAdvisorControls();
    bindLibraryControls();
    bindHistoryControls();
    bindModal();
    loadHealth();
    loadSamples();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
