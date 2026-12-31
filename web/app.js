/* ATCS Dishub Bandung x RawTheFinest Frontend Controller */

const state = {
  activePage: "beranda",
  cameras: [],
  activeCameraId: "cam-dago",
  mapMode: "osm",
  leafletMap: null,
  leafletMarkers: {},
  overview: null,
  analytics: null,
  analyticsTab: "live",
  samples: [],
  cnnData: null,
  selectedPatchCell: [3, 3],
  quizAnswers: {},
};

const KERNEL_PRESETS = {
  sobel_x: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
  sobel_y: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
  edge: [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
  sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
  blur: [[0.11, 0.11, 0.11], [0.11, 0.11, 0.11], [0.11, 0.11, 0.11]],
  identity: [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
};

const PIPELINE_INFO = {
  input: "<strong>Tahap 1 — Sampling 16 Frame Klip:</strong> Video berdurasi beberapa detik diambil 16 frame secara merata (uniform linspace) lalu di-resize ke 112×112 RGB dan dinormalisasi ke rentang [0, 1].",
  conv: "<strong>Tahap 2 — TimeDistributed MobileNetV2 (CNN):</strong> Setiap frame melewati backbone MobileNetV2 pretrained ImageNet untuk mengekstrak peta fitur spasial (tepi jalan, posisi stang, postur pengendara, rokok, atau pergerakan antar kendaraan).",
  pool: "<strong>Tahap 3 — Global Average Pooling 2D:</strong> Mengubah peta fitur 4×4×1280 tiap frame menjadi 1 vektor ringkas berdimensi 1280, sehingga 1 klip menjadi urutan matriks (16 × 1280).",
  bilstm: "<strong>Tahap 4 — Bidirectional LSTM (128 unit × 2 arah):</strong> Membaca urutan fitur dari frame 1→16 dan 16→1 sekaligus. Ini krusial untuk membedakan gerakan dinamis seperti <em>weaving</em> (zig-zag) vs <em>overtaking</em> vs <em>normal</em>.",
  softmax: "<strong>Tahap 5 — Dense + Softmax Classifier:</strong> Layer Dense(128, ReLU) dan Softmax menghasilkan probabilitas untuk 5 kelas aktif: normal, weaving, smoking, overtaking, dan distracted_riding.",
};

const CNN_QUIZ = [
  {
    q: "Mengapa model ini menggabungkan CNN (MobileNetV2) dengan BiLSTM untuk mendeteksi aktivitas pengendara?",
    opts: [
      "Karena 1 gambar statis saja sulit membedakan pola gerak antar-waktu seperti zig-zag (weaving) dan melaju lurus",
      "Karena CNN tidak bisa membaca gambar berwarna RGB",
      "Agar ukuran resolusi video berubah menjadi 4K secara otomatis",
      "Karena BiLSTM digunakan untuk menghapus suara audio video",
    ],
    ans: 0,
    exp: "CNN mengekstrak fitur spasial tiap frame, sedangkan BiLSTM memodelkan perubahan gerakan sekuensial antar 16 frame.",
  },
  {
    q: "Apa fungsi utama operasi konvolusi dengan kernel 3×3 pada citra kamera CCTV?",
    opts: [
      "Memutar orientasi video 90 derajat",
      "Mendeteksi pola lokal seperti tepi, garis marka, kontur motor, atau tekstur objek",
      "Mengompresi file MP4 menjadi JPEG",
      "Menambahkan timestamp digital ke video",
    ],
    ans: 1,
    exp: "Kernel 3×3 menggeser jendela bobot di atas piksel gambar untuk menonjolkan pola tepi, sudut, maupun tekstur tertentu.",
  },
  {
    q: "Apa yang dilakukan fungsi aktivasi ReLU: f(z) = max(0, z) setelah konvolusi?",
    opts: [
      "Menggandakan seluruh nilai negatif menjadi positif",
      "Membuang nilai negatif menjadi 0 agar jaringan bersifat non-linear dan fokus pada aktivasi fitur kuat",
      "Memperbesar resolusi citra menjadi 2 kali lipat",
      "Menyamakan semua bobot kernel menjadi 1",
    ],
    ans: 1,
    exp: "ReLU menihilkan nilai respons negatif (max(0, z)) dan mempertahankan sinyal fitur positif.",
  },
  {
    q: "Apa dampak Max Pooling 2×2 terhadap peta fitur berukuran 56×56?",
    opts: [
      "Ukurannya menjadi 112×112",
      "Ukurannya menyusut menjadi 28×28 sambil mempertahankan aktivasi maksimum di tiap area 2×2",
      "Semua nilai piksel menjadi rata-rata global 1×1",
      "Jumlah frame video bertambah dari 16 menjadi 32",
    ],
    ans: 1,
    exp: "Max Pooling 2×2 stride 2 mengurangi dimensi spasial separuhnya (56×56 → 28×28) sehingga komputasi lebih ringan dan tahan pergeseran kecil.",
  },
  {
    q: "Pada dataset lokal saat ini, mengapa folder no_helmet, phone_use, triple_riding, dan dangerous_overtaking tidak ikut muncul di prediksi?",
    opts: [
      "Karena terjadi bug pada OpenCV",
      "Karena keempat folder tersebut kosong (0 klip), sehingga notebook otomatis melatih 5 kelas yang berisi video saja",
      "Karena Softmax hanya mendukung maksimal 5 kelas",
      "Karena semua kelas tersebut digabung ke dalam kelas smoking",
    ],
    ans: 1,
    exp: "Notebook menyaring PAPER_CLASSES berdasarkan folder yang memiliki video. Kelas dengan 0 klip dilewati secara normal hingga datanya diisi.",
  },
];

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtPct(v) {
  return `${(Number(v || 0) * 100).toFixed(1)}%`;
}

function statusBadgeHtml(pred) {
  if (!pred) return `<span class="badge badge-slate">Menunggu</span>`;
  if (!pred.is_violation) return `<span class="badge badge-success">Normal</span>`;
  if (pred.severity === "tinggi") return `<span class="badge badge-danger">${esc(pred.display_name)}</span>`;
  return `<span class="badge badge-warning">${esc(pred.display_name)}</span>`;
}

// ---------- CLOCK & NAVIGATION ----------
function startClock() {
  const el = document.getElementById("wibClock");
  const tick = () => {
    const now = new Date();
    el.textContent = now.toLocaleTimeString("id-ID", { hour12: false }) + " WIB";
  };
  tick();
  setInterval(tick, 1000);
}

function switchPage(pageId) {
  state.activePage = pageId;
  if (window.location.hash !== `#${pageId}`) {
    history.replaceState(null, "", `#${pageId}`);
  }
  document.querySelectorAll(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${pageId}`));
  document.querySelectorAll(".nav-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.page === pageId));

  // Manage live MJPEG socket carefully so browser HTTP/1.1 connections never block
  const liveImg = document.getElementById("liveStreamImg");
  if (pageId === "live") {
    startLiveStream(state.activeCameraId);
  } else {
    liveImg.removeAttribute("src");
  }

  if (pageId === "peta") {
    setTimeout(() => {
      if (state.leafletMap) state.leafletMap.invalidateSize();
      renderMap();
    }, 60);
  }
  if (pageId === "grafik") loadAnalytics();
  if (pageId === "cnn" && !state.cnnData) runCnnExplorer();
}

// ---------- DATA FETCHING ----------
async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const d = await res.json();
    const pill = document.getElementById("aiStatusPill");
    const txt = document.getElementById("aiStatusText");
    pill.classList.remove("warming", "ready", "error");
    if (d.error) {
      pill.classList.add("error");
      txt.textContent = "Error Model";
      pill.title = d.error;
    } else if (d.ready) {
      pill.classList.add("ready");
      txt.textContent = "CNN-BiLSTM Siap";
      pill.title = d.warmup_ms ? `Model siap (warmup ${d.warmup_ms} ms)` : "Model siap";
    } else {
      pill.classList.add("warming");
      txt.textContent = "Warming Up AI...";
      pill.title = "";
    }
  } catch (_) {}
}

async function fetchOverview() {
  try {
    const res = await fetch("/api/overview");
    const data = await res.json();
    state.overview = data;
    state.cameras = data.cameras || [];
    renderHome(data);
    renderLiveCameraSelectors();
    if (state.activePage === "peta") renderMap();
    if (state.activePage === "live") updateLiveTelemetryFromCache();
  } catch (err) {
    console.error("Gagal memuat overview:", err);
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/sample-videos");
    const data = await res.json();
    state.samples = data.samples || [];
    const optHtml = state.samples
      .map((s) => `<option value="${esc(s.path)}">[${esc(s.label)}] ${esc(s.filename)}${s.is_test ? " (test)" : ""}</option>`)
      .join("");
    document.getElementById("sampleVideoSelect").innerHTML = optHtml;
    document.getElementById("cnnSampleSelect").innerHTML = optHtml;
  } catch (_) {}
}

// ---------- BERANDA ----------
function renderHome(data) {
  const cfg = data.labels_config || {};
  document.getElementById("kpiCameras").textContent = String((data.cameras || []).length);
  document.getElementById("kpiAccuracy").textContent = cfg.accuracy != null ? fmtPct(cfg.accuracy) : "--%";
  document.getElementById("kpiF1").textContent = cfg.f1_macro != null ? `F1 Macro: ${fmtPct(cfg.f1_macro)}` : "F1 Macro: --%";
  document.getElementById("kpiClips").textContent = String(data.total_clips || 0);
  const activeCnt = (data.class_catalog || []).filter((c) => c.trained).length;
  const inactiveCnt = (data.class_catalog || []).length - activeCnt;
  const subEl = document.getElementById("kpiClassesSub");
  if (subEl) subEl.textContent = `${activeCnt} kelas aktif dilatih`;
  const badgeEl = document.getElementById("classSummaryBadge");
  if (badgeEl) badgeEl.textContent = `${activeCnt} Aktif / ${inactiveCnt} Cadangan`;
  const totalLiveViol = Object.values(data.live_violation_counts || {}).reduce((a, b) => a + b, 0);
  document.getElementById("kpiLiveViolations").textContent = String(totalLiveViol);

  const catHtml = (data.class_catalog || [])
    .map((c) => {
      const badge = c.trained
        ? `<span class="badge badge-blue">${c.clip_count} klip (Aktif)</span>`
        : `<span class="badge badge-slate">0 klip (Kosong)</span>`;
      return `
        <div class="class-row ${c.trained ? "" : "inactive"}">
          <div class="class-row-left">
            <span class="swatch" style="background:${esc(c.color)}"></span>
            <div>
              <strong>${esc(c.display_name)}</strong>
              <div class="muted-sm mono">${esc(c.id)}</div>
            </div>
          </div>
          ${badge}
        </div>`;
    })
    .join("");
  document.getElementById("classCatalogList").innerHTML = catHtml;

  const ts = Date.now();
  const homeCamHtml = (data.cameras || [])
    .map((cam) => `
      <button class="mini-cam-card" type="button" onclick="openCameraLive('${esc(cam.id)}')">
        <img src="/api/cameras/${esc(cam.id)}/snapshot?t=${ts}" alt="${esc(cam.name)}" />
        <div class="mini-cam-meta">
          <span><strong>${esc(cam.code)}</strong> ${esc(cam.name.split(" (")[0])}</span>
          ${statusBadgeHtml(cam.prediction)}
        </div>
      </button>`)
    .join("");
  document.getElementById("homeCameraGrid").innerHTML = homeCamHtml;

  renderEventFeed(document.getElementById("homeEventList"), data.recent_events || []);
}

function renderEventFeed(container, events) {
  if (!events.length) {
    container.innerHTML = `<div class="muted-sm">Belum ada deteksi sesi live. Buka Live CCTV untuk memulai stream sliding-window.</div>`;
    return;
  }
  container.innerHTML = events
    .map((e) => `
      <div class="event-item" style="border-left-color:${esc(e.color)}">
        <div>
          <strong>${esc(e.camera_code)}</strong> — ${esc(e.display_name)}
          <div class="muted-sm">${esc(e.clip_name)} • Conf ${fmtPct(e.confidence)}</div>
        </div>
        <span class="mono muted-sm">${esc(e.time)}</span>
      </div>`)
    .join("");
}

// ---------- PETA KAMERA ----------
function renderMap() {
  const filterVal = document.getElementById("mapFilterSelect").value;
  const filtered = state.cameras.filter((c) => {
    if (filterVal === "violation") return c.prediction && c.prediction.is_violation;
    if (filterVal === "normal") return !c.prediction || !c.prediction.is_violation;
    return true;
  });

  // Sidebar list
  document.getElementById("mapCameraList").innerHTML = filtered
    .map((c) => `
      <div class="cam-list-item ${c.id === state.activeCameraId ? "selected" : ""}" onclick="focusMapCamera('${esc(c.id)}')">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <strong>${esc(c.code)} — ${esc(c.name)}</strong>
          ${statusBadgeHtml(c.prediction)}
        </div>
        <div class="muted-sm">${esc(c.corridor)}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px;">
          <span class="mono muted-sm">${c.lat.toFixed(4)}, ${c.lng.toFixed(4)}</span>
          <button class="btn btn-sm btn-primary" type="button" onclick="event.stopPropagation(); openCameraLive('${esc(c.id)}')">Buka Live</button>
        </div>
      </div>`)
    .join("");

  const osmDiv = document.getElementById("leafletMap");
  const svgDiv = document.getElementById("svgMapFallback");
  const canLeaflet = state.mapMode === "osm" && typeof window.L !== "undefined";

  osmDiv.classList.toggle("hidden", !canLeaflet);
  svgDiv.classList.toggle("hidden", canLeaflet);

  if (canLeaflet) {
    if (!state.leafletMap) {
      state.leafletMap = window.L.map("leafletMap").setView([-6.9175, 107.615], 13);
      window.L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 18,
      }).addTo(state.leafletMap);
    }
    Object.values(state.leafletMarkers).forEach((m) => m.remove());
    state.leafletMarkers = {};

    filtered.forEach((c) => {
      const col = c.prediction ? c.prediction.color : "#64748b";
      const marker = window.L.circleMarker([c.lat, c.lng], {
        radius: 11,
        fillColor: col,
        color: "#ffffff",
        weight: 3,
        opacity: 1,
        fillOpacity: 0.92,
      }).addTo(state.leafletMap);

      const predTxt = c.prediction ? `${c.prediction.display_name} (${fmtPct(c.prediction.confidence)})` : "Warmup...";
      marker.bindPopup(`
        <div style="min-width:210px">
          <strong>${esc(c.code)} — ${esc(c.name)}</strong><br/>
          <small>${esc(c.corridor)}</small><br/>
          <div style="margin:6px 0">Status: <strong>${esc(predTxt)}</strong></div>
          <button onclick="openCameraLive('${esc(c.id)}')" style="padding:6px 10px;background:#1d4ed8;color:#fff;border:0;border-radius:6px;cursor:pointer;">Buka Live Stream</button>
        </div>
      `);
      state.leafletMarkers[c.id] = marker;
    });
  } else {
    renderOfflineBandungSvgMap(svgDiv, filtered);
  }
}

function renderOfflineBandungSvgMap(container, cams) {
  const minLng = 107.575, maxLng = 107.658;
  const minLat = -6.955, maxLat = -6.885;
  const W = 800, H = 500;
  const projX = (lng) => ((lng - minLng) / (maxLng - minLng)) * (W - 120) + 60;
  const projY = (lat) => H - (((lat - minLat) / (maxLat - minLat)) * (H - 100) + 50);

  const nodes = cams
    .map((c) => {
      const x = projX(c.lng);
      const y = projY(c.lat);
      const col = c.prediction ? c.prediction.color : "#64748b";
      const lbl = c.prediction ? c.prediction.predicted_label : "standby";
      return `
        <g style="cursor:pointer" onclick="openCameraLive('${esc(c.id)}')">
          <circle cx="${x}" cy="${y}" r="18" fill="${col}" fill-opacity="0.22"></circle>
          <circle cx="${x}" cy="${y}" r="9" fill="${col}" stroke="#fff" stroke-width="2.5"></circle>
          <rect x="${x + 13}" y="${y - 18}" width="160" height="34" rx="6" fill="#1e293b" stroke="#334155"></rect>
          <text x="${x + 21}" y="${y - 3}" fill="#f8fafc" font-size="11.5" font-weight="700">${esc(c.code)} ${esc(c.name.split(" (")[0])}</text>
          <text x="${x + 21}" y="${y + 11}" fill="#93c5fd" font-size="10.5">${esc(lbl)}</text>
        </g>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;display:block">
      <defs>
        <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
          <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" stroke-width="1"/>
        </pattern>
      </defs>
      <rect width="${W}" height="${H}" fill="#0f172a" />
      <rect width="${W}" height="${H}" fill="url(#grid)" />
      <!-- Koridor Jalan Utama Bandung Skematis -->
      <path d="M 80 120 L 340 160 L 660 220" stroke="#334155" stroke-width="8" fill="none" stroke-linecap="round"/>
      <path d="M 320 60 L 310 260 L 580 420" stroke="#334155" stroke-width="8" fill="none" stroke-linecap="round"/>
      <path d="M 160 300 L 680 300" stroke="#334155" stroke-width="6" fill="none" stroke-linecap="round"/>
      <text x="20" y="30" fill="#94a3b8" font-size="13" font-weight="700">WALL MAP SKEMATIS ATCS KOTA BANDUNG (MODE OFFLINE)</text>
      ${nodes}
    </svg>`;
}

window.focusMapCamera = function (camId) {
  state.activeCameraId = camId;
  const cam = state.cameras.find((c) => c.id === camId);
  if (cam && state.leafletMap && state.leafletMarkers[camId]) {
    state.leafletMap.setView([cam.lat, cam.lng], 14);
    state.leafletMarkers[camId].openPopup();
  }
  renderMap();
};

window.openCameraLive = function (camId) {
  state.activeCameraId = camId;
  switchPage("live");
};

// ---------- LIVE CCTV & UPLOAD ----------
function renderLiveCameraSelectors() {
  const sel = document.getElementById("liveCameraSelect");
  sel.innerHTML = state.cameras.map((c) => `<option value="${esc(c.id)}">${esc(c.code)} — ${esc(c.name)}</option>`).join("");
  sel.value = state.activeCameraId;

  const ts = Date.now();
  document.getElementById("allCamerasGrid").innerHTML = state.cameras
    .map((c) => `
      <button class="cam-tile ${c.id === state.activeCameraId ? "active" : ""}" type="button" onclick="startLiveStream('${esc(c.id)}')">
        <img data-cam-snap="${esc(c.id)}" src="/api/cameras/${esc(c.id)}/snapshot?t=${ts}" alt="${esc(c.name)}" />
        <div class="cam-tile-body">
          <div>
            <strong>${esc(c.code)}</strong>
            <div class="muted-sm">${esc(c.name.split(" (")[0])}</div>
          </div>
          ${statusBadgeHtml(c.prediction)}
        </div>
      </button>`)
    .join("");
}

window.startLiveStream = function (camId) {
  state.activeCameraId = camId;
  const sel = document.getElementById("liveCameraSelect");
  if (sel) sel.value = camId;

  const cam = state.cameras.find((c) => c.id === camId);
  if (cam) {
    document.getElementById("liveCamTitle").textContent = `${cam.code} — ${cam.name}`;
    document.getElementById("liveCamCorridor").textContent = cam.corridor;
  }

  document.querySelectorAll(".cam-tile").forEach((el) => {
    const img = el.querySelector("img");
    el.classList.toggle("active", img && img.dataset.camSnap === camId);
  });

  const liveImg = document.getElementById("liveStreamImg");
  liveImg.src = `/api/cameras/${encodeURIComponent(camId)}/stream?t=${Date.now()}`;
  pollActiveCameraState();
};

function updateLiveTelemetryFromCache() {
  const cam = state.cameras.find((c) => c.id === state.activeCameraId);
  if (cam && cam.prediction) renderTelemetryPanel(cam.prediction, cam.active_riders || []);
}

async function pollActiveCameraState() {
  if (state.activePage !== "live") return;
  try {
    const res = await fetch(`/api/cameras/${encodeURIComponent(state.activeCameraId)}/state`);
    if (!res.ok) return;
    const data = await res.json();
    if (data.camera && data.camera.prediction) {
      renderTelemetryPanel(data.camera.prediction, data.camera.active_riders || []);
    }
    renderEventFeed(document.getElementById("liveCamEvents"), data.events || []);
  } catch (_) {}
}

function renderTelemetryPanel(pred, riders = []) {
  const badge = document.getElementById("livePredBadge");
  badge.className = `badge ${pred.is_violation ? (pred.severity === "tinggi" ? "badge-danger" : "badge-warning") : "badge-success"}`;
  badge.textContent = pred.is_violation ? "PELANGGARAN" : "AMAN";

  document.getElementById("livePredName").textContent = pred.display_name;
  document.getElementById("livePredDesc").textContent = pred.description;
  document.getElementById("livePredConf").textContent = fmtPct(pred.confidence);
  document.getElementById("livePredLatency").textContent = `${pred.latency_ms} ms`;
  document.getElementById("livePredFps").textContent = `${pred.model_fps} FPS`;

  const riderWrap = document.getElementById("liveRiderTracks");
  if (riderWrap) {
    riderWrap.innerHTML = riders.length
      ? riders
          .map((r) => `
            <div class="event-item" style="border-left-color:${r.is_violation ? "#dc2626" : "#16a34a"}">
              <div>
                <strong>Motor #${r.track_id}</strong> (${r.rider_count} org) — ${esc((r.labels_display || []).join(" + "))}
              </div>
              <span class="mono muted-sm">${fmtPct(r.confidence)}</span>
            </div>`)
          .join("")
      : `<div class="muted-sm">Menunggu deteksi kotak pengendara...</div>`;
  }

  const probs = Object.entries(pred.probabilities || {}).sort((a, b) => b[1] - a[1]);
  document.getElementById("liveProbsBars").innerHTML = probs
    .map(([cls, val]) => `
      <div class="prob-row">
        <div class="prob-head">
          <span class="mono">${esc(cls)}</span>
          <strong class="mono">${fmtPct(val)}</strong>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width:${(val * 100).toFixed(1)}%;background:${cls === "normal" ? "#16a34a" : "#2563eb"}"></div>
        </div>
      </div>`)
    .join("");
}

function renderPredictionResult(box, res) {
  const tracks = res.rider_tracks || [];
  const tracksHtml = tracks.length
    ? `
      <div class="table-scroll mt-12">
        <table class="data-table">
          <thead><tr><th>ID Kotak</th><th>Jml Orang</th><th>Pelanggaran / Status</th><th>Conf</th></tr></thead>
          <tbody>
            ${tracks.map((t) => `
              <tr>
                <td class="mono"><strong>#${t.track_id}</strong></td>
                <td class="mono">${t.rider_count} org</td>
                <td>${t.is_violation ? `<span class="badge badge-danger">${esc(t.labels_display.join(" + "))}</span>` : `<span class="badge badge-success">Normal (Aman)</span>`}</td>
                <td class="mono">${fmtPct(t.confidence)}</td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>`
    : `<p class="muted-sm mt-8">Tidak ada pengendara motor terdeteksi di frame sampel.</p>`;

  const previewImg = res.stream_url ? esc(res.stream_url) : esc(res.thumbnail_b64);
  const dlLink = res.download_url ? `<a class="btn btn-sm btn-secondary" href="${esc(res.download_url)}">Unduh Video Anotasi (.mp4)</a>` : "";

  box.classList.remove("empty");
  box.innerHTML = `
    <div style="display:grid;gap:12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div>
          <strong>${esc(res.filename)}</strong>
          <div class="muted-sm">
            Resolusi ${esc(res.resolution)} • ${res.total_frames} frame (${res.duration_s} dtk) • Terkotaki: <strong>${res.tracked_riders_count || tracks.length}</strong> motor
          </div>
        </div>
        ${statusBadgeHtml(res)}
      </div>
      <div style="background:#020617;border-radius:10px;overflow:hidden;border:1px solid var(--border);">
        <img src="${previewImg}" alt="Video hasil deteksi kotak pengendara" style="width:100%;max-height:360px;object-fit:contain;display:block;" />
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <span class="muted-sm">
          Pipeline YOLO + Helmet + CNN-BiLSTM: <strong class="mono">${res.pipeline_ms || res.latency_ms} ms</strong> (${res.pipeline_fps || res.model_fps} FPS analisis)
        </span>
        ${dlLink}
      </div>
      ${tracksHtml}
    </div>`;
}

// ---------- GRAFIK PELANGGARAN & EVALUASI ----------
async function loadAnalytics() {
  try {
    const res = await fetch("/api/analytics");
    const data = await res.json();
    state.analytics = data;
    renderAnalytics(data);
  } catch (err) {
    console.error("Gagal memuat analytics:", err);
  }
}

function renderAnalytics(data) {
  document.getElementById("evalKpis").innerHTML = (data.metrics || [])
    .map((m) => `
      <div class="kpi-box-light">
        <div class="kpi-label">${esc(m.metric)}</div>
        <div class="kpi-val mono">${fmtPct(m.score)}</div>
        <div class="kpi-sub">Evaluasi 17 klip uji</div>
      </div>`)
    .join("");

  // 1) Per-class Precision / Recall / F1 grouped SVG bar chart
  const clsRows = (data.classification_report || []).filter(
    (r) => !["accuracy", "macro avg", "weighted avg"].includes(r.name)
  );
  renderGroupedBarSvg(document.getElementById("perClassChart"), clsRows);

  // 2) Live Violation bar chart
  renderLiveViolationSvg(document.getElementById("liveViolationChart"), data.live_violation_counts || {}, data.camera_violations || []);

  // 3) Training Curve SVG
  renderTrainingCurveSvg(document.getElementById("trainingCurveChart"), data.training_log || []);

  // 4) Confusion Matrix HTML table
  const cm = data.confusion_matrix || { classes: [], matrix: [] };
  const maxVal = Math.max(1, ...cm.matrix.flat());
  const headCells = cm.classes.map((c) => `<th class="mono">${esc(c)}</th>`).join("");
  const bodyRows = cm.matrix
    .map((row, ri) => {
      const cells = row
        .map((v, ci) => {
          const alpha = v === 0 ? 0.04 : 0.16 + 0.72 * (v / maxVal);
          const bg = ri === ci ? `rgba(29, 78, 216, ${alpha.toFixed(2)})` : v > 0 ? `rgba(220, 38, 38, ${alpha.toFixed(2)})` : "#f8fafc";
          const fg = alpha > 0.52 ? "#fff" : "#0f172a";
          return `<td class="cm-cell mono" style="background:${bg};color:${fg}">${v}</td>`;
        })
        .join("");
      return `<tr><th class="mono">${esc(cm.classes[ri])}</th>${cells}</tr>`;
    })
    .join("");
  document.getElementById("cmTableWrap").innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>Aktual \\ Prediksi</th>${headCells}</tr></thead>
        <tbody>${bodyRows}</tbody>
      </table>
    </div>`;

  const topC = data.top_confusions || [];
  document.getElementById("confusionInsights").innerHTML = topC.length
    ? `<strong>Kesalahan Tebak Utama:</strong> ${topC
        .map((x) => `<code>${esc(x.actual)}</code> → <code>${esc(x.predicted)}</code> (${x.count}×)`)
        .join("; ")}`
    : "Tidak ada kesalahan klasifikasi pada data uji.";

  renderAnalyticsTable();
}

function renderGroupedBarSvg(container, rows) {
  if (!rows.length) { container.innerHTML = "<p class='muted-sm'>Data belum tersedia.</p>"; return; }
  const W = 580, H = 260, padL = 44, padB = 50, padT = 26, padR = 16;
  const chartW = W - padL - padR, chartH = H - padT - padB;
  const grpW = chartW / rows.length;
  const barW = Math.min(18, (grpW - 18) / 3);
  const colors = ["#1d4ed8", "#16a34a", "#ea580c"];
  const keys = ["precision", "recall", "f1_score"];

  let bars = "";
  rows.forEach((r, idx) => {
    const gx = padL + idx * grpW + grpW / 2 - (3 * barW) / 2;
    keys.forEach((k, ki) => {
      const val = r[k] || 0;
      const bh = val * chartH;
      const x = gx + ki * (barW + 2);
      const y = padT + chartH - bh;
      bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="3" fill="${colors[ki]}"><title>${esc(r.name)} ${k}: ${(val * 100).toFixed(1)}%</title></rect>`;
    });
    bars += `<text x="${(padL + idx * grpW + grpW / 2).toFixed(1)}" y="${H - 22}" text-anchor="middle" font-size="11" fill="#334155">${esc(r.name.replace("_", " "))}</text>`;
  });

  const grid = [0, 0.25, 0.5, 0.75, 1.0]
    .map((g) => {
      const y = padT + chartH - g * chartH;
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0"/><text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${Math.round(g * 100)}%</text>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:640px;height:auto">
      ${grid}${bars}
      <g font-size="11" fill="#334155">
        <rect x="${padL}" y="6" width="10" height="10" fill="#1d4ed8"/><text x="${padL + 14}" y="15">Precision</text>
        <rect x="${padL + 82}" y="6" width="10" height="10" fill="#16a34a"/><text x="${padL + 96}" y="15">Recall</text>
        <rect x="${padL + 152}" y="6" width="10" height="10" fill="#ea580c"/><text x="${padL + 166}" y="15">F1-Score</text>
      </g>
    </svg>`;
}

function renderLiveViolationSvg(container, counts, camRows) {
  const entries = Object.entries(counts);
  if (!entries.length) {
    container.innerHTML = `<p class="muted-sm">Belum ada pelanggaran live tercatat di sesi ini. Buka Live CCTV atau unggah video untuk menambah data grafik.</p>`;
    return;
  }
  const W = 560, H = 250, padL = 135, padR = 45, padT = 18, padB = 20;
  const maxC = Math.max(1, ...entries.map(([, v]) => v));
  const rowH = Math.min(34, (H - padT - padB) / entries.length);
  const bars = entries
    .map(([cls, v], i) => {
      const bw = ((v / maxC) * (W - padL - padR));
      const y = padT + i * (rowH + 6);
      return `
        <text x="${padL - 8}" y="${y + 18}" text-anchor="end" font-size="12" fill="#0f172a">${esc(cls)}</text>
        <rect x="${padL}" y="${y + 4}" width="${Math.max(4, bw).toFixed(1)}" height="${rowH - 8}" rx="4" fill="#dc2626"></rect>
        <text x="${padL + bw + 8}" y="${y + 18}" font-size="12" font-weight="700" fill="#0f172a">${v}</text>`;
    })
    .join("");
  container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:600px;height:auto">${bars}</svg>`;
}

function renderTrainingCurveSvg(container, logs) {
  if (!logs.length) { container.innerHTML = "<p class='muted-sm'>training_log.csv tidak ditemukan.</p>"; return; }
  const W = 560, H = 240, padL = 44, padR = 18, padT = 28, padB = 34;
  const cW = W - padL - padR, cH = H - padT - padB;
  const n = Math.max(1, logs.length - 1);
  const pt = (arrKey, maxY = 1) =>
    logs.map((d, i) => `${(padL + (i / n) * cW).toFixed(1)},${(padT + cH - (Math.min(d[arrKey], maxY) / maxY) * cH).toFixed(1)}`).join(" ");

  const xLabels = logs
    .map((d, i) => `<text x="${(padL + (i / n) * cW).toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#475569">Epoch ${d.epoch}</text>`)
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:600px;height:auto">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + cH}" stroke="#cbd5e1"/>
      <line x1="${padL}" y1="${padT + cH}" x2="${W - padR}" y2="${padT + cH}" stroke="#cbd5e1"/>
      <polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="${pt("accuracy", 1)}"/>
      <polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="${pt("val_accuracy", 1)}"/>
      <polyline fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4" points="${pt("val_loss", 2)}"/>
      ${xLabels}
      <g font-size="11" fill="#334155">
        <rect x="${padL}" y="6" width="12" height="4" fill="#1d4ed8"/><text x="${padL + 16}" y="12">Train Acc</text>
        <rect x="${padL + 84}" y="6" width="12" height="4" fill="#16a34a"/><text x="${padL + 100}" y="12">Val Acc</text>
        <rect x="${padL + 164}" y="6" width="12" height="4" fill="#dc2626"/><text x="${padL + 180}" y="12">Val Loss (/2)</text>
      </g>
    </svg>`;
}

function renderAnalyticsTable() {
  const wrap = document.getElementById("analyticsTableWrap");
  if (!state.analytics) return;
  if (state.analyticsTab === "live") {
    const rows = state.analytics.recent_events || [];
    wrap.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Waktu</th><th>Kamera</th><th>Sumber</th><th>Prediksi</th><th>Confidence</th><th>Latency</th></tr></thead>
        <tbody>
          ${rows.map((r) => `
            <tr>
              <td class="mono">${esc(r.time)}</td>
              <td><strong>${esc(r.camera_code)}</strong> ${esc(r.camera_name)}</td>
              <td class="mono">${esc(r.clip_name)}</td>
              <td>${statusBadgeHtml(r)}</td>
              <td class="mono">${fmtPct(r.confidence)}</td>
              <td class="mono">${r.latency_ms} ms</td>
            </tr>`).join("")}
        </tbody>
      </table>`;
  } else {
    const rows = state.analytics.test_predictions || [];
    wrap.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Video Uji</th><th>Label Asli</th><th>Prediksi Model</th><th>Confidence</th><th>Status</th></tr></thead>
        <tbody>
          ${rows.map((r) => `
            <tr>
              <td class="mono">${esc(r.filename)}</td>
              <td class="mono">${esc(r.actual_label)}</td>
              <td class="mono">${esc(r.predicted_label)}</td>
              <td class="mono">${fmtPct(r.confidence)}</td>
              <td>${r.correct ? '<span class="badge badge-success">Benar</span>' : '<span class="badge badge-danger">Salah</span>'}</td>
            </tr>`).join("")}
        </tbody>
      </table>`;
  }
}

// ---------- PEMBELAJARAN INTERAKTIF CNN ----------
function initKernelEditor(presetKey) {
  const mat = KERNEL_PRESETS[presetKey] || KERNEL_PRESETS.sobel_x;
  const wrap = document.getElementById("kernelInputs");
  wrap.innerHTML = mat
    .flatMap((row, r) =>
      row.map((val, c) => `<input type="number" step="0.1" class="kernel-input" data-kr="${r}" data-kc="${c}" value="${val}" aria-label="Kernel baris ${r + 1} kolom ${c + 1}" />`)
    )
    .join("");
}

function readKernelMatrix() {
  const mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  document.querySelectorAll(".kernel-input").forEach((inp) => {
    mat[Number(inp.dataset.kr)][Number(inp.dataset.kc)] = Number(inp.value) || 0;
  });
  return mat;
}

async function runCnnExplorer() {
  const btn = document.getElementById("btnRunConvolve");
  btn.disabled = true;
  try {
    const samplePath = document.getElementById("cnnSampleSelect").value || "";
    const kernel = readKernelMatrix();
    const res = await fetch("/api/cnn-learn/convolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_path: samplePath, kernel }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Gagal memproses konvolusi");
    state.cnnData = data;
    renderCnnExplorer(data);
  } catch (err) {
    document.getElementById("cnnStageImages").innerHTML = `<p class="text-danger">${esc(err.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
}

function renderCnnExplorer(data) {
  document.getElementById("cnnStageImages").innerHTML = `
    <div class="stage-tile"><img src="${esc(data.input_rgb_b64)}" alt="Input frame RGB"/><div class="stage-tile-title">1. Input RGB (${esc(data.sample_label)})</div></div>
    <div class="stage-tile"><img src="${esc(data.conv_b64)}" alt="Hasil konvolusi 3x3"/><div class="stage-tile-title">2. Konvolusi 3×3</div></div>
    <div class="stage-tile"><img src="${esc(data.relu_b64)}" alt="Aktivasi ReLU"/><div class="stage-tile-title">3. ReLU (${data.stats.relu_active_pct}% aktif)</div></div>
    <div class="stage-tile"><img src="${esc(data.pool_b64)}" alt="Max Pooling 2x2"/><div class="stage-tile-title">4. MaxPool 28×28</div></div>`;

  renderPatchGrid();

  const stages = data.mobilenet_stages || [];
  document.getElementById("mobilenetStagesWrap").innerHTML = stages.length
    ? stages
        .map((st) => `
          <div class="mnet-stage-block">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>Stage: ${esc(st.stage.toUpperCase())}</strong>
              <span class="mono muted-sm">Output shape: ${esc(st.shape)}</span>
            </div>
            <div class="mnet-ch-grid">
              ${st.channels.map((ch) => `
                <div class="mnet-ch-card">
                  <img src="${esc(ch.img_b64)}" alt="Channel ${ch.channel}" />
                  <div class="mono muted-sm">Ch #${ch.channel}</div>
                </div>`).join("")}
            </div>
          </div>`)
        .join("")
    : `<p class="muted-sm">Model MobileNetV2 masih warmup, jalankan ulang konvolusi sebentar lagi untuk melihat peta fitur nyata.</p>`;
}

function renderPatchGrid() {
  if (!state.cnnData || !state.cnnData.patch_7x7) return;
  const patch = state.cnnData.patch_7x7;
  const [sr, sc] = state.selectedPatchCell;
  const grid = document.getElementById("pixelPatchGrid");

  grid.innerHTML = patch
    .flatMap((row, r) =>
      row.map((val, c) => {
        const isInterior = r >= 1 && r <= 5 && c >= 1 && c <= 5;
        const inWin = Math.abs(r - sr) <= 1 && Math.abs(c - sc) <= 1;
        const isCenter = r === sr && c === sc;
        const lum = Math.round(val);
        const txtCol = lum > 135 ? "#0f172a" : "#f8fafc";
        return `<button type="button" class="patch-cell ${isInterior ? "" : "edge-only"} ${inWin ? "in-window" : ""} ${isCenter ? "center-selected" : ""}" style="background:rgb(${lum},${lum},${lum});color:${txtCol}" ${isInterior ? `onclick="selectPatchCell(${r},${c})"` : "disabled"}>${lum}</button>`;
      })
    )
    .join("");

  const k = readKernelMatrix();
  let sum = 0;
  const terms = [];
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      const px = patch[sr + dr][sc + dc];
      const w = k[dr + 1][dc + 1];
      sum += px * w;
      terms.push(`(${px}×${w})`);
    }
  }
  const relu = Math.max(0, sum);
  document.getElementById("convMathBox").innerHTML = `
    <strong>Pusat Jendela: Baris ${sr + 1}, Kolom ${sc + 1}</strong>
    <div class="mono muted-sm mt-8" style="word-break:break-word;line-height:1.6;">
      ${terms.join(" + ")}
    </div>
    <div class="mt-12">
      <div>Hasil Mentah Konvolusi (z): <strong class="mono">${sum.toFixed(2)}</strong></div>
      <div>Setelah ReLU max(0, z): <strong class="mono text-success">${relu.toFixed(2)}</strong></div>
    </div>`;
}

window.selectPatchCell = function (r, c) {
  state.selectedPatchCell = [r, c];
  renderPatchGrid();
};

function renderQuiz() {
  const container = document.getElementById("cnnQuizContainer");
  container.innerHTML = CNN_QUIZ.map((item, qi) => `
    <div class="quiz-item">
      <strong>${qi + 1}. ${esc(item.q)}</strong>
      <div class="quiz-opts">
        ${item.opts.map((opt, oi) => `<button type="button" class="quiz-opt" data-qi="${qi}" data-oi="${oi}" onclick="answerQuiz(${qi},${oi})">${esc(opt)}</button>`).join("")}
      </div>
      <div class="muted-sm mt-8 hidden" id="quiz-exp-${qi}">${esc(item.exp)}</div>
    </div>`).join("");
}

window.answerQuiz = function (qi, oi) {
  state.quizAnswers[qi] = oi;
  const item = CNN_QUIZ[qi];
  document.querySelectorAll(`.quiz-opt[data-qi="${qi}"]`).forEach((btn) => {
    const idx = Number(btn.dataset.oi);
    btn.classList.remove("correct", "wrong");
    if (idx === item.ans) btn.classList.add("correct");
    else if (idx === oi) btn.classList.add("wrong");
  });
  document.getElementById(`quiz-exp-${qi}`).classList.remove("hidden");
  const score = Object.entries(state.quizAnswers).filter(([k, v]) => CNN_QUIZ[Number(k)].ans === v).length;
  document.getElementById("quizScoreBadge").textContent = `Skor: ${score} / ${CNN_QUIZ.length}`;
};

// ---------- INIT EVENTS ----------
document.addEventListener("DOMContentLoaded", () => {
  startClock();

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.jump));
  });

  document.getElementById("btnMapOsm").addEventListener("click", () => {
    state.mapMode = "osm";
    document.getElementById("btnMapOsm").classList.replace("btn-secondary", "btn-primary");
    document.getElementById("btnMapSvg").classList.replace("btn-primary", "btn-secondary");
    renderMap();
  });
  document.getElementById("btnMapSvg").addEventListener("click", () => {
    state.mapMode = "svg";
    document.getElementById("btnMapSvg").classList.replace("btn-secondary", "btn-primary");
    document.getElementById("btnMapOsm").classList.replace("btn-primary", "btn-secondary");
    renderMap();
  });
  document.getElementById("mapFilterSelect").addEventListener("change", renderMap);

  document.getElementById("liveCameraSelect").addEventListener("change", (e) => {
    startLiveStream(e.target.value);
  });

  document.getElementById("btnSendSpeaker").addEventListener("click", async () => {
    const inp = document.getElementById("speakerInput");
    const res = await fetch(`/api/cameras/${encodeURIComponent(state.activeCameraId)}/speaker`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: inp.value }),
    });
    if (res.ok) {
      inp.value = "";
      pollActiveCameraState();
      fetchOverview();
    }
  });

  document.getElementById("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInp = document.getElementById("videoFileInput");
    if (!fileInp.files.length) return alert("Pilih file video terlebih dahulu.");
    const fd = new FormData();
    fd.append("file", fileInp.files[0]);
    const box = document.getElementById("uploadResultBox");
    const btn = document.getElementById("btnPredictUpload");
    btn.disabled = true;
    box.innerHTML = "<p class='muted'>Menjalankan inferensi CNN-BiLSTM pada video unggahan...</p>";
    try {
      const res = await fetch("/api/predict-video", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Gagal prediksi");
      renderPredictionResult(box, data);
    } catch (err) {
      box.innerHTML = `<p class="text-danger">${esc(err.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("btnPredictSample").addEventListener("click", async () => {
    const samplePath = document.getElementById("sampleVideoSelect").value;
    if (!samplePath) return;
    const box = document.getElementById("uploadResultBox");
    const btn = document.getElementById("btnPredictSample");
    btn.disabled = true;
    box.innerHTML = "<p class='muted'>Menganalisis klip sampel...</p>";
    try {
      const res = await fetch("/api/predict-video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_path: samplePath }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Gagal prediksi");
      renderPredictionResult(box, data);
    } catch (err) {
      box.innerHTML = `<p class="text-danger">${esc(err.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("tabEventsLive").addEventListener("click", () => {
    state.analyticsTab = "live";
    document.getElementById("tabEventsLive").classList.add("active");
    document.getElementById("tabEventsTest").classList.remove("active");
    renderAnalyticsTable();
  });
  document.getElementById("tabEventsTest").addEventListener("click", () => {
    state.analyticsTab = "test";
    document.getElementById("tabEventsTest").classList.add("active");
    document.getElementById("tabEventsLive").classList.remove("active");
    renderAnalyticsTable();
  });

  document.getElementById("btnExportCsv").addEventListener("click", () => {
    if (!state.analytics || !state.analytics.recent_events.length) return alert("Belum ada log live.");
    const header = "time,camera_code,camera_name,clip_name,predicted_label,confidence,latency_ms\n";
    const rows = state.analytics.recent_events
      .map((r) => [r.time, r.camera_code, `"${r.camera_name}"`, r.clip_name, r.predicted_label, r.confidence, r.latency_ms].join(","))
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "atcs_live_detections.csv";
    a.click();
  });

  // CNN Learning controls
  document.querySelectorAll(".pipe-node").forEach((node) => {
    node.addEventListener("click", () => {
      document.querySelectorAll(".pipe-node").forEach((n) => n.classList.remove("active"));
      node.classList.add("active");
      document.getElementById("pipelineExplain").innerHTML = PIPELINE_INFO[node.dataset.step] || "";
    });
  });
  document.getElementById("pipelineExplain").innerHTML = PIPELINE_INFO.input;

  initKernelEditor("sobel_x");
  document.getElementById("kernelInputs").addEventListener("input", () => renderPatchGrid());
  document.getElementById("kernelPresetSelect").addEventListener("change", (e) => {
    initKernelEditor(e.target.value);
    renderPatchGrid();
  });
  document.getElementById("btnRunConvolve").addEventListener("click", runCnnExplorer);
  renderQuiz();

  const initialHash = (window.location.hash || "").replace("#", "");
  if (["beranda", "peta", "live", "grafik", "cnn"].includes(initialHash)) {
    switchPage(initialHash);
  }

  // Initial load & periodic telemetry refresh
  fetchHealth();
  fetchOverview();
  loadSamples();
  setInterval(fetchHealth, 4000);
  setInterval(() => {
    if (state.activePage === "live") {
      pollActiveCameraState();
      // Refresh periodic grid thumbnails except active stream
      document.querySelectorAll("[data-cam-snap]").forEach((img) => {
        if (img.dataset.camSnap !== state.activeCameraId) {
          img.src = `/api/cameras/${encodeURIComponent(img.dataset.camSnap)}/snapshot?t=${Date.now()}`;
        }
      });
    } else if (state.activePage === "beranda" || state.activePage === "peta") {
      fetchOverview();
    } else if (state.activePage === "grafik") {
      loadAnalytics();
    }
  }, 3000);
});
