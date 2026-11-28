(() => {
  "use strict";

  const PREVIEW_MAX = 2048;
  const TILE = 2048;
  const MAX_PIXELS = 16_700_000;
  const MAX_SIDE = 8192;

  const DEFAULTS = Object.freeze({
    mixer: Object.freeze({
      rr: 100, rg: 0, rb: 0,
      gr: 0, gg: 100, gb: 0,
      br: 0, bg: 0, bb: 100,
    }),
    foliage: Object.freeze({
      amount: 0,
      threshold: 10,
      softness: 25,
      tintR: 255,
      tintG: 255,
      tintB: 255,
    }),
    sky: Object.freeze({ amount: 0 }),
    mono: Object.freeze({
      enabled: false,
      wr: 25,
      wg: 60,
      wb: 15,
    }),
    glow: Object.freeze({
      strength: 0,
      radius: 18,
      threshold: 70,
    }),
    tone: Object.freeze({
      brightness: 0,
      contrast: 0,
      black: 0,
      white: 100,
    }),
    grain: Object.freeze({
      amount: 0,
      size: 2,
      seed: 1,
    }),
  });

  const BUILTIN_PRESETS = {
    original: () => cloneParams(DEFAULTS),
    "bw-ir": () => ({
      ...cloneParams(DEFAULTS),
      mixer: { rr: 0, rg: 100, rb: 0, gr: 0, gg: 100, gb: 0, br: 0, bg: 100, bb: 0 },
      foliage: { amount: 85, threshold: 8, softness: 30, tintR: 255, tintG: 255, tintB: 255 },
      sky: { amount: 70 },
      mono: { enabled: true, wr: 20, wg: 70, wb: 10 },
      glow: { strength: 45, radius: 28, threshold: 62 },
      tone: { brightness: 6, contrast: 12, black: 4, white: 96 },
      grain: { amount: 18, size: 2, seed: 7 },
    }),
    gold: () => ({
      ...cloneParams(DEFAULTS),
      mixer: { rr: 0, rg: 0, rb: 100, gr: 0, gg: 100, gb: 0, br: 100, bg: 0, bb: 0 },
      foliage: { amount: 72, threshold: 6, softness: 28, tintR: 255, tintG: 196, tintB: 92 },
      sky: { amount: 35 },
      mono: { enabled: false, wr: 25, wg: 60, wb: 15 },
      glow: { strength: 28, radius: 22, threshold: 68 },
      tone: { brightness: 4, contrast: 10, black: 2, white: 98 },
      grain: { amount: 12, size: 2, seed: 3 },
    }),
    "red-foliage": () => ({
      ...cloneParams(DEFAULTS),
      mixer: { rr: 0, rg: 100, rb: 0, gr: 100, gg: 0, gb: 0, br: 0, bg: 0, bb: 100 },
      foliage: { amount: 80, threshold: 5, softness: 24, tintR: 255, tintG: 48, tintB: 48 },
      sky: { amount: 40 },
      mono: { enabled: false, wr: 25, wg: 60, wb: 15 },
      glow: { strength: 22, radius: 18, threshold: 72 },
      tone: { brightness: 2, contrast: 14, black: 3, white: 97 },
      grain: { amount: 10, size: 2, seed: 11 },
    }),
  };

  function cloneParams(src) {
    return {
      mixer: { ...src.mixer },
      foliage: { ...src.foliage },
      sky: { ...src.sky },
      mono: { ...src.mono },
      glow: { ...src.glow },
      tone: { ...src.tone },
      grain: { ...src.grain },
    };
  }

  function paramsEqual(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
  }

  // ——— Image processing (shared with worker via string) ———

  const PROCESS_SOURCE = `
function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

function mulberry32(a) {
  return function() {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    var t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

function hash2(x, y, seed) {
  var n = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function boxBlurChannel(src, w, h, radius, channel, stride) {
  if (radius <= 0) return src.slice();
  var tmp = new Float32Array(w * h);
  var out = new Float32Array(w * h);
  var i, x, y, sum, count, v, r = radius | 0;

  for (y = 0; y < h; y++) {
    sum = 0; count = 0;
    for (x = -r; x <= r; x++) {
      if (x >= 0 && x < w) { sum += src[(y * w + x) * stride + channel]; count++; }
    }
    for (x = 0; x < w; x++) {
      tmp[y * w + x] = sum / count;
      var remove = x - r;
      var add = x + r + 1;
      if (remove >= 0) { sum -= src[(y * w + remove) * stride + channel]; count--; }
      if (add < w) { sum += src[(y * w + add) * stride + channel]; count++; }
    }
  }

  for (x = 0; x < w; x++) {
    sum = 0; count = 0;
    for (y = -r; y <= r; y++) {
      if (y >= 0 && y < h) { sum += tmp[y * w + x]; count++; }
    }
    for (y = 0; y < h; y++) {
      out[y * w + x] = sum / count;
      var removeY = y - r;
      var addY = y + r + 1;
      if (removeY >= 0) { sum -= tmp[removeY * w + x]; count--; }
      if (addY < h) { sum += tmp[addY * w + x]; count++; }
    }
  }
  return out;
}

function processImageData(imageData, params, opts) {
  opts = opts || {};
  var data = imageData.data;
  var w = imageData.width;
  var h = imageData.height;
  var ox = opts.offsetX || 0;
  var oy = opts.offsetY || 0;
  var m = params.mixer;
  var f = params.foliage;
  var sky = params.sky;
  var mono = params.mono;
  var glow = params.glow;
  var tone = params.tone;
  var grain = params.grain;

  var rr = m.rr / 100, rg = m.rg / 100, rb = m.rb / 100;
  var gr = m.gr / 100, gg = m.gg / 100, gb = m.gb / 100;
  var br = m.br / 100, bg = m.bg / 100, bb = m.bb / 100;

  var fAmt = f.amount / 100;
  var fThr = f.threshold / 100 * 255;
  var fSoft = Math.max(1, f.softness) / 100 * 255;
  var tintR = f.tintR, tintG = f.tintG, tintB = f.tintB;

  var skyAmt = sky.amount / 100;

  var monoOn = !!mono.enabled;
  var wSum = Math.max(0.0001, mono.wr + mono.wg + mono.wb);
  var wr = mono.wr / wSum, wg = mono.wg / wSum, wb = mono.wb / wSum;

  var gStrength = glow.strength / 100;
  var gRadius = Math.max(0, glow.radius | 0);
  var gThr = glow.threshold / 100 * 255;

  var bright = tone.brightness / 100 * 255;
  var contrast = tone.contrast / 100;
  var black = tone.black / 100 * 255;
  var white = tone.white / 100 * 255;
  var toneRange = Math.max(1, white - black);
  var cFactor = Math.tan((contrast + 1) * Math.PI / 4);

  var grainAmt = grain.amount / 100 * 48;
  var grainSize = Math.max(1, grain.size | 0);
  var seed = grain.seed | 0;

  var n = w * h;
  var buf = new Float32Array(n * 4);
  var i, p, r, g, b, a, outR, outG, outB, mask, lum, t, nr, ng, nb, noise;

  for (i = 0; i < n; i++) {
    p = i * 4;
    r = data[p]; g = data[p + 1]; b = data[p + 2]; a = data[p + 3];

    outR = r * rr + g * rg + b * rb;
    outG = r * gr + g * gg + b * gb;
    outB = r * br + g * bg + b * bb;

    if (fAmt > 0) {
      // Detect foliage on the original pixel, so it still works after channel swaps or green-only mixes.
      var gDom = Math.min(g - r, g - b);
      mask = clamp((gDom - fThr) / fSoft, 0, 1) * fAmt;
      outR = outR + (tintR - outR) * mask;
      outG = outG + (tintG - outG) * mask;
      outB = outB + (tintB - outB) * mask;
    }

    if (skyAmt > 0) {
      // Detect sky on the original pixel too.
      var bDom = Math.min(b - r, b - g);
      mask = clamp(bDom / 64, 0, 1) * skyAmt;
      outR *= (1 - mask * 0.85);
      outG *= (1 - mask * 0.85);
      outB *= (1 - mask * 0.55);
    }

    if (monoOn) {
      lum = outR * wr + outG * wg + outB * wb;
      outR = outG = outB = lum;
    }

    buf[p] = outR; buf[p + 1] = outG; buf[p + 2] = outB; buf[p + 3] = a;
  }

  if (gStrength > 0 && gRadius > 0) {
    var hi = new Float32Array(n * 4);
    for (i = 0; i < n; i++) {
      p = i * 4;
      lum = 0.299 * buf[p] + 0.587 * buf[p + 1] + 0.114 * buf[p + 2];
      t = clamp((lum - gThr) / Math.max(1, 255 - gThr), 0, 1);
      hi[p] = buf[p] * t;
      hi[p + 1] = buf[p + 1] * t;
      hi[p + 2] = buf[p + 2] * t;
      hi[p + 3] = 0;
    }
    var blurR = boxBlurChannel(hi, w, h, gRadius, 0, 4);
    var blurG = boxBlurChannel(hi, w, h, gRadius, 1, 4);
    var blurB = boxBlurChannel(hi, w, h, gRadius, 2, 4);
    for (i = 0; i < n; i++) {
      p = i * 4;
      // screen blend
      nr = blurR[i] * gStrength;
      ng = blurG[i] * gStrength;
      nb = blurB[i] * gStrength;
      buf[p] = 255 - ((255 - buf[p]) * (255 - nr) / 255);
      buf[p + 1] = 255 - ((255 - buf[p + 1]) * (255 - ng) / 255);
      buf[p + 2] = 255 - ((255 - buf[p + 2]) * (255 - nb) / 255);
    }
  }

  for (i = 0; i < n; i++) {
    p = i * 4;
    outR = buf[p]; outG = buf[p + 1]; outB = buf[p + 2];

    outR = (outR - black) / toneRange * 255;
    outG = (outG - black) / toneRange * 255;
    outB = (outB - black) / toneRange * 255;

    outR = (outR - 127.5) * cFactor + 127.5 + bright;
    outG = (outG - 127.5) * cFactor + 127.5 + bright;
    outB = (outB - 127.5) * cFactor + 127.5 + bright;

    if (grainAmt > 0) {
      var gx = ((i % w) + ox) / grainSize | 0;
      var gy = (((i / w) | 0) + oy) / grainSize | 0;
      noise = (hash2(gx, gy, seed) - 0.5) * 2 * grainAmt;
      outR += noise; outG += noise; outB += noise;
    }

    data[p] = clamp(outR, 0, 255) | 0;
    data[p + 1] = clamp(outG, 0, 255) | 0;
    data[p + 2] = clamp(outB, 0, 255) | 0;
  }

  return imageData;
}
`;

  // Evaluate processing in main thread
  // eslint-disable-next-line no-new-func
  const processFns = new Function(PROCESS_SOURCE + "; return { processImageData, clamp };")();
  const processImageData = processFns.processImageData;

  // ——— DOM ———

  const els = {
    fileInput: document.getElementById("file-input"),
    btnOpen: document.getElementById("btn-open"),
    previewPane: document.getElementById("preview-pane"),
    dropHint: document.getElementById("drop-hint"),
    preview: document.getElementById("preview"),
    error: document.getElementById("error-msg"),
    presetSelect: document.getElementById("preset-select"),
    btnRandomise: document.getElementById("btn-randomise"),
    btnSavePreset: document.getElementById("btn-save-preset"),
    btnLoadPreset: document.getElementById("btn-load-preset"),
    presetInput: document.getElementById("preset-input"),
    btnUndo: document.getElementById("btn-undo"),
    btnRedo: document.getElementById("btn-redo"),
    btnCompare: document.getElementById("btn-compare"),
    foliageTint: document.getElementById("foliage-tint"),
    exportFormat: document.getElementById("export-format"),
    exportQuality: document.getElementById("export-quality"),
    qualityVal: document.getElementById("quality-val"),
    qualityWrap: document.getElementById("quality-wrap"),
    btnExport: document.getElementById("btn-export"),
    exportScale: document.getElementById("export-scale"),
    exportProgress: document.getElementById("export-progress"),
  };

  const state = {
    params: cloneParams(DEFAULTS),
    history: [],
    future: [],
    comparing: false,
    sourceBitmap: null,
    sourceCanvas: null,
    previewCanvas: null,
    previewCtx: null,
    fileName: "photo",
    sourceW: 0,
    sourceH: 0,
    previewW: 0,
    previewH: 0,
    previewDirty: true,
    raf: 0,
    worker: null,
    exporting: false,
  };

  // ——— Worker ———

  function createWorker() {
    const src = `
${PROCESS_SOURCE}
self.onmessage = function(e) {
  var msg = e.data;
  if (msg.type === "process") {
    var imageData = msg.imageData;
    processImageData(imageData, msg.params, msg.opts || {});
    self.postMessage({ type: "done", id: msg.id, imageData: imageData }, [imageData.data.buffer]);
  } else if (msg.type === "processBitmap" && typeof OffscreenCanvas !== "undefined") {
    var bmp = msg.bitmap;
    var canvas = new OffscreenCanvas(bmp.width, bmp.height);
    var ctx = canvas.getContext("2d");
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    var imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    processImageData(imageData, msg.params, msg.opts || {});
    ctx.putImageData(imageData, 0, 0);
    canvas.convertToBlob({ type: "image/png" }).then(function(blob) {
      return createImageBitmap(blob);
    }).then(function(outBmp) {
      self.postMessage({ type: "doneBitmap", id: msg.id, bitmap: outBmp, w: canvas.width, h: canvas.height }, [outBmp]);
    }).catch(function(err) {
      self.postMessage({ type: "error", id: msg.id, message: String(err) });
    });
  }
};
`;
    try {
      const blob = new Blob([src], { type: "application/javascript" });
      const url = URL.createObjectURL(blob);
      const worker = new Worker(url);
      URL.revokeObjectURL(url);
      return worker;
    } catch {
      return null;
    }
  }

  state.worker = createWorker();

  // ——— UI binding ———

  function getByPath(obj, path) {
    return path.split(".").reduce((o, k) => o[k], obj);
  }

  function setByPath(obj, path, value) {
    const parts = path.split(".");
    let cur = obj;
    for (let i = 0; i < parts.length - 1; i++) cur = cur[parts[i]];
    const key = parts[parts.length - 1];
    if (key === "enabled") cur[key] = !!value;
    else cur[key] = Number(value);
  }

  function formatVal(path, value) {
    if (path.startsWith("mixer.")) return `${value}%`;
    if (path === "mono.enabled") return value ? "on" : "off";
    return String(value);
  }

  function syncControlsFromParams() {
    document.querySelectorAll("[data-param]").forEach((input) => {
      const path = input.dataset.param;
      const value = getByPath(state.params, path);
      if (input.type === "checkbox") {
        input.checked = !!value;
      } else {
        input.value = value;
        const span = input.parentElement.querySelector(".val");
        if (span) span.textContent = formatVal(path, value);
      }
    });
    const f = state.params.foliage;
    els.foliageTint.value = rgbToHex(f.tintR, f.tintG, f.tintB);
  }

  function rgbToHex(r, g, b) {
    const h = (n) => Math.max(0, Math.min(255, n | 0)).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`;
  }

  function hexToRgb(hex) {
    const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    if (!m) return { r: 255, g: 255, b: 255 };
    return { r: parseInt(m[1], 16), g: parseInt(m[2], 16), b: parseInt(m[3], 16) };
  }

  function pushHistory() {
    const snap = cloneParams(state.params);
    if (state.history.length && paramsEqual(state.history[state.history.length - 1], snap)) return;
    state.history.push(snap);
    if (state.history.length > 80) state.history.shift();
    state.future = [];
    updateHistoryButtons();
  }

  function updateHistoryButtons() {
    els.btnUndo.disabled = state.history.length < 1;
    els.btnRedo.disabled = state.future.length < 1;
  }

  function undo() {
    if (!state.history.length) return;
    state.future.push(cloneParams(state.params));
    state.params = state.history.pop();
    syncControlsFromParams();
    updateHistoryButtons();
    schedulePreview();
  }

  function redo() {
    if (!state.future.length) return;
    state.history.push(cloneParams(state.params));
    state.params = state.future.pop();
    syncControlsFromParams();
    updateHistoryButtons();
    schedulePreview();
  }

  function applyPreset(name) {
    const factory = BUILTIN_PRESETS[name];
    if (!factory) return;
    pushHistory();
    state.params = factory();
    syncControlsFromParams();
    schedulePreview();
  }

  function resetSection(section) {
    pushHistory();
    state.params[section] = { ...DEFAULTS[section] };
    if (section === "grain") {
      state.params.grain.seed = (Math.random() * 1e9) | 0;
    }
    syncControlsFromParams();
    schedulePreview();
  }

  function swapChannels(pair) {
    pushHistory();
    const m = state.params.mixer;
    // Swap input columns of the 3×3 mixer (Affinity-style channel swap)
    if (pair === "rb") {
      [m.rr, m.rb] = [m.rb, m.rr];
      [m.gr, m.gb] = [m.gb, m.gr];
      [m.br, m.bb] = [m.bb, m.br];
    } else if (pair === "rg") {
      [m.rr, m.rg] = [m.rg, m.rr];
      [m.gr, m.gg] = [m.gg, m.gr];
      [m.br, m.bg] = [m.bg, m.br];
    } else if (pair === "gb") {
      [m.rg, m.rb] = [m.rb, m.rg];
      [m.gg, m.gb] = [m.gb, m.gg];
      [m.bg, m.bb] = [m.bb, m.bg];
    }
    syncControlsFromParams();
    schedulePreview();
  }

  function randomise() {
    pushHistory();
    const p = state.params;
    const rnd = (lo, hi) => lo + Math.random() * (hi - lo);
    const ri = (lo, hi) => (rnd(lo, hi) | 0);

    // Mild random IR-ish starting point
    const mode = Math.random();
    if (mode < 0.34) {
      Object.assign(p, BUILTIN_PRESETS["bw-ir"]());
    } else if (mode < 0.67) {
      Object.assign(p, BUILTIN_PRESETS.gold());
    } else {
      Object.assign(p, BUILTIN_PRESETS["red-foliage"]());
    }
    p.foliage.amount = ri(40, 95);
    p.foliage.threshold = ri(0, 20);
    p.foliage.softness = ri(15, 45);
    p.sky.amount = ri(20, 80);
    p.glow.strength = ri(10, 60);
    p.glow.radius = ri(10, 40);
    p.glow.threshold = ri(50, 85);
    p.tone.brightness = ri(-10, 20);
    p.tone.contrast = ri(-5, 30);
    p.tone.black = ri(0, 10);
    p.tone.white = ri(90, 100);
    p.grain.amount = ri(0, 35);
    p.grain.size = ri(1, 4);
    p.grain.seed = (Math.random() * 1e9) | 0;
    if (Math.random() < 0.4) {
      p.mono.enabled = true;
      p.mono.wr = ri(10, 40);
      p.mono.wg = ri(40, 80);
      p.mono.wb = ri(5, 30);
    }
    syncControlsFromParams();
    schedulePreview();
  }

  // ——— Image loading ———

  function showError(msg) {
    els.error.hidden = !msg;
    els.error.textContent = msg || "";
  }

  function isHeic(file) {
    const name = (file.name || "").toLowerCase();
    const type = (file.type || "").toLowerCase();
    return type.includes("heic") || type.includes("heif") || /\.heic$|\.heif$/.test(name);
  }

  async function decodeFile(file) {
    showError("");
    try {
      let bitmap;
      try {
        bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      } catch (err) {
        if (isHeic(file)) {
          throw new Error("This browser can’t open HEIC files – try Safari, or convert the photo to JPEG first.");
        }
        // Fallback without orientation option
        try {
          bitmap = await createImageBitmap(file);
        } catch {
          // Image element fallback
          bitmap = await loadViaImageElement(file);
        }
        void err;
      }

      if (state.sourceBitmap) state.sourceBitmap.close();
      state.sourceBitmap = bitmap;
      state.sourceW = bitmap.width;
      state.sourceH = bitmap.height;
      state.fileName = (file.name || "photo").replace(/\.[^.]+$/, "") || "photo";

      const src = document.createElement("canvas");
      src.width = bitmap.width;
      src.height = bitmap.height;
      src.getContext("2d", { willReadFrequently: true }).drawImage(bitmap, 0, 0);
      state.sourceCanvas = src;

      buildPreviewSource();
      els.dropHint.hidden = true;
      els.preview.hidden = false;
      els.btnExport.disabled = false;
      schedulePreview();
      fitPreviewCanvas();
    } catch (e) {
      showError(e.message || String(e));
    }
  }

  function loadViaImageElement(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = async () => {
        try {
          const bmp = await createImageBitmap(img);
          resolve(bmp);
        } catch (e) {
          reject(e);
        } finally {
          URL.revokeObjectURL(url);
        }
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        if (isHeic(file)) {
          reject(new Error("This browser can’t open HEIC files – try Safari, or convert the photo to JPEG first."));
        } else {
          reject(new Error("Couldn’t open that photo."));
        }
      };
      img.src = url;
    });
  }

  function buildPreviewSource() {
    const { sourceW: w, sourceH: h, sourceCanvas } = state;
    const long = Math.max(w, h);
    const scale = long > PREVIEW_MAX ? PREVIEW_MAX / long : 1;
    const pw = Math.max(1, Math.round(w * scale));
    const ph = Math.max(1, Math.round(h * scale));
    const c = document.createElement("canvas");
    c.width = pw;
    c.height = ph;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(sourceCanvas, 0, 0, pw, ph);
    state.previewCanvas = c;
    state.previewW = pw;
    state.previewH = ph;
  }

  function fitPreviewCanvas() {
    const pane = els.previewPane;
    const canvas = els.preview;
    if (!state.previewW) return;
    const maxW = pane.clientWidth || 1;
    const maxH = pane.clientHeight || 1;
    const scale = Math.min(maxW / state.previewW, maxH / state.previewH, 1);
    // Display size via CSS; internal buffer set during render
    canvas.style.width = `${Math.floor(state.previewW * scale)}px`;
    canvas.style.height = `${Math.floor(state.previewH * scale)}px`;
  }

  function schedulePreview() {
    state.previewDirty = true;
    if (state.raf) return;
    state.raf = requestAnimationFrame(() => {
      state.raf = 0;
      if (state.previewDirty) renderPreview();
    });
  }

  function renderPreview() {
    state.previewDirty = false;
    if (!state.previewCanvas) return;
    const w = state.previewW;
    const h = state.previewH;
    const canvas = els.preview;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (state.comparing) {
      ctx.drawImage(state.previewCanvas, 0, 0);
      return;
    }
    ctx.drawImage(state.previewCanvas, 0, 0);
    const imageData = ctx.getImageData(0, 0, w, h);
    processImageData(imageData, state.params, { offsetX: 0, offsetY: 0 });
    ctx.putImageData(imageData, 0, 0);
  }

  // ——— Export ———

  function computeExportSize(srcW, srcH) {
    let w = srcW;
    let h = srcH;
    const maxSide = /iPhone|iPad|iPod/i.test(navigator.userAgent) ? 4096 : MAX_SIDE;
    const scaleSide = Math.min(1, maxSide / Math.max(w, h));
    w = Math.max(1, Math.round(w * scaleSide));
    h = Math.max(1, Math.round(h * scaleSide));
    const pixels = w * h;
    if (pixels > MAX_PIXELS) {
      const s = Math.sqrt(MAX_PIXELS / pixels);
      w = Math.max(1, Math.floor(w * s));
      h = Math.max(1, Math.floor(h * s));
    }
    return { w, h, scaled: w !== srcW || h !== srcH };
  }

  function processTileSync(srcCanvas, sx, sy, tw, th, pad, params) {
    const x0 = Math.max(0, sx - pad);
    var y0 = Math.max(0, sy - pad);
    const x1 = Math.min(srcCanvas.width, sx + tw + pad);
    const y1 = Math.min(srcCanvas.height, sy + th + pad);
    const cw = x1 - x0;
    const ch = y1 - y0;
    const tile = document.createElement("canvas");
    tile.width = cw;
    tile.height = ch;
    const tctx = tile.getContext("2d", { willReadFrequently: true });
    tctx.drawImage(srcCanvas, x0, y0, cw, ch, 0, 0, cw, ch);
    const imageData = tctx.getImageData(0, 0, cw, ch);
    processImageData(imageData, params, { offsetX: x0, offsetY: y0 });
    tctx.putImageData(imageData, 0, 0);
    return {
      canvas: tile,
      dx: sx,
      dy: sy,
      sx: sx - x0,
      sy: sy - y0,
      tw,
      th,
    };
  }

  function processTileWithWorker(srcCanvas, sx, sy, tw, th, pad, params, id) {
    return new Promise((resolve, reject) => {
      if (!state.worker) {
        resolve(processTileSync(srcCanvas, sx, sy, tw, th, pad, params));
        return;
      }
      const x0 = Math.max(0, sx - pad);
      const y0 = Math.max(0, sy - pad);
      const x1 = Math.min(srcCanvas.width, sx + tw + pad);
      const y1 = Math.min(srcCanvas.height, sy + th + pad);
      const cw = x1 - x0;
      const ch = y1 - y0;
      const tile = document.createElement("canvas");
      tile.width = cw;
      tile.height = ch;
      const tctx = tile.getContext("2d", { willReadFrequently: true });
      tctx.drawImage(srcCanvas, x0, y0, cw, ch, 0, 0, cw, ch);

      const finish = (source) => {
        if (source !== tile) tctx.drawImage(source, 0, 0);
        resolve({
          canvas: tile,
          dx: sx,
          dy: sy,
          sx: sx - x0,
          sy: sy - y0,
          tw,
          th,
        });
      };

      const onMsg = (e) => {
        if (e.data.id !== id) return;
        state.worker.removeEventListener("message", onMsg);
        state.worker.removeEventListener("error", onErr);
        if (e.data.type === "error") {
          reject(new Error(e.data.message || "Worker failed"));
          return;
        }
        if (e.data.bitmap) {
          tctx.clearRect(0, 0, cw, ch);
          tctx.drawImage(e.data.bitmap, 0, 0);
          e.data.bitmap.close();
          finish(tile);
          return;
        }
        tctx.putImageData(e.data.imageData, 0, 0);
        finish(tile);
      };
      const onErr = (err) => {
        state.worker.removeEventListener("message", onMsg);
        state.worker.removeEventListener("error", onErr);
        reject(err);
      };
      state.worker.addEventListener("message", onMsg);
      state.worker.addEventListener("error", onErr);

      const useOffscreen = typeof OffscreenCanvas !== "undefined" && typeof createImageBitmap === "function";
      if (useOffscreen) {
        createImageBitmap(tile)
          .then((bmp) => {
            state.worker.postMessage(
              { type: "processBitmap", id, bitmap: bmp, params, opts: { offsetX: x0, offsetY: y0 } },
              [bmp]
            );
          })
          .catch(() => {
            const imageData = tctx.getImageData(0, 0, cw, ch);
            try {
              state.worker.postMessage(
                { type: "process", id, imageData, params, opts: { offsetX: x0, offsetY: y0 } },
                [imageData.data.buffer]
              );
            } catch {
              state.worker.removeEventListener("message", onMsg);
              state.worker.removeEventListener("error", onErr);
              finish(processTileSync(srcCanvas, sx, sy, tw, th, pad, params).canvas);
            }
          });
        return;
      }

      const imageData = tctx.getImageData(0, 0, cw, ch);
      try {
        state.worker.postMessage(
          { type: "process", id, imageData, params, opts: { offsetX: x0, offsetY: y0 } },
          [imageData.data.buffer]
        );
      } catch {
        state.worker.removeEventListener("message", onMsg);
        state.worker.removeEventListener("error", onErr);
        resolve(processTileSync(srcCanvas, sx, sy, tw, th, pad, params));
      }
    });
  }

  async function exportImage() {
    if (!state.sourceCanvas || state.exporting) return;
    state.exporting = true;
    els.btnExport.disabled = true;
    els.exportProgress.hidden = false;
    els.exportProgress.textContent = "Exporting…";
    els.exportScale.hidden = true;

    try {
      const srcW = state.sourceW;
      const srcH = state.sourceH;
      const { w, h, scaled } = computeExportSize(srcW, srcH);

      // Build full-res (or capped) source canvas
      let work = state.sourceCanvas;
      if (w !== srcW || h !== srcH) {
        work = document.createElement("canvas");
        work.width = w;
        work.height = h;
        work.getContext("2d").drawImage(state.sourceCanvas, 0, 0, w, h);
      }

      const out = document.createElement("canvas");
      out.width = w;
      out.height = h;
      const octx = out.getContext("2d");

      const pad = Math.max(0, state.params.glow.radius | 0);
      const tiles = [];
      for (let y = 0; y < h; y += TILE) {
        for (let x = 0; x < w; x += TILE) {
          tiles.push({ x, y, tw: Math.min(TILE, w - x), th: Math.min(TILE, h - y) });
        }
      }

      const params = cloneParams(state.params);
      for (let i = 0; i < tiles.length; i++) {
        const t = tiles[i];
        els.exportProgress.textContent = `Exporting… ${Math.round(((i + 1) / tiles.length) * 100)}%`;
        // Yield to UI
        await new Promise((r) => setTimeout(r, 0));
        let result;
        try {
          result = await processTileWithWorker(work, t.x, t.y, t.tw, t.th, pad, params, `t${i}`);
        } catch {
          result = processTileSync(work, t.x, t.y, t.tw, t.th, pad, params);
        }
        octx.drawImage(
          result.canvas,
          result.sx, result.sy, result.tw, result.th,
          result.dx, result.dy, result.tw, result.th
        );
      }

      const mime = els.exportFormat.value;
      const quality = Number(els.exportQuality.value) / 100;
      const ext = mime === "image/png" ? "png" : "jpg";
      const blob = await new Promise((resolve) => {
        if (mime === "image/png") out.toBlob(resolve, mime);
        else out.toBlob(resolve, mime, quality);
      });
      if (!blob) throw new Error("Export failed.");

      const a = document.createElement("a");
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = `${state.fileName}-wood.${ext}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);

      if (scaled) {
        els.exportScale.hidden = false;
        els.exportScale.textContent = `Saved at ${w} × ${h} px (original ${srcW} × ${srcH} px).`;
      }
      els.exportProgress.textContent = "Done.";
      setTimeout(() => {
        els.exportProgress.hidden = true;
      }, 1500);
    } catch (e) {
      showError(e.message || String(e));
      els.exportProgress.hidden = true;
    } finally {
      state.exporting = false;
      els.btnExport.disabled = !state.sourceCanvas;
    }
  }

  // ——— Events ———

  els.btnOpen.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (file) decodeFile(file);
    els.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((type) => {
    els.previewPane.addEventListener(type, (e) => {
      e.preventDefault();
      els.previewPane.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((type) => {
    els.previewPane.addEventListener(type, (e) => {
      e.preventDefault();
      els.previewPane.classList.remove("dragover");
    });
  });
  els.previewPane.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) decodeFile(file);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) decodeFile(file);
        break;
      }
    }
  });

  document.querySelectorAll("[data-param]").forEach((input) => {
    const onInput = () => {
      const path = input.dataset.param;
      const value = input.type === "checkbox" ? input.checked : Number(input.value);
      setByPath(state.params, path, value);
      const span = input.parentElement.querySelector(".val");
      if (span) span.textContent = formatVal(path, value);
      schedulePreview();
    };
    input.addEventListener("input", onInput);
    input.addEventListener("change", () => {
      pushHistory();
    });
  });

  // Debounced history on slider release is handled by change; also push once before first edit of a gesture
  let gesturePushed = false;
  document.querySelectorAll('input[type="range"][data-param]').forEach((input) => {
    input.addEventListener("pointerdown", () => {
      if (!gesturePushed) {
        pushHistory();
        gesturePushed = true;
      }
    });
    input.addEventListener("pointerup", () => { gesturePushed = false; });
    input.addEventListener("change", () => { gesturePushed = false; });
  });

  els.foliageTint.addEventListener("input", () => {
    const { r, g, b } = hexToRgb(els.foliageTint.value);
    state.params.foliage.tintR = r;
    state.params.foliage.tintG = g;
    state.params.foliage.tintB = b;
    schedulePreview();
  });
  els.foliageTint.addEventListener("change", () => pushHistory());

  document.querySelectorAll("[data-reset]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      resetSection(btn.dataset.reset);
    });
  });

  document.querySelectorAll("[data-swap]").forEach((btn) => {
    btn.addEventListener("click", () => swapChannels(btn.dataset.swap));
  });

  els.presetSelect.addEventListener("change", () => {
    applyPreset(els.presetSelect.value);
  });

  els.btnRandomise.addEventListener("click", randomise);
  els.btnUndo.addEventListener("click", undo);
  els.btnRedo.addEventListener("click", redo);

  function setComparing(on) {
    state.comparing = on;
    els.btnCompare.classList.toggle("active", on);
    schedulePreview();
  }
  els.btnCompare.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    setComparing(true);
  });
  els.btnCompare.addEventListener("pointerup", () => setComparing(false));
  els.btnCompare.addEventListener("pointerleave", () => setComparing(false));
  els.btnCompare.addEventListener("pointercancel", () => setComparing(false));

  window.addEventListener("keydown", (e) => {
    const meta = e.metaKey || e.ctrlKey;
    if (meta && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) redo();
      else undo();
      return;
    }
    if (e.key === "\\" && !e.repeat) {
      e.preventDefault();
      setComparing(true);
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.key === "\\") setComparing(false);
  });

  els.btnSavePreset.addEventListener("click", () => {
    const payload = {
      name: "wood-preset",
      version: 1,
      params: cloneParams(state.params),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    const url = URL.createObjectURL(blob);
    a.href = url;
    a.download = "wood-preset.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  });

  els.btnLoadPreset.addEventListener("click", () => els.presetInput.click());
  els.presetInput.addEventListener("change", async () => {
    const file = els.presetInput.files && els.presetInput.files[0];
    els.presetInput.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const json = JSON.parse(text);
      const params = json.params || json;
      pushHistory();
      state.params = {
        mixer: { ...DEFAULTS.mixer, ...params.mixer },
        foliage: { ...DEFAULTS.foliage, ...params.foliage },
        sky: { ...DEFAULTS.sky, ...params.sky },
        mono: { ...DEFAULTS.mono, ...params.mono },
        glow: { ...DEFAULTS.glow, ...params.glow },
        tone: { ...DEFAULTS.tone, ...params.tone },
        grain: { ...DEFAULTS.grain, ...params.grain },
      };
      syncControlsFromParams();
      schedulePreview();
    } catch {
      showError("Couldn’t load that preset JSON.");
    }
  });

  function updateQualityUI() {
    const jpeg = els.exportFormat.value === "image/jpeg";
    els.qualityWrap.style.visibility = jpeg ? "visible" : "hidden";
    els.qualityVal.textContent = els.exportQuality.value;
  }
  els.exportFormat.addEventListener("change", updateQualityUI);
  els.exportQuality.addEventListener("input", () => {
    els.qualityVal.textContent = els.exportQuality.value;
  });
  els.btnExport.addEventListener("click", exportImage);
  updateQualityUI();

  window.addEventListener("resize", () => {
    fitPreviewCanvas();
  });

  // Prevent summary toggle when clicking reset
  document.querySelectorAll("summary .reset").forEach((btn) => {
    btn.addEventListener("click", (e) => e.preventDefault());
  });

  syncControlsFromParams();
  updateHistoryButtons();
})();
