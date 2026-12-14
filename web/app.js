// Browser demo: rebuild the Keras PilotNet model in TF.js, load raw weights, replay frames.
const DEG = 25; // Udacity sim: steering 1.0 == 25 degrees
const FPS = 15;
const $ = (id) => document.getElementById(id);
const view = $("view").getContext("2d");
const chart = $("chart").getContext("2d");

let model, frames = [], imgs = [], i = 0, playing = false, timer = null;
const hist = []; // {p, h}
let parityN = 0, paritySum = 0, maeN = 0, maeSum = 0;

function buildModel() {
  const conv = (filters, k, s, extra = {}) => tf.layers.conv2d({ filters, kernelSize: k, strides: s, activation: "elu", ...extra });
  return tf.sequential({ layers: [
    conv(24, 5, 2, { inputShape: [66, 200, 3] }), conv(36, 5, 2), conv(48, 5, 2), conv(64, 3, 1), conv(64, 3, 1),
    tf.layers.flatten(),
    tf.layers.dense({ units: 100, activation: "elu" }), tf.layers.dense({ units: 50, activation: "elu" }),
    tf.layers.dense({ units: 10, activation: "elu" }), tf.layers.dense({ units: 1 }),
  ] });
}

async function loadModel() {
  const [manifest, buf] = await Promise.all([
    fetch("model/manifest.json").then((r) => r.json()),
    fetch("model/weights.bin").then((r) => r.arrayBuffer()),
  ]);
  const all = new Float32Array(buf);
  let off = 0;
  const tensors = manifest.layers.flatMap((l) => l.shapes.map((s) => {
    const n = s.reduce((a, b) => a * b, 1);
    const t = tf.tensor(all.subarray(off, off + n), s);
    off += n;
    return t;
  }));
  if (off !== all.length) throw new Error("weights.bin size does not match manifest");
  const m = buildModel();
  m.setWeights(tensors);
  return m;
}

// Same as train.py img_preprocess: crop 60:135 -> RGB2YUV -> GaussianBlur 3x3 -> resize 200x66 -> /255
function preprocess(src) {
  return tf.tidy(() => {
    let x = tf.browser.fromPixels(src).toFloat();
    if (x.shape[0] !== 160 || x.shape[1] !== 320) x = tf.image.resizeBilinear(x, [160, 320], false, true);
    x = x.slice([60, 0, 0], [75, 320, 3]);
    const [r, g, b] = tf.split(x, 3, 2);
    const y = r.mul(0.299).add(g.mul(0.587)).add(b.mul(0.114));
    x = tf.concat([y, b.sub(y).mul(0.492).add(128), r.sub(y).mul(0.877).add(128)], 2).round().clipByValue(0, 255);
    x = tf.mirrorPad(x.expandDims(0), [[0, 0], [1, 1], [1, 1], [0, 0]], "reflect"); // = cv2 BORDER_REFLECT_101
    const k = tf.tensor4d([1, 2, 1, 2, 4, 2, 1, 2, 1].map((v) => v / 16), [3, 3, 1, 1]).tile([1, 1, 3, 1]);
    x = tf.depthwiseConv2d(x, k, 1, "valid").round();
    return tf.image.resizeBilinear(x, [66, 200], false, true).div(255);
  });
}

// Sync reads on purpose: async data()/toPixels never resolve if the page first loads in a hidden tab.
const seen = $("seen").getContext("2d");
const seenImg = seen.createImageData(200, 66);
async function predict(src) {
  const x = preprocess(src);
  const y = model.predict(x);
  const v = y.dataSync()[0];
  const px = x.dataSync();
  for (let p = 0, q = 0; p < px.length; p += 3, q += 4) {
    seenImg.data[q] = px[p] * 255; seenImg.data[q + 1] = px[p + 1] * 255; seenImg.data[q + 2] = px[p + 2] * 255; seenImg.data[q + 3] = 255;
  }
  seen.putImageData(seenImg, 0, 0);
  tf.dispose([x, y]);
  return v;
}

// --- drawing ---------------------------------------------------------------
function drawPath(ctx, angle, color, width, dash) {
  const W = ctx.canvas.width, H = ctx.canvas.height;
  const x0 = W / 2, y0 = H, len = H * 0.42;
  const bend = angle * W * 0.9; // horizontal offset at the far end
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round"; ctx.setLineDash(dash || []);
  ctx.beginPath(); ctx.moveTo(x0, y0);
  ctx.quadraticCurveTo(x0, y0 - len * 0.6, x0 + bend, y0 - len);
  ctx.stroke(); ctx.restore();
}

function drawFrame(img, p, h) {
  const W = view.canvas.width, H = view.canvas.height;
  view.drawImage(img, 0, 0, W, H);
  if (h != null) drawPath(view, h, "rgba(255,201,60,.95)", 4, [10, 8]);
  drawPath(view, p, "rgba(90,211,234,.95)", 7);
}

function drawChart() {
  const c = chart, W = c.canvas.width, H = c.canvas.height, n = FPS * 10;
  c.clearRect(0, 0, W, H);
  c.strokeStyle = "#454a52"; c.lineWidth = 1;
  c.beginPath(); c.moveTo(0, H / 2); c.lineTo(W, H / 2); c.stroke();
  const ys = (v) => H / 2 - Math.max(-1, Math.min(1, v / 0.5)) * (H / 2 - 6); // +-0.5 (12.5 deg) full scale
  const data = hist.slice(-n);
  for (const [key, color] of [["h", "#ffc93c"], ["p", "#5ad3ea"]]) {
    c.strokeStyle = color; c.lineWidth = 3; c.beginPath();
    data.forEach((d, k) => { if (d[key] == null) return; const x = (k / (n - 1)) * W; k ? c.lineTo(x, ys(d[key])) : c.moveTo(x, ys(d[key])); });
    c.stroke();
  }
}

const fmt = (v) => (v == null ? "–" : `${v * DEG >= 0 ? "+" : ""}${(v * DEG).toFixed(1)}°`);

async function show(k) {
  i = k; $("scrub").value = k;
  const f = frames[k];
  const p = await predict(imgs[k]);
  drawFrame(imgs[k], p, f.human);
  $("pv").textContent = fmt(p); $("hv").textContent = fmt(f.human);
  hist.push({ p, h: f.human }); if (hist.length > 600) hist.shift();
  drawChart();
  paritySum += Math.abs(p - f.py); parityN++;
  maeSum += Math.abs(p - f.human); maeN++;
  $("stats").textContent = `So far the model is off from the human by ${(maeSum / maeN * DEG).toFixed(2)}° on average (${maeN} frames). ` +
    `This browser copy agrees with the original Keras model to within ${(paritySum / parityN * DEG).toFixed(3)}°.`;
  window.__parity = paritySum / parityN; // read by tests
}

function setPlaying(on) {
  playing = on;
  $("play").textContent = on ? "Pause" : "Play";
  clearTimeout(timer);
  if (on) {
    const tick = async () => {
      if (!playing) return;
      const t0 = performance.now();
      await show((i + 1) % frames.length);
      timer = setTimeout(tick, Math.max(0, 1000 / FPS - (performance.now() - t0)));
    };
    tick();
  }
}

const loadImg = (src) => new Promise((ok, err) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => err(new Error(`could not load ${src}`)); im.src = src; });
async function loadAll(srcs, batch = 16) {
  const out = [];
  for (let k = 0; k < srcs.length; k += batch) out.push(...await Promise.all(srcs.slice(k, k + batch).map(loadImg)));
  return out;
}

async function main() {
  try {
    model = await loadModel();
    const meta = await fetch("frames.json").then((r) => r.json());
    frames = meta.frames;
    $("status").textContent = `Loading ${frames.length} frames…`;
    imgs = await loadAll(frames.map((f) => `frames/${f.f}`));
    $("scrub").max = frames.length - 1;
    await show(0);
    $("status").textContent = "Ready. Drag the slider to step through frames.";
    setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
  } catch (e) {
    $("status").textContent = `The demo could not load (${e.message}). Reload the page to try again.`;
    console.error(e);
  }
}

$("play").onclick = () => setPlaying(!playing);
$("scrub").oninput = (e) => { setPlaying(false); show(+e.target.value); };
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  setPlaying(false);
  const url = URL.createObjectURL(file);
  const im = await loadImg(url);
  const p = await predict(im);
  drawFrame(im, p, null);
  $("pv").textContent = fmt(p); $("hv").textContent = "–";
  $("status").textContent = `Your image: the model would steer ${fmt(p)} (${p > 0 ? "right" : "left"}). It only learned the simulator's roads, so real photos are a stretch. Press Play to go back to the drive.`;
  URL.revokeObjectURL(url);
};

main();
