import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgl";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const confSlider = document.getElementById("conf");
const confVal = document.getElementById("confv");

let model;
let running = true;
let minScore = parseFloat(confSlider.value);

// Keep canvas in sync with video element size
function fitCanvasToVideo() {
  const rect = video.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
}

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
  });
  video.srcObject = stream;

  return new Promise((resolve) => {
    video.onloadedmetadata = () => {
      video.play();
      // Wait a frame so layout is stable
      requestAnimationFrame(() => {
        fitCanvasToVideo();
        resolve();
      });
    };
  });
}

function drawDetections(predictions) {
  // Clear
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Video might be letterboxed; compute scale from video’s actual size to CSS size
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const cw = canvas.width;
  const ch = canvas.height;

  const scaleX = cw / vw;
  const scaleY = ch / vh;

  ctx.lineWidth = 2;
  ctx.font = "16px system-ui, -apple-system, Segoe UI, Roboto, Inter, Arial";
  ctx.textBaseline = "top";

  predictions.forEach((p) => {
    if (p.score < minScore) return;
    const [x, y, w, h] = p.bbox;
    const rx = x * scaleX;
    const ry = y * scaleY;
    const rw = w * scaleX;
    const rh = h * scaleY;

    // Box
    ctx.strokeStyle = "#2f80ed";
    ctx.fillStyle = "rgba(47,128,237,0.15)";
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.fillRect(rx, ry, rw, rh);

    // Label
    const label = `${p.class} ${(p.score * 100).toFixed(0)}%`;
    const padX = 6,
      padY = 4;
    const textW = ctx.measureText(label).width;
    const labelW = textW + padX * 2;
    const labelH = 20 + padY * 2;

    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(rx, Math.max(ry - labelH, 0), labelW, labelH);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, rx + padX, Math.max(ry - labelH, 0) + padY);
  });
}

async function predictLoop() {
  if (!running) return;

  // One prediction per animation frame is often enough; TF.js handles batching internally
  const preds = await model.detect(video, 20); // up to 20 objects
  drawDetections(preds);

  requestAnimationFrame(predictLoop);
}

async function main() {
  try {
    statusEl.textContent = "Starting camera…";
    await setupCamera();

    statusEl.textContent = "Initializing TensorFlow.js…";
    // Prefer WebGL if available
    await tf.setBackend("webgl").catch(() => tf.setBackend("cpu"));
    await tf.ready();

    statusEl.textContent = "Loading model (COCO-SSD)…";
    model = await cocoSsd.load({ base: "lite_mobilenet_v2" }); // fast & light

    statusEl.textContent = "Warming up…";
    // Warmup: run a tiny tensor to compile shaders
    tf.tidy(() => tf.zeros([1, 224, 224, 3]).add(1).dataSync());

    statusEl.textContent = "Detecting…";
    predictLoop();
  } catch (err) {
    console.error(err);
    statusEl.textContent = "Error: " + err.message;
  }
}

// UI events
window.addEventListener("resize", fitCanvasToVideo);
confSlider.addEventListener("input", (e) => {
  minScore = parseFloat(e.target.value);
  confVal.textContent = e.target.value;
});

main();
