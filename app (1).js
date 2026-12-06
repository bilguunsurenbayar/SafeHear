// SafeHear app
// Every 0.25 s: take the last 1 s of sound, ask the model what it is,
// and show an alert if it is a knock, glass or alarm.

const RATE = 16000;        // the model expects 16,000 samples per second
const MIN_LOUDNESS = -40;  // ignore sounds quieter than this (dB), they can't be a real alert

const ALERTS = {
  knock: { text: 'Door knock', color: '#e09f3e', buzz: [150, 100, 150, 600, 150, 100, 150] },
  glass: { text: 'Glass breaking', color: '#2e86ab', buzz: [1200, 300, 1200] },
  alarm: { text: 'Alarm!', color: '#d1495b', buzz: [100, 60, 100, 60, 100, 60, 100, 60, 100, 60, 100] },
};

const classifier = new EdgeImpulseClassifier();
const sound = new Float32Array(RATE);   // the last 1 second of sound
let recent = [];                        // the last 3 results
let lastAlert = 0;
let torch = null;

// Phones record at 44,100 or 48,000 samples per second.
// Shrink to 16,000 by averaging small groups of samples.
let leftover = [];
function toModelRate(samples, phoneRate) {
  const all = leftover.concat(Array.from(samples));
  const step = phoneRate / RATE;
  const out = [];
  let pos = 0;
  while (pos + step <= all.length) {
    let sum = 0, n = 0;
    for (let i = Math.floor(pos); i < Math.floor(pos + step); i++) { sum += all[i]; n++; }
    out.push(sum / Math.max(n, 1));
    pos += step;
  }
  leftover = all.slice(Math.floor(pos));
  return out;
}

// Keep the newest samples at the end of the 1 second buffer
function addSound(samples) {
  sound.copyWithin(0, samples.length);
  sound.set(samples, RATE - samples.length);
}

async function start() {
  await classifier.init();

  // Turn off the phone's noise filter, it can remove alarm beeps
  const mic = await navigator.mediaDevices.getUserMedia({
    audio: { noiseSuppression: false, echoCancellation: false, autoGainControl: false },
  });
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.resume();  // iPhone starts audio paused
  const source = ctx.createMediaStreamSource(mic);
  const recorder = ctx.createScriptProcessor(4096, 1, 1);
  recorder.onaudioprocess = (e) => addSound(toModelRate(e.inputBuffer.getChannelData(0), ctx.sampleRate));
  source.connect(recorder);
  recorder.connect(ctx.destination);

  // Keep the screen on while listening
  try { await navigator.wakeLock.request('screen'); } catch (e) { /* not supported */ }

  // The torch is part of the camera, only Android Chrome allows this (not iPhone)
  try {
    const cam = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    const track = cam.getVideoTracks()[0];
    if (track.getCapabilities().torch) torch = track;
  } catch (e) { /* no torch, that's fine */ }

  // Run check() 4 times a second, and show any error on screen instead of failing silently
  setInterval(() => {
    try { check(); } catch (e) { setText('status', 'Error: ' + e.message); }
  }, 250);
  document.getElementById('status').textContent = 'Listening...';
  document.getElementById('start').hidden = true;
}

function check() {
  // How loud is the last second? (0 dB = maximum, -60 dB = very quiet)
  const loudness = 10 * Math.log10(sound.reduce((sum, x) => sum + x * x, 0) / RATE + 1e-10);
  setText('loudness', loudness.toFixed(0));

  // The model was trained on 16-bit numbers, so scale -1..1 up to -32768..32767
  const t0 = performance.now();
  const scores = classifier.classify(Array.from(sound, (x) => x * 32767));
  setText('time', (performance.now() - t0).toFixed(1));

  // Remember the last 3 results and show their average
  recent.push(scores);
  if (recent.length > 3) recent.shift();
  const avg = {};
  for (const label in scores) {
    avg[label] = recent.reduce((sum, r) => sum + r[label], 0) / recent.length;
  }
  drawBars(avg);

  // Only alert if ALL of these are true:
  //  - the sound is loud enough
  //  - the same label won the last 3 checks in a row
  //  - the average score is above the slider value
  //  - no alert in the last 5 seconds
  const best = Object.keys(avg).reduce((a, b) => (avg[a] > avg[b] ? a : b));
  const topOf = (r) => Object.keys(r).reduce((a, b) => (r[a] > r[b] ? a : b));
  const sameEachTime = recent.length === 3 && recent.every((r) => topOf(r) === best);
  const slider = document.getElementById('threshold');
  const threshold = slider ? slider.value / 100 : 0.75;
  const waitedLongEnough = Date.now() - lastAlert > 5000;
  const alertType = alertFor(best);

  // Show why an alert did or didn't happen (helps with testing)
  let reason = 'ready';
  if (!alertType) reason = 'not an alert sound';
  else if (loudness <= MIN_LOUDNESS) reason = 'too quiet';
  else if (!sameEachTime) reason = 'waiting for 3 in a row';
  else if (avg[best] < threshold) reason = 'below the slider value';
  else if (!waitedLongEnough) reason = 'just alerted';
  setText('reason', `Heard: ${best} ${Math.round(avg[best] * 100)}% (${reason})`);

  if (reason === 'ready') {
    lastAlert = Date.now();
    showAlert(alertType, avg[best]);
  }
}

// Write text into an element, if it exists on the page
function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

// Match the model's label to an alert, ignoring capitals and extra words
// (so "Knock", "door_knock" or "knock" all work)
function alertFor(label) {
  const l = label.toLowerCase();
  return Object.keys(ALERTS).find((key) => l.includes(key));
}

function drawBars(scores) {
  document.getElementById('bars').innerHTML = Object.keys(scores).map((label) =>
    `<div class="bar"><span>${label}</span><div style="width:${scores[label] * 200}px"></div>
     ${Math.round(scores[label] * 100)}%</div>`).join('');
}

async function showAlert(label, confidence) {
  const a = ALERTS[label];
  const box = document.getElementById('alert');
  document.getElementById('alert-text').textContent = `${a.text} (${Math.round(confidence * 100)}%)`;
  box.style.background = a.color;
  box.className = 'flash';
  box.hidden = false;

  if (navigator.vibrate) navigator.vibrate(a.buzz);   // not on iPhone
  document.getElementById('log').insertAdjacentHTML('afterbegin',
    `<li>${new Date().toLocaleTimeString()} ${a.text}</li>`);

  // Blink the torch 5 times
  if (torch) {
    for (let i = 0; i < 10; i++) {
      await torch.applyConstraints({ advanced: [{ torch: i % 2 === 0 }] });
      await new Promise((r) => setTimeout(r, 250));
    }
  }
}

function closeAlert() {
  document.getElementById('alert').hidden = true;
  if (navigator.vibrate) navigator.vibrate(0);
}

document.getElementById('start').onclick = () =>
  start().catch((e) => {
    document.getElementById('status').textContent = 'Could not start: ' + e.message;
  });
