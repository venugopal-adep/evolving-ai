import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.163.0/build/three.module.min.js';

// ─── physics constants ────────────────────────────────────────────────────────
const G              = 9.81;
const M              = 0.5;
const I_INERTIA      = 0.004;
const L_ARM          = 0.15;
const DT             = 0.016;
const MAX_STEPS      = 800;
const HOVER_TARGET   = 3.0;
const FAIL_ANGLE     = 1.2;
const FAIL_HEIGHT_LO = 0.2;
const FAIL_HEIGHT_HI = 7.0;
const T_MAX          = M * G * 1.6;

// ─── neural network ───────────────────────────────────────────────────────────
const IN_DIM   = 6;
const H_SIZE   = 20;
const OUT_DIM  = 2;
const NUM_PARAMS = IN_DIM * H_SIZE + H_SIZE + H_SIZE * OUT_DIM + OUT_DIM;

const POP       = 30;
const GENS      = 60;
const MUT_RATE  = 0.12;
const MUT_SIGMA = 0.25;
const ELITE     = 3;

function makeGenome() {
  return Float32Array.from({ length: NUM_PARAMS }, () => (Math.random() - 0.5) * 1.2);
}

function forward(g, inp) {
  const h = new Float32Array(H_SIZE);
  const W1 = 0, b1 = IN_DIM * H_SIZE;
  const W2 = b1 + H_SIZE, b2 = W2 + H_SIZE * OUT_DIM;
  for (let j = 0; j < H_SIZE; j++) {
    let s = g[b1 + j];
    for (let i = 0; i < IN_DIM; i++) s += inp[i] * g[W1 + i * H_SIZE + j];
    h[j] = Math.tanh(s);
  }
  const out = new Float32Array(OUT_DIM);
  for (let k = 0; k < OUT_DIM; k++) {
    let s = g[b2 + k];
    for (let j = 0; j < H_SIZE; j++) s += h[j] * g[W2 + j * OUT_DIM + k];
    out[k] = 1 / (1 + Math.exp(-s));
  }
  return out;
}

function norm(s) {
  return [
    s[0] / 4,
    (s[1] - HOVER_TARGET) / 3,
    s[2] / 4,
    s[3] / 4,
    s[4] / FAIL_ANGLE,
    s[5] / 6,
  ];
}

// ─── physics ──────────────────────────────────────────────────────────────────
function physicsStep(s, TL, TR) {
  const [x, y, vx, vy, th, om] = s;
  const Tl    = TL * T_MAX, Tr = TR * T_MAX;
  const Ftot  = (Tl + Tr) * Math.cos(th);
  const Fh    = (Tl + Tr) * Math.sin(th);
  const ax    = -Fh / M;
  const ay    = Ftot / M - G;
  const alpha = (Tl - Tr) * L_ARM / I_INERTIA;
  return [
    x + vx * DT, y + vy * DT,
    vx + ax * DT, vy + ay * DT,
    th + om * DT, om + alpha * DT,
  ];
}

function failed(s) {
  return Math.abs(s[4]) > FAIL_ANGLE || s[1] < FAIL_HEIGHT_LO || s[1] > FAIL_HEIGHT_HI;
}

function runEpisode(genome) {
  let s = [
    (Math.random() - 0.5) * 1.0,
    HOVER_TARGET + (Math.random() - 0.5) * 1.0,
    (Math.random() - 0.5) * 0.5,
    (Math.random() - 0.5) * 0.5,
    (Math.random() - 0.5) * 0.5,
    (Math.random() - 0.5) * 0.3,
  ];
  let score = 0;
  for (let i = 0; i < MAX_STEPS; i++) {
    if (Math.random() < 0.0083) {
      s[4] += (Math.random() - 0.5) * 0.8;
      s[2] += (Math.random() - 0.5) * 2.0;
    }
    const [TL, TR] = forward(genome, norm(s));
    s = physicsStep(s, TL, TR);
    if (failed(s)) break;
    score += 1 - Math.abs(s[1] - HOVER_TARGET) * 0.25
               - Math.abs(s[0]) * 0.12
               - Math.abs(s[4]) * 0.3;
  }
  return score;
}

function mutate(genome) {
  const c = genome.slice();
  for (let i = 0; i < c.length; i++)
    if (Math.random() < MUT_RATE) c[i] += (Math.random() * 2 - 1) * MUT_SIGMA;
  return c;
}

function crossover(a, b) {
  const c = a.slice();
  for (let i = 0; i < c.length; i++) if (Math.random() < 0.5) c[i] = b[i];
  return c;
}

// ─── global state ─────────────────────────────────────────────────────────────
let population   = Array.from({ length: POP }, makeGenome);
let bestGenome   = null;
let bestFitEver  = -Infinity;
let genNumber    = 0;
let isReplaying  = false;
let stopFlag     = false;
let pendingKick  = null;

// ─── Three.js scene ───────────────────────────────────────────────────────────
const viewCanvas = document.getElementById("view");

const renderer = new THREE.WebGLRenderer({ canvas: viewCanvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(viewCanvas.width, viewCanvas.height, false);
renderer.setClearColor(0x080c14, 1);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene  = new THREE.Scene();
scene.fog    = new THREE.FogExp2(0x080c14, 0.022);

const camera = new THREE.PerspectiveCamera(68, viewCanvas.width / viewCanvas.height, 0.05, 100);
camera.position.set(0, 3.8, 5);
camera.lookAt(0, HOVER_TARGET, 0);

// ── lights ────────────────────────────────────────────────────────────────────
scene.add(new THREE.AmbientLight(0x223355, 4));

const sun = new THREE.DirectionalLight(0xffeedd, 3);
sun.position.set(6, 14, 6);
sun.castShadow = true;
sun.shadow.mapSize.width = 2048;
sun.shadow.mapSize.height = 2048;
sun.shadow.camera.near = 0.5;
sun.shadow.camera.far  = 50;
sun.shadow.camera.left = sun.shadow.camera.bottom = -12;
sun.shadow.camera.right = sun.shadow.camera.top   =  12;
scene.add(sun);

// neon blue rim from below
const fill = new THREE.PointLight(0x2266ff, 3, 12);
fill.position.set(0, 0.3, 0);
scene.add(fill);

// warm accent from above-front
const accent = new THREE.PointLight(0x44ffaa, 2, 10);
accent.position.set(0, HOVER_TARGET + 1.5, 2);
scene.add(accent);

// ── ground ────────────────────────────────────────────────────────────────────
const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(60, 60),
  new THREE.MeshLambertMaterial({ color: 0x141c28 })
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

const grid = new THREE.GridHelper(60, 60, 0x1e4d1e, 0x131c13);
scene.add(grid);

// ── hover-height marker ring ──────────────────────────────────────────────────
{
  const pts = [];
  for (let i = 0; i <= 80; i++) {
    const a = (i / 80) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * 12, HOVER_TARGET, Math.sin(a) * 12));
  }
  scene.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: 0x3fb950, transparent: true, opacity: 0.18 })
  ));
}

// ── drone model ───────────────────────────────────────────────────────────────
const droneGroup = new THREE.Group();
droneGroup.scale.set(3.5, 3.5, 3.5);  // visual scale-up — physics unchanged
scene.add(droneGroup);

// body box
const bodyMesh = new THREE.Mesh(
  new THREE.BoxGeometry(0.28, 0.07, 0.28),
  new THREE.MeshLambertMaterial({ color: 0xd0d8e4 })
);
bodyMesh.castShadow = true;
droneGroup.add(bodyMesh);

// camera dome on top
const dome = new THREE.Mesh(
  new THREE.SphereGeometry(0.055, 10, 8, 0, Math.PI * 2, 0, Math.PI / 2),
  new THREE.MeshLambertMaterial({ color: 0x111820 })
);
dome.position.y = 0.055;
droneGroup.add(dome);

// X-frame arms (two bars rotated ±45°)
const armMat = new THREE.MeshLambertMaterial({ color: 0x4a5568 });
const ARM_LEN = 0.56;
[Math.PI / 4, -Math.PI / 4].forEach(angle => {
  const arm = new THREE.Mesh(
    new THREE.BoxGeometry(ARM_LEN, 0.022, 0.022),
    armMat
  );
  arm.rotation.y = angle;
  arm.castShadow = true;
  droneGroup.add(arm);
});

// 4 motor + rotor assemblies
const HALF = (ARM_LEN / 2) * Math.SQRT1_2; // arm tip offset
const motorPositions = [
  [ HALF, 0,  HALF],  // front-left
  [-HALF, 0, -HALF],  // back-right
  [ HALF, 0, -HALF],  // front-right
  [-HALF, 0,  HALF],  // back-left
];
const ROTOR_COLORS = [0x3fb950, 0x3fb950, 0xff4444, 0xff4444];

const rotorDiscs = [];
motorPositions.forEach((pos, i) => {
  const g = new THREE.Group();
  g.position.set(...pos);

  // housing cylinder
  g.add(Object.assign(
    new THREE.Mesh(
      new THREE.CylinderGeometry(0.038, 0.038, 0.042, 10),
      new THREE.MeshLambertMaterial({ color: 0x252d3a })
    ),
    { castShadow: true }
  ));

  // rotor disc
  const disc = new THREE.Mesh(
    new THREE.CylinderGeometry(0.115, 0.115, 0.008, 18),
    new THREE.MeshLambertMaterial({
      color: ROTOR_COLORS[i],
      transparent: true,
      opacity: 0.65,
    })
  );
  disc.position.y = 0.028;
  g.add(disc);
  rotorDiscs.push(disc);

  // LED dot
  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.018, 6, 6),
    new THREE.MeshBasicMaterial({ color: ROTOR_COLORS[i] })
  );
  led.position.set(0.095, 0.03, 0);
  g.add(led);

  droneGroup.add(g);
});

// ── thrust arrow helpers ──────────────────────────────────────────────────────
const thrustArrows = motorPositions.map((pos, i) => {
  const arrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(...pos),
    0.3,
    ROTOR_COLORS[i],
    0.06,
    0.045
  );
  arrow.line.material.transparent = true;
  arrow.cone.material.transparent = true;
  droneGroup.add(arrow);
  return arrow;
});

// ── exhaust particle emitters (simple point sprites) ─────────────────────────
// Skip particles for now — keep it clean

// ─── HUD canvas (2D overlay) ──────────────────────────────────────────────────
const hud  = document.getElementById("hud");
const hctx = hud.getContext("2d");

function drawHUD(step, s, TL, TR, graceTick) {
  hctx.clearRect(0, 0, hud.width, hud.height);
  const lines = [
    ["Step",  `${step} / ${MAX_STEPS}`],
    ["Time",  `${(step * DT).toFixed(1)} s`],
    ["Drift", `${Math.abs(s[0]).toFixed(2)} m`],
    ["Alt",   `${s[1].toFixed(2)} m`],
    ["Tilt",  `${(s[4] * 180 / Math.PI).toFixed(1)}°`],
    ["T_L",   TL.toFixed(2)],
    ["T_R",   TR.toFixed(2)],
  ];
  const PX = 12, PY = 12, LH = 18, PD = 8;
  const w = 150, h = lines.length * LH + PD * 2;
  hctx.fillStyle = "rgba(8,12,20,0.75)";
  hctx.beginPath();
  hctx.roundRect(PX, PY, w, h, 6);
  hctx.fill();
  hctx.font = "12px ui-monospace, Menlo, monospace";
  lines.forEach(([label, val], i) => {
    const y = PY + PD + i * LH + 12;
    hctx.fillStyle = "#8b949e";
    hctx.fillText(label, PX + 8, y);
    hctx.fillStyle = "#3fb950";
    hctx.fillText(val, PX + 56, y);
  });
  if (graceTick > 0) {
    hctx.fillStyle = `rgba(255,165,0,${graceTick / 30})`;
    hctx.font = "bold 12px ui-sans-serif, system-ui, sans-serif";
    hctx.fillText("Recovering...", PX + 4, PY + h + 18);
  }
}

function clearHUD() { hctx.clearRect(0, 0, hud.width, hud.height); }

// ─── fitness chart ─────────────────────────────────────────────────────────────
const chartCanvas = document.getElementById("chart");
const cctx        = chartCanvas.getContext("2d");
const fitHistory  = [];

function drawChart() {
  const W = chartCanvas.width, CH = chartCanvas.height;
  cctx.clearRect(0, 0, W, CH);
  if (fitHistory.length < 2) return;
  const mn = Math.min(...fitHistory), mx = Math.max(...fitHistory);
  const range = mx - mn || 1;
  const toY = v => CH - 8 - ((v - mn) / range) * (CH - 16);
  const toX = i => (i / (fitHistory.length - 1)) * (W - 2) + 1;
  cctx.beginPath();
  cctx.strokeStyle = "#3fb950";
  cctx.lineWidth = 1.5;
  fitHistory.forEach((v, i) => i === 0 ? cctx.moveTo(toX(i), toY(v)) : cctx.lineTo(toX(i), toY(v)));
  cctx.stroke();
  cctx.fillStyle = "#8b949e";
  cctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  cctx.fillText(`min ${mn.toFixed(0)}`, 6, CH - 4);
  cctx.fillText(`max ${mx.toFixed(0)}`, W - 60, 14);
}

// ─── scene update per frame ───────────────────────────────────────────────────
let rotorAngle = 0;

function updateScene(s, TL, TR) {
  const [x, y, , , th] = s;

  droneGroup.position.set(x, y, 0);
  droneGroup.rotation.z = -th;

  // spin rotors — counter-rotate adjacent pairs
  rotorAngle += (TL + TR) * 0.18;
  rotorDiscs.forEach((disc, i) => {
    disc.rotation.y = rotorAngle * (i % 2 === 0 ? 1 : -1);
    disc.material.opacity = 0.25 + (i < 2 ? TL : TR) * 0.65;
  });

  // thrust arrows
  thrustArrows.forEach((arrow, i) => {
    const t = i < 2 ? TL : TR;
    arrow.setLength(Math.max(0.01, t * 0.55), 0.07, 0.05);
    arrow.line.material.opacity = t * 0.9;
    arrow.cone.material.opacity = t * 0.9;
  });

  // camera soft-follows drone — stays close, slightly behind and above
  const targetCamX = x * 0.3;
  const targetCamY = 3.5 + (y - HOVER_TARGET) * 0.3;
  camera.position.x += (targetCamX - camera.position.x) * 0.05;
  camera.position.y += (targetCamY - camera.position.y) * 0.05;
  camera.position.z = 5;
  camera.lookAt(x * 0.4, y * 0.6 + HOVER_TARGET * 0.4, 0);

  renderer.render(scene, camera);
}

// ─── idle animation (cinematic orbit + spinning rotors) ───────────────────────
let idleFrame = null;

function startIdleLoop() {
  function tick() {
    idleFrame = requestAnimationFrame(tick);
    const t = performance.now() / 1000;

    // gentle hover bob
    const bob = Math.sin(t * 0.8) * 0.06;
    droneGroup.position.set(0, HOVER_TARGET + bob, 0);
    droneGroup.rotation.z = Math.sin(t * 0.5) * 0.04;

    // cinematic slow orbit around the drone
    const orbitR = 4.5;
    camera.position.x = Math.sin(t * 0.22) * orbitR;
    camera.position.z = Math.cos(t * 0.22) * orbitR;
    camera.position.y = 3.5 + Math.sin(t * 0.15) * 0.4;
    camera.lookAt(0, HOVER_TARGET + bob, 0);

    rotorAngle += 0.07;
    rotorDiscs.forEach((disc, i) => {
      disc.rotation.y = rotorAngle * (i % 2 === 0 ? 1 : -1);
      disc.material.opacity = 0.55 + Math.sin(t * 3 + i) * 0.1;
    });
    thrustArrows.forEach(a => {
      a.setLength(0.22, 0.06, 0.05);
      a.line.material.opacity = 0.5;
      a.cone.material.opacity = 0.5;
    });

    // accent light pulses with rotor glow
    accent.intensity = 1.8 + Math.sin(t * 4) * 0.6;
    accent.position.set(
      Math.sin(t * 0.22) * 0.5,
      HOVER_TARGET + 1.5,
      Math.cos(t * 0.22) * 0.5
    );

    renderer.render(scene, camera);
  }
  tick();
}

function stopIdleLoop() {
  if (idleFrame !== null) { cancelAnimationFrame(idleFrame); idleFrame = null; }
}

startIdleLoop();

// ─── evolution ────────────────────────────────────────────────────────────────
async function runEvolution() {
  stopIdleLoop();
  setMode("Evolving");
  setButtons(true, false, true);

  for (let g = 0; g < GENS && !stopFlag; g++) {
    const scores = population.map(runEpisode);
    const order  = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
    const bestFit = order[0][0];

    if (bestFit > bestFitEver) {
      bestFitEver = bestFit;
      bestGenome  = population[order[0][1]].slice();
    }

    genNumber = g + 1;
    fitHistory.push(bestFit);
    document.getElementById("gen").textContent     = genNumber;
    document.getElementById("fit").textContent     = bestFit.toFixed(1);
    document.getElementById("fitBest").textContent = bestFitEver.toFixed(1);
    drawChart();

    const next = [];
    for (let e = 0; e < ELITE; e++) next.push(population[order[e][1]].slice());
    while (next.length < POP) {
      const p1 = population[order[Math.floor(Math.random() * ELITE * 2)][1]];
      const p2 = population[order[Math.floor(Math.random() * ELITE * 2)][1]];
      next.push(mutate(crossover(p1, p2)));
    }
    population = next;
    await new Promise(r => setTimeout(r, 0));
  }

  setMode(stopFlag ? "Stopped" : "Done");
  setButtons(false, bestGenome === null, false);
  stopFlag = false;
  startIdleLoop();
}

// ─── replay ───────────────────────────────────────────────────────────────────
const REPLAY_FAIL_ANGLE = 1.4;

async function replayBest() {
  if (!bestGenome) return;
  stopIdleLoop();
  isReplaying = true;
  setMode("Replaying");
  setButtons(false, false, true);
  viewCanvas.style.cursor = "crosshair";

  try {
    while (!stopFlag) {
      // restart episode from hover position each loop
      let s = [0, HOVER_TARGET, 0, 0, 0, 0];
      let graceTick = 0;
      let step = 0;

      while (!stopFlag) {
        if (pendingKick) {
          s[2] += pendingKick.vx;
          s[4] += pendingKick.angle;
          pendingKick = null;
          graceTick = 30;
        }
        if (graceTick > 0) graceTick--;

        const [TL, TR] = forward(bestGenome, norm(s));
        s = physicsStep(s, TL, TR);

        const tiltFail = Math.abs(s[4]) > REPLAY_FAIL_ANGLE;
        const hFail    = s[1] < FAIL_HEIGHT_LO || s[1] > FAIL_HEIGHT_HI;
        if ((tiltFail || hFail) && graceTick === 0) break; // restart episode

        updateScene(s, TL, TR);
        drawHUD(step, s, TL, TR, graceTick);
        step++;
        await new Promise(r => requestAnimationFrame(r));
      }
    }
  } finally {
    isReplaying = false;
    pendingKick = null;
    viewCanvas.style.cursor = "";
    clearHUD();
    setMode("Idle");
    setButtons(false, true, false);
    startIdleLoop();
  }
}

// ─── mouse push ───────────────────────────────────────────────────────────────
viewCanvas.addEventListener("mousemove", e => {
  if (!isReplaying || !(e.buttons & 1)) return;
  pendingKick = { vx: e.movementX * 0.045, angle: e.movementY * 0.009 };
});

// ─── UI ───────────────────────────────────────────────────────────────────────
function setMode(m) { document.getElementById("mode").textContent = m; }
function setButtons(evo, play, stop) {
  document.getElementById("btnEvo").disabled  = evo;
  document.getElementById("btnPlay").disabled = play;
  document.getElementById("btnStop").disabled = stop;
}

document.getElementById("btnEvo").addEventListener("click", () => {
  population  = Array.from({ length: POP }, makeGenome);
  bestGenome  = null;
  bestFitEver = -Infinity;
  genNumber   = 0;
  fitHistory.length = 0;
  stopFlag    = false;
  runEvolution();
});
document.getElementById("btnPlay").addEventListener("click", replayBest);
document.getElementById("btnStop").addEventListener("click", () => { stopFlag = true; });
