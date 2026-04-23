import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.163.0/build/three.module.min.js';

// ── Snake / eel physics ───────────────────────────────────────────────────────
// 7 rigid segments connected by 6 revolute joints.
// Each segment: position (x,y), angle θ, velocities (vx,vy,ω).
// Water drag: F_drag = -C_lin * v,  τ_drag = -C_ang * ω
// Joint torques bend adjacent segments against drag.

const N_SEG   = 7;        // number of body segments
const N_JOINT = N_SEG-1;  // 6 joints
const SEG_LEN = 0.5;      // length of each segment (m)
const SEG_MASS= 0.15;     // kg per segment
const SEG_MOI = 0.012;    // moment of inertia per segment (kg·m²)
const C_LIN   = 0.8;      // linear drag coefficient
const C_ANG   = 0.04;     // angular drag coefficient
const C_LAT   = 4.0;      // lateral (side) drag — makes swimming work
const JOINT_K  = 80;      // joint spring stiffness (restores to target angle)
const JOINT_D  = 8;       // joint damping
const DT      = 0.016;    // physics timestep (s)
const MAX_STEPS = 500;    // steps per eval episode (~8 s)

// ── NN dims ───────────────────────────────────────────────────────────────────
// Inputs: sin/cos of 6 joint angles + normalised time phase = 13
// Hidden: 16
// Outputs: 6 joint target angles (mapped to [-1,1] rad)
const IN  = 13;
const HS  = 16;
const OUT = N_JOINT;
const NP  = IN*HS + HS + HS*OUT + OUT;

// ── Evolution params ──────────────────────────────────────────────────────────
const POP   = 60;
const GENS  = 120;
const MR    = 0.12;
const MS    = 0.35;
const ELITE = 4;

// ── Pre-allocated NN buffer ───────────────────────────────────────────────────
const _h = new Float32Array(HS);

function nnFwd(g, inp) {
  for (let j = 0; j < HS; j++) {
    let v = g[IN*HS + j];
    for (let i = 0; i < IN; i++) v += g[j*IN + i] * inp[i];
    _h[j] = Math.tanh(v);
  }
  const out = new Array(OUT);
  for (let k = 0; k < OUT; k++) {
    let o = g[IN*HS + HS + HS*OUT + k];
    for (let j = 0; j < HS; j++) o += g[IN*HS + HS + k*HS + j] * _h[j];
    out[k] = Math.tanh(o);  // target joint angle in [-1, 1] rad
  }
  return out;
}

// ── Snake state ───────────────────────────────────────────────────────────────
// State: Float32Array of N_SEG × 5 = [x, y, theta, vx, vy, omega] per segment
// plus joint angles derived from segment angles

function makeState() {
  // Segments laid out horizontally, head on the right
  const s = new Float32Array(N_SEG * 6);
  for (let i = 0; i < N_SEG; i++) {
    s[i*6 + 0] = (N_SEG - 1 - i) * SEG_LEN; // x: head rightmost
    s[i*6 + 1] = 0;   // y
    s[i*6 + 2] = 0;   // theta (pointing right = 0)
    s[i*6 + 3] = 0;   // vx
    s[i*6 + 4] = 0;   // vy
    s[i*6 + 5] = 0;   // omega
  }
  return s;
}

function cloneState(s) { return new Float32Array(s); }

// Get absolute angle of segment i
function segAngle(s, i) { return s[i*6 + 2]; }

// Joint angle = relative angle between adjacent segments
function jointAngle(s, i) {
  const a = segAngle(s, i);
  const b = segAngle(s, i+1);
  let d = b - a;
  while (d >  Math.PI) d -= 2*Math.PI;
  while (d < -Math.PI) d += 2*Math.PI;
  return d;
}

// Centre of mass x
function comX(s) {
  let x = 0;
  for (let i = 0; i < N_SEG; i++) x += s[i*6];
  return x / N_SEG;
}

// Segment tip/root positions
function segTip(s, i, out) {
  out[0] = s[i*6] + 0.5 * SEG_LEN * Math.cos(s[i*6+2]);
  out[1] = s[i*6+1] + 0.5 * SEG_LEN * Math.sin(s[i*6+2]);
}
function segRoot(s, i, out) {
  out[0] = s[i*6] - 0.5 * SEG_LEN * Math.cos(s[i*6+2]);
  out[1] = s[i*6+1] - 0.5 * SEG_LEN * Math.sin(s[i*6+2]);
}

const _tp = [0,0], _rt = [0,0];

// Physics step
function physStep(s, targets) {
  const ns = cloneState(s);

  // Compute joint torques from spring-damper toward target angles
  const tau = new Float32Array(N_JOINT);
  for (let j = 0; j < N_JOINT; j++) {
    const actual = jointAngle(s, j);
    const dangle = targets[j] - actual;
    const relOmega = s[(j+1)*6+5] - s[j*6+5];
    tau[j] = JOINT_K * dangle - JOINT_D * relOmega;
  }

  for (let i = 0; i < N_SEG; i++) {
    const x  = s[i*6];
    const y  = s[i*6+1];
    const th = s[i*6+2];
    const vx = s[i*6+3];
    const vy = s[i*6+4];
    const om = s[i*6+5];

    // Body-frame velocities
    const ct = Math.cos(th), st = Math.sin(th);
    const vlong = vx*ct + vy*st;   // along segment axis
    const vlat  = -vx*st + vy*ct;  // perpendicular

    // Drag: linear along axis + strong lateral (side)
    const flong = -C_LIN * vlong;
    const flat  = -C_LAT * vlat;

    // Convert back to world frame
    const fx = flong*ct - flat*st;
    const fy = flong*st + flat*ct;

    // Angular drag
    const tauDrag = -C_ANG * om;

    // Torques from joints
    let tauNet = tauDrag;
    if (i > 0)         tauNet +=  tau[i-1];  // torque from joint below (toward tail)
    if (i < N_SEG-1)   tauNet += -tau[i];    // torque from joint above (toward head)

    // Integrate
    const ax = fx / SEG_MASS;
    const ay = fy / SEG_MASS;
    const alpha = tauNet / SEG_MOI;

    ns[i*6+3] = vx + ax * DT;
    ns[i*6+4] = vy + ay * DT;
    ns[i*6+5] = om + alpha * DT;
    ns[i*6]   = x  + ns[i*6+3] * DT;
    ns[i*6+1] = y  + ns[i*6+4] * DT;
    ns[i*6+2] = th + ns[i*6+5] * DT;
  }

  // Enforce joint constraints (position correction)
  // Iterative: walk from head (i=0) toward tail
  for (let iter = 0; iter < 3; iter++) {
    for (let i = 0; i < N_SEG-1; i++) {
      // tip of segment i should touch root of segment i+1
      segTip(ns, i, _tp);
      segRoot(ns, i+1, _rt);
      const ex = _rt[0] - _tp[0];
      const ey = _rt[1] - _tp[1];
      // move each half-way
      ns[i*6]     += 0.5*ex;
      ns[i*6+1]   += 0.5*ey;
      ns[(i+1)*6]   -= 0.5*ex;
      ns[(i+1)*6+1] -= 0.5*ey;
    }
  }

  return ns;
}

// ── Fitness evaluation ────────────────────────────────────────────────────────
function evalFit(g) {
  let totalDist = 0;
  for (let tr = 0; tr < 3; tr++) {
    let s = makeState();
    // small random perturbation
    for (let i = 0; i < N_SEG; i++) {
      s[i*6+2] += (Math.random()-0.5)*0.1;
    }
    const x0 = comX(s);
    for (let step = 0; step < MAX_STEPS; step++) {
      const phase = (step / MAX_STEPS) * 2 * Math.PI;
      const inp = buildInput(s, phase);
      const targets = nnFwd(g, inp);
      s = physStep(s, targets);
    }
    const dx = comX(s) - x0;
    totalDist += dx;
  }
  return totalDist / (3 * MAX_STEPS * DT);  // avg speed in m/s
}

function buildInput(s, phase) {
  const inp = new Array(IN);
  for (let j = 0; j < N_JOINT; j++) {
    const a = jointAngle(s, j);
    inp[j*2]   = Math.sin(a);
    inp[j*2+1] = Math.cos(a);
  }
  inp[12] = Math.sin(phase);  // time phase for oscillation scaffold
  return inp;
}

// ── Genetic algorithm ─────────────────────────────────────────────────────────
function randGenome() {
  return Float32Array.from({length:NP}, ()=>(Math.random()-.5)*1.5);
}

function crossover(a, b) {
  const c = new Float32Array(NP);
  const pt = Math.floor(Math.random()*NP);
  for (let i = 0; i < NP; i++) c[i] = i < pt ? a[i] : b[i];
  return c;
}

function mutate(g) {
  const m = new Float32Array(g);
  for (let i = 0; i < NP; i++) {
    if (Math.random() < MR) m[i] += (Math.random()-.5)*2*MS;
  }
  return m;
}

// ── Three.js scene ────────────────────────────────────────────────────────────
const canvas  = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({canvas, antialias:true});
renderer.setSize(780, 520);
renderer.setClearColor(0x060d18);

const scene  = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x060d18, 0.08);

const camera = new THREE.PerspectiveCamera(55, 780/520, 0.1, 200);
camera.position.set(0, 3, 10);
camera.lookAt(0, 0, 0);

// Lighting
scene.add(new THREE.AmbientLight(0x223344, 2.0));
const dir = new THREE.DirectionalLight(0x88ccff, 1.5);
dir.position.set(5, 10, 5);
scene.add(dir);

// Water plane
const waterGeo  = new THREE.PlaneGeometry(60, 60);
const waterMat  = new THREE.MeshStandardMaterial({color:0x0a1628, roughness:0.9, metalness:0.1, transparent:true, opacity:0.6, side:THREE.DoubleSide});
const water = new THREE.Mesh(waterGeo, waterMat);
water.rotation.x = -Math.PI/2;
water.position.y = -0.25;
scene.add(water);

// Grid lines on water
const gridHelper = new THREE.GridHelper(60, 30, 0x1a3a5a, 0x1a3a5a);
gridHelper.position.y = -0.24;
scene.add(gridHelper);

// Segment meshes
const segGeo = new THREE.CylinderGeometry(0.12, 0.08, SEG_LEN, 8);
const segMeshes = [];
const headGeo = new THREE.SphereGeometry(0.15, 10, 8);

for (let i = 0; i < N_SEG; i++) {
  const t = i / (N_SEG-1);
  const color = new THREE.Color().setHSL(0.35 - t*0.25, 0.9, 0.45 + t*0.1);
  let mesh;
  if (i === 0) {
    mesh = new THREE.Mesh(headGeo, new THREE.MeshStandardMaterial({color, roughness:0.4, metalness:0.2}));
  } else {
    mesh = new THREE.Mesh(segGeo, new THREE.MeshStandardMaterial({color, roughness:0.5}));
  }
  scene.add(mesh);
  segMeshes.push(mesh);
}

// Joint torque arrow indicators
const arrowHelpers = [];
for (let j = 0; j < N_JOINT; j++) {
  const arr = new THREE.ArrowHelper(
    new THREE.Vector3(0,1,0),
    new THREE.Vector3(0,0,0),
    0.3, 0x4488ff, 0.1, 0.06
  );
  arr.visible = false;
  scene.add(arr);
  arrowHelpers.push(arr);
}

// Wake particle system (bubble trail)
const N_PARTICLES = 200;
const partGeo = new THREE.BufferGeometry();
const partPos = new Float32Array(N_PARTICLES * 3);
const partVel = new Float32Array(N_PARTICLES * 3);
const partLife = new Float32Array(N_PARTICLES);
partGeo.setAttribute('position', new THREE.BufferAttribute(partPos, 3));
const partMat = new THREE.PointsMaterial({color:0x4488bb, size:0.06, transparent:true, opacity:0.5});
const particles = new THREE.Points(partGeo, partMat);
scene.add(particles);

let partIdx = 0;

function spawnParticle(x, y) {
  const i = partIdx % N_PARTICLES;
  partPos[i*3]   = x + (Math.random()-0.5)*0.1;
  partPos[i*3+1] = -0.1 + Math.random()*0.15;
  partPos[i*3+2] = (Math.random()-0.5)*0.3;
  partVel[i*3]   = (Math.random()-0.5)*0.05;
  partVel[i*3+1] = Math.random()*0.02;
  partVel[i*3+2] = (Math.random()-0.5)*0.05;
  partLife[i] = 1.0;
  partIdx++;
}

function updateParticles() {
  for (let i = 0; i < N_PARTICLES; i++) {
    if (partLife[i] <= 0) continue;
    partLife[i] -= 0.015;
    partPos[i*3]   += partVel[i*3];
    partPos[i*3+1] += partVel[i*3+1];
    partPos[i*3+2] += partVel[i*3+2];
    if (partLife[i] <= 0) {
      partPos[i*3] = partPos[i*3+1] = partPos[i*3+2] = 9999;
    }
  }
  partGeo.attributes.position.needsUpdate = true;
}

// Camera tracking offset
let camTargetX = 0;

function updateScene(s, targets, showArrows) {
  const cx = comX(s);
  camTargetX += (cx - camTargetX) * 0.04;
  camera.position.x = camTargetX;
  camera.lookAt(camTargetX, 0, 0);
  water.position.x = camTargetX;
  gridHelper.position.x = camTargetX;

  for (let i = 0; i < N_SEG; i++) {
    const x  = s[i*6];
    const y  = s[i*6+1];
    const th = s[i*6+2];
    segMeshes[i].position.set(x, 0, y);  // use y as Z in 3D
    segMeshes[i].rotation.set(0, -th, 0);
  }

  // Torque arrows at joint positions
  if (showArrows && targets) {
    for (let j = 0; j < N_JOINT; j++) {
      segTip(s, j, _tp);
      const tval = targets[j];
      const arr = arrowHelpers[j];
      arr.visible = Math.abs(tval) > 0.05;
      if (arr.visible) {
        arr.position.set(_tp[0], 0.3, _tp[1]);
        const dir3 = new THREE.Vector3(tval > 0 ? 1 : -1, 0, 0);
        arr.setDirection(dir3.normalize());
        arr.setLength(Math.abs(tval)*0.4 + 0.1, 0.1, 0.06);
        arr.setColor(tval > 0 ? 0x3fb950 : 0xff4444);
      }
    }
  }

  // Spawn bubbles at tail
  if (Math.random() < 0.3) {
    spawnParticle(s[(N_SEG-1)*6], s[(N_SEG-1)*6+1]);
  }
  updateParticles();

  renderer.render(scene, camera);
}

// ── HUD canvas ────────────────────────────────────────────────────────────────
const hud   = document.getElementById('hud');
const hctx  = hud.getContext('2d');

function drawHUD(step, s, speed) {
  hctx.clearRect(0, 0, 780, 520);
  // speed readout
  const spd = (speed >= 0 ? '+' : '') + speed.toFixed(3) + ' m/s';
  hctx.font = '13px ui-monospace,monospace';
  hctx.fillStyle = speed > 0.1 ? '#3fb950' : '#ff8844';
  hctx.fillText('speed ' + spd, 12, 22);
  hctx.fillStyle = '#8b949e';
  hctx.fillText('step ' + step, 12, 38);
}

// ── Fitness chart ─────────────────────────────────────────────────────────────
const chart  = document.getElementById('chart');
const cctx   = chart.getContext('2d');
const fitHistory = [];
let fitMax = 0;

function drawChart() {
  cctx.clearRect(0, 0, 780, 120);
  cctx.fillStyle = '#0f1520';
  cctx.fillRect(0, 0, 780, 120);
  if (fitHistory.length < 2) return;
  const n = fitHistory.length;
  const pad = 10;
  const w = 780 - pad*2;
  const h = 120 - pad*2;
  const lo = 0;
  const hi = Math.max(fitMax, 0.01);
  cctx.strokeStyle = '#3fb950';
  cctx.lineWidth = 1.5;
  cctx.beginPath();
  fitHistory.forEach((v, i) => {
    const px = pad + (i/(n-1))*w;
    const py = pad + h - ((v - lo)/(hi - lo))*h;
    i === 0 ? cctx.moveTo(px, py) : cctx.lineTo(px, py);
  });
  cctx.stroke();
  cctx.fillStyle = '#8b949e';
  cctx.font = '11px ui-monospace,monospace';
  cctx.fillText('gen ' + fitHistory.length, pad, 120 - pad + 2);
  cctx.fillText(hi.toFixed(3) + ' m/s', 780 - pad - 60, pad + 8);
}

// ── UI wiring ─────────────────────────────────────────────────────────────────
const elGen     = document.getElementById('gen');
const elFit     = document.getElementById('fit');
const elFitBest = document.getElementById('fitBest');
const elSpd     = document.getElementById('spd');
const elMode    = document.getElementById('mode');
const btnEvo    = document.getElementById('btnEvo');
const btnPlay   = document.getElementById('btnPlay');
const btnStop   = document.getElementById('btnStop');

let bestGenome = null;
let stopFlag   = false;

function setMode(m) { elMode.textContent = m; }

function setButtons(evo, play, stop) {
  btnEvo.disabled  = !evo;
  btnPlay.disabled = !play;
  btnStop.disabled = !stop;
}

// ── Idle renderer ─────────────────────────────────────────────────────────────
let idleState = makeState();
let idleRunning = true;

async function startIdle() {
  while (idleRunning) {
    updateScene(idleState, null, false);
    await new Promise(r => requestAnimationFrame(r));
  }
}
startIdle();

// ── Evolution loop ────────────────────────────────────────────────────────────
btnEvo.addEventListener('click', async () => {
  stopFlag = false;
  idleRunning = false;
  setMode('Evolving…');
  setButtons(false, false, true);

  let pop = Array.from({length:POP}, randGenome);
  let allBest = -Infinity;
  let allBestGenome = null;
  fitHistory.length = 0;
  fitMax = 0;

  for (let gen = 0; gen < GENS && !stopFlag; gen++) {
    // Evaluate fitness
    const fits = pop.map(evalFit);
    const best = Math.max(...fits);
    const bestIdx = fits.indexOf(best);
    if (best > allBest) {
      allBest = best;
      allBestGenome = new Float32Array(pop[bestIdx]);
    }
    fitHistory.push(best);
    if (best > fitMax) fitMax = best;
    elGen.textContent     = gen + 1;
    elFit.textContent     = best.toFixed(4);
    elFitBest.textContent = allBest.toFixed(4);
    drawChart();

    // Show one frame of the best agent this gen during evolution
    {
      let s = makeState();
      const targets = nnFwd(pop[bestIdx], buildInput(s, 0));
      updateScene(s, targets, false);
    }

    // Breed next generation
    const ranked = fits.map((f,i)=>[f,i]).sort((a,b)=>b[0]-a[0]);
    const next = [];
    for (let e = 0; e < ELITE; e++) next.push(new Float32Array(pop[ranked[e][1]]));
    const topHalf = ranked.slice(0, Math.ceil(POP/2)).map(r=>pop[r[1]]);
    while (next.length < POP) {
      const p1 = topHalf[Math.floor(Math.random()*topHalf.length)];
      const p2 = topHalf[Math.floor(Math.random()*topHalf.length)];
      next.push(mutate(crossover(p1, p2)));
    }
    pop = next;

    await new Promise(r => setTimeout(r, 0)); // yield to UI
  }

  bestGenome = allBestGenome;
  setMode('Done');
  setButtons(true, !!bestGenome, false);
});

// ── Replay loop ───────────────────────────────────────────────────────────────
btnPlay.addEventListener('click', async () => {
  if (!bestGenome) return;
  stopFlag = false;
  idleRunning = false;
  setMode('Replay');
  setButtons(false, false, true);

  let s = makeState();
  let step = 0;
  let x0 = comX(s);

  while (!stopFlag) {
    const phase = (step % MAX_STEPS) / MAX_STEPS * 2 * Math.PI;
    const inp = buildInput(s, phase);
    const targets = nnFwd(bestGenome, inp);
    s = physStep(s, targets);
    step++;

    const speed = (comX(s) - x0) / (step * DT);
    elSpd.textContent = speed.toFixed(3) + ' m/s';
    updateScene(s, targets, true);
    drawHUD(step, s, speed);

    await new Promise(r => requestAnimationFrame(r));
  }

  setMode('Stopped');
  setButtons(true, !!bestGenome, false);
});

// ── Stop ──────────────────────────────────────────────────────────────────────
btnStop.addEventListener('click', () => {
  stopFlag = true;
  idleRunning = false;
  setMode('Stopped');
  setButtons(true, !!bestGenome, false);
});

// Initial render
renderer.render(scene, camera);
