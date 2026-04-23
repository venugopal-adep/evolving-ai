/**
 * 2D biped + neuroevolution demo (Planck.js).
 * Load the Planck UMD build *before* this file (see index.html). This avoids
 * `file://` + ES module restrictions that prevent the app from running when the
 * HTML file is opened directly.
 */
(function () {
  const pl = globalThis.planck;
  if (!pl) {
    function showLoadError() {
      const el = document.getElementById("mode");
      if (el) {
        el.textContent =
          "Error: Planck not loaded. Ensure planck.min.js is included before biped.js (see index.html) and cdn.jsdelivr.net is allowed.";
      }
    }
    if (document.body) showLoadError();
    else document.addEventListener("DOMContentLoaded", showLoadError, { once: true });
    return;
  }

  const Vec2 = pl.Vec2;

// --- Physics & sim -------------------------------------------------
const DT = 1 / 60;
// Slightly gentler gravity + solver iterations → less "explosive" joints, fewer face-plants.
const GRAVITY = Vec2(0, -12);
const VELOCITY_ITERS = 8;
const POSITION_ITERS = 3;
const MAX_STEPS = 1200;
const MOTOR_SCALE = 8.5;
const MAX_MOTOR_TORQUE = 50;
// Episode / replay: call it "fallen" when clearly collapsed (not a tight crouch).
const TORSO_MIN_Y = 0.27;
const MAX_TORSO_LEAN = 1.42;
// Survival bonus outweighs a short sprint-then-tumble, so evolution selects for sustained balance.
const SURVIVAL_WEIGHT = 2.5;
// Reward keeping the torso high (in units of m·steps; scaled small).
const HEIGHT_WEIGHT = 0.00035;
// PD balance assist on *hips* (rad/s), added to the policy — low-level "righting" like reflexes.
const BALANCE_KP = 4.2;
const BALANCE_KD = 0.45;
const BALANCE_MOTOR_MAX = 14;
const HIP_OUT_IDX = { L: 0, R: 2 };

// --- Network architecture (fixed for this demo) -------------------
const IN = 14;
const H = 18;
const OUT = 4;
const NUM_PARAMS = IN * H + H + H * OUT + OUT;

function tanh(x) {
  if (x > 9) return 1;
  if (x < -9) return -1;
  const e = Math.exp(2 * x);
  return (e - 1) / (e + 1);
}

/** @param {Float32Array} g genome */
function forward(g, inputs) {
  let o = 0;
  const hidden = new Float32Array(H);
  for (let i = 0; i < H; i++) {
    let s = g[o + IN * H + i];
    for (let j = 0; j < IN; j++) s += g[j * H + i] * inputs[j];
    hidden[i] = tanh(s);
  }
  o = IN * H + H;
  const out = new Float32Array(OUT);
  for (let i = 0; i < OUT; i++) {
    let s = g[o + H * OUT + i];
    for (let j = 0; j < H; j++) s += g[o + j * OUT + i] * hidden[j];
    out[i] = tanh(s);
  }
  return out;
}

function buildGenome() {
  const g = new Float32Array(NUM_PARAMS);
  for (let i = 0; i < NUM_PARAMS; i++) g[i] = (Math.random() * 2 - 1) * 0.5;
  return g;
}

/**
 * @param {pl.World} world
 * @param {number} side -1 = left, +1 = right
 */
function makeLeg(world, torso, sign) {
  const xHip = sign * 0.11;
  const tp = torso.getPosition();
  const hipW = Vec2(tp.x + xHip, tp.y - 0.25);

  const u = world.createBody({
    type: "dynamic",
    position: Vec2(hipW.x, hipW.y - 0.2),
    linearDamping: 0.04,
    angularDamping: 0.12,
    allowSleep: false,
  });
  u.createFixture(pl.Box(0.05, 0.2), { density: 1.05, friction: 0.4 });

  const kneeW = Vec2(hipW.x, hipW.y - 0.4);

  const l = world.createBody({
    type: "dynamic",
    position: Vec2(kneeW.x, kneeW.y - 0.17),
    linearDamping: 0.04,
    angularDamping: 0.1,
    allowSleep: false,
  });
  l.createFixture(pl.Box(0.045, 0.17), { density: 0.85, friction: 0.35 });

  const f = world.createBody({
    type: "dynamic",
    position: Vec2(kneeW.x, 0.1),
    linearDamping: 0.3,
    angularDamping: 0.18,
    allowSleep: false,
  });
  f.createFixture(pl.Box(0.12, 0.045), { density: 0.45, friction: 1.25 });
  f.setUserData({ side: sign > 0 ? "R" : "L" });

  const jH = world.createJoint(
    new pl.RevoluteJoint({
      bodyA: torso,
      bodyB: u,
      localAnchorA: pl.Vec2(xHip, -0.25),
      localAnchorB: pl.Vec2(0, 0.2),
      enableLimit: true,
      lowerAngle: -0.45,
      upperAngle: 0.85,
      enableMotor: true,
      maxMotorTorque: MAX_MOTOR_TORQUE,
      motorSpeed: 0,
      collideConnected: false,
    })
  );

  const jK = world.createJoint(
    new pl.RevoluteJoint({
      bodyA: u,
      bodyB: l,
      localAnchorA: pl.Vec2(0, -0.2),
      localAnchorB: pl.Vec2(0, 0.17),
      enableLimit: true,
      lowerAngle: 0.05,
      upperAngle: 1.5,
      enableMotor: true,
      maxMotorTorque: MAX_MOTOR_TORQUE,
      motorSpeed: 0,
      collideConnected: false,
    })
  );

  // Passive "ankle" damping: motor speed 0 with limited torque = resists wobble, helps plant feet.
  world.createJoint(
    new pl.RevoluteJoint({
      bodyA: l,
      bodyB: f,
      localAnchorA: pl.Vec2(0, -0.17),
      localAnchorB: pl.Vec2(0, 0.045),
      enableLimit: true,
      lowerAngle: -0.45,
      upperAngle: 0.45,
      enableMotor: true,
      maxMotorTorque: 7,
      motorSpeed: 0,
      collideConnected: false,
    })
  );

  return { u, l, f, jH, jK };
}

function createBipedWorld() {
  const world = new pl.World(GRAVITY);

  const ground = world.createBody();
  ground.createFixture(pl.Edge(Vec2(-80, 0), Vec2(80, 0)), { friction: 1.0 });

  const torso = world.createBody({
    type: "dynamic",
    position: Vec2(0, 1.05),
    linearDamping: 0.12,
    angularDamping: 0.22,
    allowSleep: false,
  });
  torso.createFixture(pl.Box(0.12, 0.25), { density: 1.0, friction: 0.35 });

  const left = makeLeg(world, torso, -1);
  const right = makeLeg(world, torso, 1);
  const joints = [left.jH, left.jK, right.jH, right.jK];
  // Ankle "motors" used with smaller torque: map outputs 0-3 to the four main motors only

  const contact = { L: false, R: false };
  const setFoot = (fix, on) => {
    const ud = fix.getBody().getUserData();
    if (ud && ud.side === "L") contact.L = on;
    if (ud && ud.side === "R") contact.R = on;
  };

  world.on("begin-contact", (c) => {
    const a = c.getFixtureA();
    const b = c.getFixtureB();
    const ga = a.getBody() === ground;
    const gb = b.getBody() === ground;
    if (ga) setFoot(b, true);
    if (gb) setFoot(a, true);
  });
  world.on("end-contact", (c) => {
    const a = c.getFixtureA();
    const b = c.getFixtureB();
    const ga = a.getBody() === ground;
    const gb = b.getBody() === ground;
    if (ga) setFoot(b, false);
    if (gb) setFoot(a, false);
  });

  return { world, torso, joints, getContact: () => contact };
}

function getState(torso, joints, getContact) {
  const t = torso.getAngle();
  const w = torso.getAngularVelocity();
  const v = torso.getLinearVelocity();
  const c = getContact();
  const inp = new Float32Array(IN);
  inp[0] = t;
  inp[1] = w * 0.2;
  inp[2] = v.x * 0.15;
  inp[3] = v.y * 0.1;
  for (let i = 0; i < 4; i++) {
    const j = joints[i];
    inp[4 + i] = j.getJointAngle() * 0.7;
  }
  for (let i = 0; i < 4; i++) {
    inp[8 + i] = joints[i].getJointSpeed() * 0.1;
  }
  inp[12] = c.L ? 1 : 0;
  inp[13] = c.R ? 1 : 0;
  return inp;
}

/** @param {pl.RevoluteJoint} joints */
/** @param {pl.RevoluteJoint} joints @param {pl.Body} torso */
function applyMotors(joints, out, torso) {
  const th = torso.getAngle();
  const wZ = torso.getAngularVelocity();
  const assist = Math.max(
    -BALANCE_MOTOR_MAX,
    Math.min(BALANCE_MOTOR_MAX, -(BALANCE_KP * th + BALANCE_KD * wZ))
  );
  for (let i = 0; i < 4; i++) {
    let sp = out[i] * MOTOR_SCALE;
    if (i === HIP_OUT_IDX.L || i === HIP_OUT_IDX.R) sp += assist;
    sp = Math.max(-15, Math.min(15, sp));
    joints[i].setMotorSpeed(sp);
    joints[i].enableMotor(true);
  }
}

function isFallen(torso) {
  const p = torso.getPosition();
  return p.y < TORSO_MIN_Y || Math.abs(torso.getAngle()) > MAX_TORSO_LEAN;
}

function runEpisode(genome) {
  const { world, torso, joints, getContact } = createBipedWorld();
  let x0 = torso.getPosition().x;
  let dist = 0;
  let penalty = 0;
  let heightScore = 0;
  let stepsLived = 0;
  for (let step = 0; step < MAX_STEPS; step++) {
    const inp = getState(torso, joints, getContact);
    const out = forward(genome, inp);
    applyMotors(joints, out, torso);

    world.step(DT, VELOCITY_ITERS, POSITION_ITERS);

    const p = torso.getPosition();
    const ang = Math.abs(torso.getAngle());
    penalty += ang * 0.0002;
    dist = p.x - x0;
    if (!isFallen(torso)) {
      heightScore += p.y * HEIGHT_WEIGHT;
    }
    if (isFallen(torso)) break;
    stepsLived++;
  }
  const survival = SURVIVAL_WEIGHT * (stepsLived / MAX_STEPS);
  return dist - penalty + survival + heightScore;
}

// --- Crossover + mutation -----------------------------------------
function crossover(a, b) {
  const c = new Float32Array(NUM_PARAMS);
  for (let i = 0; i < NUM_PARAMS; i++) c[i] = Math.random() < 0.5 ? a[i] : b[i];
  return c;
}

function mutate(g, rate, sigma) {
  const o = g.slice();
  for (let i = 0; i < NUM_PARAMS; i++) {
    if (Math.random() < rate) o[i] += (Math.random() * 2 - 1) * sigma;
  }
  return o;
}

// --- UI drawing ---------------------------------------------------
const PPM = 95;
const view = document.getElementById("view");
const vctx = view.getContext("2d");
const chart = document.getElementById("chart");
const cctx = chart.getContext("2d");

const el = {
  gen: document.getElementById("gen"),
  fit: document.getElementById("fit"),
  fitBest: document.getElementById("fitBest"),
  mode: document.getElementById("mode"),
  btnEvo: document.getElementById("btnEvo"),
  btnPlay: document.getElementById("btnPlay"),
  btnStop: document.getElementById("btnStop"),
};

let bestGenome = null;
let bestEver = -1e9;
let history = [];
let stopFlag = false;
let isReplaying = false;
let pendingImpulse = null;
let pushFlash = 0;

/** @param {number} [camX] world x at horizontal center of the canvas */
function worldToCanvas(x, y, camX) {
  const cx = camX == null ? 0 : camX;
  return {
    x: view.width * 0.5 + (x - cx) * PPM,
    y: view.height * 0.86 - y * PPM,
  };
}

function drawWorld(sim, camX) {
  const { world, torso } = sim;
  const cam = camX == null ? torso.getPosition().x : camX;
  vctx.clearRect(0, 0, view.width, view.height);
  const g0 = worldToCanvas(-30, 0, cam);
  const g1 = worldToCanvas(30, 0, cam);
  vctx.beginPath();
  vctx.moveTo(g0.x, g0.y);
  vctx.lineTo(g1.x, g1.y);
  vctx.strokeStyle = "#3d444d";
  vctx.lineWidth = 2;
  vctx.stroke();

  for (let b = world.getBodyList(); b; b = b.getNext()) {
    for (let f = b.getFixtureList(); f; f = f.getNext()) {
      const s = f.getShape();
      const t = s.getType();
      if (t === "edge") {
        const a = b.getWorldPoint(s.m_vertex1);
        const d = b.getWorldPoint(s.m_vertex2);
        const c1 = worldToCanvas(a.x, a.y, cam);
        const c2 = worldToCanvas(d.x, d.y, cam);
        vctx.beginPath();
        vctx.moveTo(c1.x, c1.y);
        vctx.lineTo(c2.x, c2.y);
        vctx.strokeStyle = "#5c6370";
        vctx.lineWidth = 3;
        vctx.stroke();
      } else if (t === "polygon") {
        // Planck 1.5 polygon shapes use m_count / m_vertices; getVertexCount may be absent.
        const n = typeof s.getVertexCount === "function" ? s.getVertexCount() : s.m_count;
        const getV = (i) => (typeof s.getVertex === "function" ? s.getVertex(i) : s.m_vertices[i]);
        vctx.beginPath();
        for (let i = 0; i < n; i++) {
          const w = b.getWorldPoint(getV(i));
          const c = worldToCanvas(w.x, w.y, cam);
          if (i === 0) vctx.moveTo(c.x, c.y);
          else vctx.lineTo(c.x, c.y);
        }
        vctx.closePath();
        const ud = b.getUserData();
        let fill = "#3d3d4a";
        if (b === torso) fill = "#5b8fb8";
        else if (ud && (ud.side === "L" || ud.side === "R")) fill = "#4a6a4a";
        vctx.fillStyle = fill;
        vctx.fill();
        vctx.strokeStyle = "rgba(0,0,0,0.3)";
        vctx.lineWidth = 1.5;
        vctx.stroke();
      }
    }
  }
}

function drawChart() {
  const w = chart.width;
  const h = chart.height;
  cctx.clearRect(0, 0, w, h);
  if (history.length < 2) return;
  const vals = history.map((x) => x);
  const lo = Math.min(...vals, 0);
  const hi = Math.max(...vals, 0.1);
  const pad = 8;
  cctx.beginPath();
  cctx.strokeStyle = "rgba(63, 185, 80, 0.9)";
  cctx.lineWidth = 1.5;
  for (let i = 0; i < history.length; i++) {
    const t = i / (history.length - 1);
    const x = pad + t * (w - 2 * pad);
    const y = h - pad - ((history[i] - lo) / (hi - lo + 1e-6)) * (h - 2 * pad);
    if (i === 0) cctx.moveTo(x, y);
    else cctx.lineTo(x, y);
  }
  cctx.stroke();
  cctx.fillStyle = "#8b949e";
  cctx.font = "11px sans-serif";
  cctx.fillText("Best fitness / generation", pad, 16);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function drawPushIndicator(torsoBody, camX) {
  if (pushFlash <= 0) return;
  const pos = torsoBody.getPosition();
  const c = worldToCanvas(pos.x, pos.y, camX);
  const alpha = pushFlash / 12;
  vctx.save();
  vctx.beginPath();
  vctx.arc(c.x, c.y, 28, 0, Math.PI * 2);
  vctx.strokeStyle = `rgba(255,165,0,${alpha})`;
  vctx.lineWidth = 3.5;
  vctx.stroke();
  vctx.restore();
  pushFlash--;
}

function drawReplayOverlay(step, totalSteps, dist, speed, lean) {
  const lines = [
    ["Step ",  `${step} / ${totalSteps}`],
    ["Time ",  `${(step * DT).toFixed(1)} s`],
    ["Dist ",  `${dist.toFixed(2)} m`],
    ["Speed",  `${speed.toFixed(2)} m/s`],
    ["Lean ",  `${(lean * 180 / Math.PI).toFixed(1)}°`],
  ];
  const pad = 10, lh = 19, bw = 172, bh = pad * 2 + lh * lines.length - 2;
  vctx.fillStyle = "rgba(13,16,22,0.72)";
  vctx.beginPath();
  vctx.roundRect(8, 8, bw, bh, 6);
  vctx.fill();
  vctx.font = "12px ui-monospace, Menlo, monospace";
  lines.forEach(([label, val], i) => {
    const y = 8 + pad + lh * i + 13;
    vctx.fillStyle = "#8b949e";
    vctx.fillText(label, 18, y);
    vctx.fillStyle = "#e6edf3";
    vctx.fillText(val, 72, y);
  });
}

async function runEvolution() {
  stopFlag = false;
  el.btnEvo.disabled = true;
  el.btnPlay.disabled = true;
  el.btnStop.disabled = false;
  el.mode.textContent = "Evolving";
  history = [];
  bestEver = -1e9;

  const POP = 28;
  const GENS = 40;
  let pop = Array.from({ length: POP }, () => buildGenome());

  try {
    for (let g = 0; g < GENS; g++) {
      if (stopFlag) break;
      const scores = pop.map((gen) => runEpisode(gen));
      const order = scores.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s);
      const bestI = order[0].i;
      const bestS = order[0].s;
      if (bestS > bestEver) {
        bestEver = bestS;
        bestGenome = new Float32Array(pop[bestI]);
      }
      history.push(bestS);
      el.gen.textContent = String(g + 1);
      el.fit.textContent = bestS.toFixed(3);
      el.fitBest.textContent = bestEver.toFixed(3);
      drawChart();
      const next = [];
      const ELITE = 2;
      for (let e = 0; e < ELITE; e++) next.push(new Float32Array(pop[order[e].i]));
      while (next.length < POP) {
        const a = order[1 + (Math.random() * (Math.floor(POP / 2)) | 0)].i;
        const b = order[1 + (Math.random() * (Math.floor(POP / 2)) | 0)].i;
        const child = mutate(crossover(pop[a], pop[b]), 0.12, 0.35);
        next.push(child);
      }
      pop = next;
      await sleep(0);
    }
    el.mode.textContent = "Idle";
    try {
      const snap = createBipedWorld();
      drawWorld(snap, snap.torso.getPosition().x);
    } catch (drawErr) {
      console.error(drawErr);
    }
  } catch (err) {
    console.error(err);
    el.mode.textContent = "Error (see devtools console): " + (err && err.message ? err.message : String(err));
  } finally {
    el.btnEvo.disabled = false;
    el.btnStop.disabled = true;
    el.btnPlay.disabled = !bestGenome;
  }
}

async function replayBest() {
  if (!bestGenome) return;
  stopFlag = false;
  el.btnPlay.disabled = true;
  el.btnEvo.disabled = true;
  el.btnStop.disabled = false;
  el.mode.textContent = "Replaying best — drag to push";
  isReplaying = true;
  view.style.cursor = "crosshair";

  const sim = createBipedWorld();
  const { world, torso, joints, getContact } = sim;
  const x0 = torso.getPosition().x;
  const totalSteps = MAX_STEPS * 3;
  let gracePeriod = 0;

  try {
    for (let step = 0; step < totalSteps; step++) {
      if (stopFlag) break;

      if (pendingImpulse) {
        torso.applyLinearImpulse(pendingImpulse, torso.getWorldCenter(), true);
        pendingImpulse = null;
        pushFlash = 12;
        gracePeriod = 25;
      }

      const inp = getState(torso, joints, getContact);
      const out = forward(bestGenome, inp);
      applyMotors(joints, out, torso);
      world.step(DT, VELOCITY_ITERS, POSITION_ITERS);

      const pos = torso.getPosition();
      const camX = pos.x;
      drawWorld({ world, torso }, camX);
      drawPushIndicator(torso, camX);
      drawReplayOverlay(step + 1, totalSteps, pos.x - x0, torso.getLinearVelocity().x, torso.getAngle());

      if (gracePeriod > 0) { gracePeriod--; }
      else if (isFallen(torso)) {
        for (let k = 0; k < 30; k++) {
          world.step(DT, VELOCITY_ITERS, POSITION_ITERS);
          const fp = torso.getPosition();
          drawWorld({ world, torso }, fp.x);
          drawReplayOverlay(step + 1, totalSteps, fp.x - x0, torso.getLinearVelocity().x, torso.getAngle());
          await sleep(2);
        }
        break;
      }

      await sleep(1);
    }
  } finally {
    isReplaying = false;
    view.style.cursor = "";
    pendingImpulse = null;
    el.mode.textContent = "Idle";
    el.btnPlay.disabled = false;
    el.btnEvo.disabled = false;
    el.btnStop.disabled = true;
  }
}

el.btnEvo.addEventListener("click", runEvolution);
el.btnPlay.addEventListener("click", replayBest);
el.btnStop.addEventListener("click", () => { stopFlag = true; });

view.addEventListener("mousemove", (e) => {
  if (!isReplaying || !(e.buttons & 1)) return;
  const PUSH_SCALE = 0.035;
  pendingImpulse = Vec2(e.movementX * PUSH_SCALE, -e.movementY * PUSH_SCALE);
});

  // Initial static frame
  {
    const sim = createBipedWorld();
    drawWorld(sim, sim.torso.getPosition().x);
  }
})();
