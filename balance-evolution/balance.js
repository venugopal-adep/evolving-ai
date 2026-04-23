(function () {
  // ── Physics constants ────────────────────────────────────────────────
  const M   = 1.0;    // cart mass (kg)
  const m   = 0.12;   // pole tip mass (kg)
  const L   = 1.1;    // pole half-length (m)
  const G   = 9.8;
  const DT  = 1 / 60;
  const FORCE_SCALE = 12;
  const TRACK_LIMIT = 2.6;   // cart fails beyond ±this (m)
  const FAIL_ANGLE  = 0.70;  // ~40° — larger so training covers recovery trajectories
  const MAX_STEPS   = 900;

  // ── Network: 4 → 20 → 1 ─────────────────────────────────────────────
  const IN = 4, H = 20, OUT = 1;
  const NUM_PARAMS = IN * H + H + H * OUT + OUT;

  function tanh(x) {
    if (x >  9) return  1;
    if (x < -9) return -1;
    const e = Math.exp(2 * x);
    return (e - 1) / (e + 1);
  }

  function forward(g, inp) {
    const hidden = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      let s = g[IN * H + i];                           // layer-1 bias
      for (let j = 0; j < IN; j++) s += g[j * H + i] * inp[j];
      hidden[i] = tanh(s);
    }
    let s = g[IN * H + H + H * OUT];                   // output bias
    for (let j = 0; j < H; j++) s += g[IN * H + H + j] * hidden[j];
    return tanh(s);
  }

  function buildGenome() {
    const g = new Float32Array(NUM_PARAMS);
    for (let i = 0; i < NUM_PARAMS; i++) g[i] = (Math.random() * 2 - 1) * 0.6;
    return g;
  }

  // Normalise state so all inputs land near [-1, 1]
  function norm([x, xd, th, thd]) {
    return new Float32Array([x / TRACK_LIMIT, xd * 0.2, th / FAIL_ANGLE, thd * 0.15]);
  }

  // Standard cart-pole equations of motion
  function physicsStep([x, xd, th, thd], F) {
    const costh = Math.cos(th), sinth = Math.sin(th);
    const total = M + m;
    const ml    = m * L;
    const denom = L * (4 / 3 - m * costh * costh / total);
    const th_acc = (G * sinth - costh * (F + ml * thd * thd * sinth) / total) / denom;
    const x_acc  = (F + ml * (thd * thd * sinth - th_acc * costh)) / total;
    return [x + xd * DT, xd + x_acc * DT, th + thd * DT, thd + th_acc * DT];
  }

  function failed(s, limit) {
    return Math.abs(s[0]) > TRACK_LIMIT || Math.abs(s[2]) > (limit ?? FAIL_ANGLE);
  }

  function runEpisode(genome) {
    // Start from diverse states — forces the network to learn recovery, not just maintenance
    let s = [
      (Math.random() - 0.5) * 1.2,   // cart position  ±0.6 m
      (Math.random() - 0.5) * 0.4,   // cart velocity  ±0.2 m/s
      (Math.random() - 0.5) * 0.5,   // pole angle     ±0.25 rad
      (Math.random() - 0.5) * 0.3,   // pole ang-vel   ±0.15 rad/s
    ];
    let score = 0;
    for (let i = 0; i < MAX_STEPS; i++) {
      // Random perturbation ~once per 120 steps — trains explicit recovery mid-episode
      if (Math.random() < 0.0083) {
        s = [s[0], s[1], s[2], s[3] + (Math.random() - 0.5) * 2.0];
      }
      const F = forward(genome, norm(s)) * FORCE_SCALE;
      s = physicsStep(s, F);
      if (failed(s)) break;
      score += 1 + Math.cos(s[2]) - Math.abs(s[0]) * 0.08;
    }
    return score;
  }

  // ── Evolution ────────────────────────────────────────────────────────
  function crossover(a, b) {
    const c = new Float32Array(NUM_PARAMS);
    for (let i = 0; i < NUM_PARAMS; i++) c[i] = Math.random() < 0.5 ? a[i] : b[i];
    return c;
  }

  function mutate(g) {
    const o = g.slice();
    for (let i = 0; i < NUM_PARAMS; i++)
      if (Math.random() < 0.12) o[i] += (Math.random() * 2 - 1) * 0.35;
    return o;
  }

  // ── Canvas / layout ──────────────────────────────────────────────────
  const canvas = document.getElementById("view");
  const ctx    = canvas.getContext("2d");
  const chart  = document.getElementById("chart");
  const cctx   = chart.getContext("2d");

  const SCALE   = 100;                             // pixels per metre
  const CART_W  = 80, CART_H = 26, WHEEL_R = 11;
  const POLE_W  = 10;
  const POLE_PX = L * 2 * SCALE;                  // pole visual height (px)
  const TRACK_Y = Math.round(canvas.height * 0.76);
  const CX      = canvas.width / 2;

  const el = {
    gen:     document.getElementById("gen"),
    fit:     document.getElementById("fit"),
    fitBest: document.getElementById("fitBest"),
    mode:    document.getElementById("mode"),
    btnEvo:  document.getElementById("btnEvo"),
    btnPlay: document.getElementById("btnPlay"),
    btnStop: document.getElementById("btnStop"),
  };

  let bestGenome = null, bestEver = -Infinity;
  let history    = [];
  let stopFlag   = false, isReplaying = false;
  let pendingPush = 0, pushFlash = 0;

  // ── Rendering ────────────────────────────────────────────────────────
  function draw(s, step, total, force) {
    const [x, , th] = s;
    const cartX = CX + x * SCALE;
    const cartY = TRACK_Y - CART_H / 2 - WHEEL_R;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // ---- Track ----
    ctx.strokeStyle = "#3d444d";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(CX - TRACK_LIMIT * SCALE - 50, TRACK_Y);
    ctx.lineTo(CX + TRACK_LIMIT * SCALE + 50, TRACK_Y);
    ctx.stroke();

    // Limit markers
    ctx.strokeStyle = "rgba(248,81,73,0.35)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    for (const side of [-1, 1]) {
      const lx = CX + side * TRACK_LIMIT * SCALE;
      ctx.beginPath();
      ctx.moveTo(lx, TRACK_Y - 160);
      ctx.lineTo(lx, TRACK_Y + 4);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // ---- Pole (behind cart) ----
    ctx.save();
    ctx.translate(cartX, cartY);
    ctx.rotate(th);

    const grad = ctx.createLinearGradient(0, 0, 0, -POLE_PX);
    grad.addColorStop(0, "#3a6a9a");
    grad.addColorStop(1, "#8ac4ea");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(-POLE_W / 2, -POLE_PX, POLE_W, POLE_PX, 4);
    ctx.fill();

    // Bob at tip
    ctx.beginPath();
    ctx.arc(0, -POLE_PX, POLE_W * 0.95, 0, Math.PI * 2);
    ctx.fillStyle = "#c0dff5";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Push flash ring
    if (pushFlash > 0) {
      const alpha = pushFlash / 16;
      ctx.beginPath();
      ctx.arc(0, -POLE_PX * 0.55, 22, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(255,165,0,${alpha})`;
      ctx.lineWidth = 3;
      ctx.stroke();
      pushFlash--;
    }

    ctx.restore();

    // ---- Cart ----
    ctx.save();
    ctx.translate(cartX, cartY);

    ctx.fillStyle = "#2d3340";
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(-CART_W / 2, -CART_H / 2, CART_W, CART_H, 5);
    ctx.fill();
    ctx.stroke();

    // Wheels
    for (const wx of [-CART_W / 2 + 14, CART_W / 2 - 14]) {
      ctx.beginPath();
      ctx.arc(wx, CART_H / 2, WHEEL_R, 0, Math.PI * 2);
      ctx.fillStyle = "#1e2330";
      ctx.strokeStyle = "#4a5060";
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      // Hub
      ctx.beginPath();
      ctx.arc(wx, CART_H / 2, 3, 0, Math.PI * 2);
      ctx.fillStyle = "#6a7080";
      ctx.fill();
    }

    // Force arrow on cart body
    const arrowLen = Math.max(-52, Math.min(52, force * 3.2));
    if (Math.abs(arrowLen) > 3) {
      const col = force > 0 ? "#3fb950" : "#f85149";
      const d   = Math.sign(arrowLen);
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(arrowLen, 0);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(arrowLen, 0);
      ctx.lineTo(arrowLen - d * 8, -5);
      ctx.lineTo(arrowLen - d * 8,  5);
      ctx.closePath();
      ctx.fillStyle = col;
      ctx.fill();
    }

    ctx.restore();

    // ---- Metrics overlay ----
    const leanDeg = (th * 180 / Math.PI).toFixed(1);
    const lines = [
      ["Step ", `${step} / ${total}`],
      ["Time ", `${(step * DT).toFixed(1)} s`],
      ["Lean ", `${leanDeg}°`],
      ["Force", `${force.toFixed(1)} N`],
      ["Cart ", `${x.toFixed(2)} m`],
    ];
    const pad = 10, lh = 19, bw = 175, bh = pad * 2 + lh * lines.length - 3;
    ctx.fillStyle = "rgba(13,16,22,0.72)";
    ctx.beginPath();
    ctx.roundRect(8, 8, bw, bh, 6);
    ctx.fill();
    ctx.font = "12px ui-monospace, Menlo, monospace";
    lines.forEach(([label, val], i) => {
      const y = 8 + pad + lh * i + 13;
      ctx.fillStyle = "#8b949e";
      ctx.fillText(label, 18, y);
      ctx.fillStyle = "#e6edf3";
      ctx.fillText(val, 72, y);
    });
  }

  function drawChart() {
    const w = chart.width, h = chart.height;
    cctx.clearRect(0, 0, w, h);
    if (history.length < 2) return;
    const lo = Math.min(...history, 0), hi = Math.max(...history, 0.1);
    const pad = 8;
    cctx.beginPath();
    cctx.strokeStyle = "rgba(63,185,80,0.9)";
    cctx.lineWidth = 1.5;
    history.forEach((v, i) => {
      const px = pad + (i / (history.length - 1)) * (w - 2 * pad);
      const py = h - pad - ((v - lo) / (hi - lo + 1e-6)) * (h - 2 * pad);
      if (i === 0) cctx.moveTo(px, py); else cctx.lineTo(px, py);
    });
    cctx.stroke();
    cctx.fillStyle = "#8b949e";
    cctx.font = "11px sans-serif";
    cctx.fillText("Best fitness / generation", pad, 16);
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // ── Evolution loop ───────────────────────────────────────────────────
  async function runEvolution() {
    stopFlag = false;
    el.btnEvo.disabled = el.btnPlay.disabled = true;
    el.btnStop.disabled = false;
    el.mode.textContent = "Evolving";
    history = [];
    bestEver = -Infinity;

    const POP = 30, GENS = 50;
    let pop = Array.from({ length: POP }, buildGenome);

    try {
      for (let g = 0; g < GENS && !stopFlag; g++) {
        const scores = pop.map(runEpisode);
        const order  = scores.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s);
        if (order[0].s > bestEver) {
          bestEver   = order[0].s;
          bestGenome = new Float32Array(pop[order[0].i]);
        }
        history.push(order[0].s);
        el.gen.textContent     = g + 1;
        el.fit.textContent     = order[0].s.toFixed(2);
        el.fitBest.textContent = bestEver.toFixed(2);
        drawChart();

        const half = Math.floor(POP / 2);
        const next = [
          new Float32Array(pop[order[0].i]),
          new Float32Array(pop[order[1].i]),
        ];
        while (next.length < POP) {
          const a = order[Math.floor(Math.random() * half)].i;
          const b = order[Math.floor(Math.random() * half)].i;
          next.push(mutate(crossover(pop[a], pop[b])));
        }
        pop = next;
        await sleep(0);
      }
      el.mode.textContent = "Done";
    } catch (err) {
      el.mode.textContent = "Error: " + err.message;
    } finally {
      el.btnEvo.disabled = false;
      el.btnPlay.disabled = !bestGenome;
      el.btnStop.disabled = true;
    }
  }

  // ── Replay ───────────────────────────────────────────────────────────
  async function replayBest() {
    if (!bestGenome) return;
    stopFlag = false;
    isReplaying = true;
    pendingPush = 0;
    el.btnPlay.disabled = el.btnEvo.disabled = true;
    el.btnStop.disabled = false;
    el.mode.textContent = "Replaying — drag to push";
    canvas.style.cursor = "crosshair";

    let s = [0, 0, 0.01, 0];
    const REPLAY_FAIL_ANGLE = 1.15;  // lenient during interactive play (~66°)
    let grace  = 0;
    const total = MAX_STEPS * 4;     // ~40 s at 60 fps

    try {
      for (let t = 0; t < total && !stopFlag; t++) {
        // Apply any pending mouse-push as an angular velocity impulse
        if (pendingPush !== 0) {
          s = [s[0], s[1], s[2], s[3] + pendingPush];
          pendingPush = 0;
          pushFlash = 16;
          grace = 30;                // suspend fall-check briefly
        }

        const F = forward(bestGenome, norm(s)) * FORCE_SCALE;
        s = physicsStep(s, F);
        draw(s, t + 1, total, F);

        if (grace > 0) {
          grace--;
        } else if (failed(s, REPLAY_FAIL_ANGLE)) {
          // Let it fall naturally for a moment, then stop
          for (let k = 0; k < 45 && !stopFlag; k++) {
            s = physicsStep(s, 0);
            draw(s, t + 1, total, 0);
            await sleep(16);
          }
          break;
        }

        await sleep(16);
      }
    } finally {
      isReplaying = false;
      canvas.style.cursor = "";
      pendingPush = 0;
      el.mode.textContent = "Idle";
      el.btnPlay.disabled = false;
      el.btnEvo.disabled  = false;
      el.btnStop.disabled = true;
    }
  }

  // ── Mouse push ───────────────────────────────────────────────────────
  // Horizontal drag → angular velocity impulse (tips the pole in drag direction)
  canvas.addEventListener("mousemove", (e) => {
    if (!isReplaying || !(e.buttons & 1)) return;
    pendingPush += e.movementX * 0.014;
  });

  el.btnEvo.addEventListener("click", runEvolution);
  el.btnPlay.addEventListener("click", replayBest);
  el.btnStop.addEventListener("click", () => { stopFlag = true; });

  // Static initial frame
  draw([0, 0, 0, 0], 0, MAX_STEPS * 4, 0);
})();
