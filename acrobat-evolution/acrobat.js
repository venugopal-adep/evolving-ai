import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.163.0/build/three.module.min.js';

// ── Constants ─────────────────────────────────────────────────────────────
const G=9.8, L1=1, L2=1, M1=0.3, M2=0.3, LC1=.5, LC2=.5, MoI=0.2;
const T_MAX=5.0, DT=0.02, MAX_STEPS=500, DAMP=0.06;

// Precomputed physics coefficients (constant — no coupling in simplified model)
const I1   = MoI + M1*LC1*LC1 + M2*L1*L1;   // 0.575
const I2   = MoI + M2*LC2*LC2;               // 0.275
const GV1  = (M1*LC1 + M2*L1) * G;           // 4.41  — max gravity torque at joint 1
const GV2  = M2*LC2*G;                        // 1.47  — max gravity torque at joint 2

// ── NN dims ───────────────────────────────────────────────────────────────
const IN=6, HS=12, OUT=2;
const NP = IN*HS + HS + HS*OUT + OUT; // 72+12+24+2 = 110

// ── Evolution params ──────────────────────────────────────────────────────
const POP=50, GENS=100, MR=0.14, MS=0.4, ELITE=4;

// ── Physics — simplified decoupled joints ─────────────────────────────────
// Each joint treated as an independent pendulum driven by its own torque.
// Removes the angle-dependent inertia matrix that made the GA's search
// landscape unlearnable with the full Lagrangian model.
function physStep([th1,th2,w1,w2], tau1, tau2) {
  const ddw1 = (tau1 - GV1*Math.sin(th1)) / I1;
  const ddw2 = (tau2 - GV2*Math.sin(th1+th2)) / I2;
  const nw1 = Math.max(-8, Math.min(8, (w1+ddw1*DT)*(1-DAMP)));
  const nw2 = Math.max(-8, Math.min(8, (w2+ddw2*DT)*(1-DAMP)));
  const wrap = a => ((a+Math.PI)%(2*Math.PI)+2*Math.PI)%(2*Math.PI)-Math.PI;
  return [wrap(th1+nw1*DT), wrap(th2+nw2*DT), nw1, nw2];
}

function tipH([th1,th2]) { return -L1*Math.cos(th1) - L2*Math.cos(th1+th2); }

// ── Neural network ────────────────────────────────────────────────────────
// Genome layout: [W1: IN×HS, b1: HS, W2: HS×OUT, b2: OUT]
const _h = new Float32Array(HS); // reused across all nnFwd calls

function normS([th1,th2,w1,w2]) {
  return [Math.sin(th1),Math.cos(th1),Math.sin(th2),Math.cos(th2),w1/8,w2/8];
}

function nnFwd(g, inp) {
  for (let j=0; j<HS; j++) {
    let v = g[IN*HS+j];
    for (let i=0; i<IN; i++) v += g[j*IN+i]*inp[i];
    _h[j] = Math.tanh(v);
  }
  const taus = [0,0];
  for (let k=0; k<OUT; k++) {
    let o = g[IN*HS+HS+HS*OUT+k];
    for (let j=0; j<HS; j++) o += g[IN*HS+HS+k*HS+j]*_h[j];
    taus[k] = Math.tanh(o)*T_MAX;
  }
  return taus;
}

// ── Evolution ─────────────────────────────────────────────────────────────
function randGenome() { return Float32Array.from({length:NP}, ()=>(Math.random()-.5)*2); }

function evalFit(g) {
  let total = 0;
  for (let tr=0; tr<3; tr++) {
    let s = [(Math.random()-.5)*.2, (Math.random()-.5)*.2, 0, 0];
    for (let i=0; i<MAX_STEPS; i++) {
      const [t1,t2] = nnFwd(g, normS(s));
      s = physStep(s, t1, t2);
      const hn = (tipH(s)+L1+L2) / (2*(L1+L2));             // [0,1]
      const vs = 1.0 / (1.0 + (s[2]*s[2]+s[3]*s[3])*0.05);  // slows spinning
      total += hn*hn*vs;
    }
  }
  return total / (3*MAX_STEPS);
}

function sel(pop, fits) {
  let bi=0, bf=-Infinity;
  for (let i=0; i<5; i++) {
    const j = Math.floor(Math.random()*pop.length);
    if (fits[j]>bf) { bf=fits[j]; bi=j; }
  }
  return pop[bi];
}

function evoStep(pop, fits) {
  const ord = [...Array(POP).keys()].sort((a,b)=>fits[b]-fits[a]);
  const next = [];
  for (let i=0; i<ELITE; i++) next.push(pop[ord[i]].slice());
  while (next.length < POP) {
    const p1=sel(pop,fits), p2=sel(pop,fits);
    const c = new Float32Array(NP);
    for (let i=0; i<NP; i++) {
      c[i] = Math.random()<.5 ? p1[i] : p2[i];
      if (Math.random()<MR) c[i] += (Math.random()-.5)*2*MS;
    }
    next.push(c);
  }
  return next;
}

// ── Three.js scene ────────────────────────────────────────────────────────
const viewC  = document.getElementById('view');
const hudC   = document.getElementById('hud');
const chartC = document.getElementById('chart');
const hCtx   = hudC.getContext('2d');
const cCtx   = chartC.getContext('2d');

const renderer = new THREE.WebGLRenderer({canvas:viewC, antialias:true});
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(viewC.clientWidth, viewC.clientHeight, false);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x080c14);
scene.fog = new THREE.FogExp2(0x080c14, 0.045);

const cam = new THREE.PerspectiveCamera(62, viewC.clientWidth/viewC.clientHeight, 0.05, 80);
cam.position.set(0,0,6); cam.lookAt(0,0,0);

scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const kl = new THREE.PointLight(0xffffff,1.5,28); kl.position.set(4,6,4); kl.castShadow=true; scene.add(kl);
const fl = new THREE.PointLight(0x4080ff,0.7,20); fl.position.set(-4,0,-3); scene.add(fl);
const al = new THREE.PointLight(0x3fb950,0.6,12); al.position.set(0,4,1); scene.add(al);

// Floor
const flrM = new THREE.Mesh(
  new THREE.PlaneGeometry(24,24),
  new THREE.MeshStandardMaterial({color:0x0d1520, roughness:.9})
);
flrM.rotation.x=-Math.PI/2; flrM.position.y=-3.4; flrM.receiveShadow=true; scene.add(flrM);
const grd = new THREE.GridHelper(24,32,0x1e2a3a,0x1e2a3a); grd.position.y=-3.39; scene.add(grd);

// Apparatus
const barMat = new THREE.MeshStandardMaterial({color:0xc0c8d0,roughness:.2,metalness:.8});
const stMat  = new THREE.MeshStandardMaterial({color:0x5a6270,roughness:.4,metalness:.5});
const barM = new THREE.Mesh(new THREE.CylinderGeometry(.035,.035,2.8,16), barMat);
barM.rotation.z=Math.PI/2; barM.castShadow=true; scene.add(barM);
for (const z of [-1.25,1.25]) {
  const st = new THREE.Mesh(new THREE.CylinderGeometry(.03,.04,3.4,10), stMat);
  st.position.set(0,-1.7,z); st.castShadow=true; scene.add(st);
  const bs = new THREE.Mesh(new THREE.BoxGeometry(.4,.07,.5), stMat);
  bs.position.set(0,-3.4,z); scene.add(bs);
}

// Gymnast
const SCALE = 1.8;
const tMat = new THREE.MeshStandardMaterial({color:0x3fb950,roughness:.3,metalness:.15});
const lMat = new THREE.MeshStandardMaterial({color:0x58a6ff,roughness:.3,metalness:.15});
const jMat = new THREE.MeshStandardMaterial({color:0xe6edf3,roughness:.35});

const link1M = new THREE.Mesh(new THREE.CylinderGeometry(.09,.12,1,12), tMat);
const link2M = new THREE.Mesh(new THREE.CylinderGeometry(.07,.09,1,12), lMat);
link1M.castShadow = link2M.castShadow = true;

const handsS = new THREE.Mesh(new THREE.SphereGeometry(.13,12,12), jMat);
const hipS   = new THREE.Mesh(new THREE.SphereGeometry(.12,12,12), jMat);
const feetS  = new THREE.Mesh(new THREE.SphereGeometry(.09,12,12), jMat);

const tArr1 = new THREE.ArrowHelper(new THREE.Vector3(0,0,1), new THREE.Vector3(0,0,0), .4, 0x3fb950);
const tArr2 = new THREE.ArrowHelper(new THREE.Vector3(0,0,1), new THREE.Vector3(0,0,0), .4, 0x3fb950);

const gymGrp = new THREE.Group();
gymGrp.scale.setScalar(SCALE);
gymGrp.add(link1M, link2M, handsS, hipS, feetS, tArr1, tArr2);
scene.add(gymGrp);

const ringM = new THREE.Mesh(
  new THREE.TorusGeometry(.25,.015,8,48),
  new THREE.MeshBasicMaterial({color:0x3fb950, transparent:true, opacity:.35})
);
ringM.position.set(0,(L1+L2)*SCALE,0); ringM.rotation.x=Math.PI/2;
scene.add(ringM);

// ── Geometry helpers — pre-allocated to avoid per-frame GC pressure ────────
const _up = new THREE.Vector3(0,1,0);
const _d  = new THREE.Vector3();
const _P0 = new THREE.Vector3();
const _P1 = new THREE.Vector3();
const _P2 = new THREE.Vector3();

function setCyl(mesh, A, B) {
  _d.subVectors(B, A);
  const len = _d.length();
  if (len < .001) return;
  _d.normalize();
  mesh.position.copy(A).addScaledVector(_d, len/2);
  mesh.scale.y = len;
  mesh.quaternion.setFromUnitVectors(_up, _d);
}

function updateScene(s, tau1, tau2) {
  const [th1,th2] = s;
  _P0.set(0, 0, 0);
  _P1.set(L1*Math.sin(th1),  -L1*Math.cos(th1),  0);
  _P2.set(_P1.x+L2*Math.sin(th1+th2), _P1.y-L2*Math.cos(th1+th2), 0);

  setCyl(link1M, _P0, _P1);
  setCyl(link2M, _P1, _P2);
  hipS.position.copy(_P1);
  feetS.position.copy(_P2);

  const a1L = Math.abs(tau1)/T_MAX*.45+.06;
  tArr1.position.copy(_P0);
  tArr1.setDirection(tau1>=0 ? new THREE.Vector3(0,0,1) : new THREE.Vector3(0,0,-1));
  tArr1.setLength(a1L, a1L*.4, a1L*.25);
  tArr1.setColor(tau1>=0 ? 0x3fb950 : 0xff4444);

  const a2L = Math.abs(tau2)/T_MAX*.45+.06;
  tArr2.position.copy(_P1);
  tArr2.setDirection(tau2>=0 ? new THREE.Vector3(0,0,1) : new THREE.Vector3(0,0,-1));
  tArr2.setLength(a2L, a2L*.4, a2L*.25);
  tArr2.setColor(tau2>=0 ? 0x3fb950 : 0xff4444);

  const h = tipH(s);
  ringM.material.opacity = h>1 ? Math.min(.9, .35+h*.25) : .2;
  al.intensity = h>1 ? 1.2 : .4;
  renderer.render(scene, cam);
}

// ── Idle orbit ────────────────────────────────────────────────────────────
let idleAF = null;
function startIdle() {
  stopIdle();
  function tick() {
    idleAF = requestAnimationFrame(tick);
    const t = performance.now()/1000;
    const th1 = Math.PI*.85 + Math.sin(t*.55)*.5;
    const th2 = Math.sin(t*.9)*.3;
    updateScene([th1,th2,0,0], Math.sin(t*1.3)*T_MAX*.3, Math.sin(t*.9)*T_MAX*.25);
    const r=6;
    cam.position.set(Math.sin(t*.19)*r, .6+Math.sin(t*.13)*.6, Math.cos(t*.19)*r);
    cam.lookAt(0,.5,0);
  }
}
function stopIdle() { if(idleAF){cancelAnimationFrame(idleAF); idleAF=null;} }

// ── HUD ───────────────────────────────────────────────────────────────────
function drawHUD(stepN, s, tau1, tau2) {
  hCtx.clearRect(0,0,hudC.width,hudC.height);
  const [th1,th2,,]=s, h=tipH(s);
  hCtx.fillStyle='rgba(8,12,20,.68)'; hCtx.fillRect(8,8,225,128);
  hCtx.font='13px monospace';
  [
    ['#8b949e', `Step: ${stepN}`],
    ['#e6edf3', `θ1: ${(th1*180/Math.PI).toFixed(1)}\xB0`],
    ['#e6edf3', `θ2: ${(th2*180/Math.PI).toFixed(1)}\xB0`],
    [h>0?'#3fb950':'#8b949e', `Tip: ${h.toFixed(2)} m`],
    ['#3fb950', `τ1: ${tau1.toFixed(2)} N\xB7m`],
    ['#58a6ff', `τ2: ${tau2.toFixed(2)} N\xB7m`],
  ].forEach(([c,txt],i)=>{ hCtx.fillStyle=c; hCtx.fillText(txt,16,28+i*18); });
  if (h>1.75) {
    hCtx.fillStyle='#3fb950'; hCtx.font='bold 14px monospace';
    hCtx.fillText('✓ HANDSTAND!',16,140);
  }
}

// ── Chart ─────────────────────────────────────────────────────────────────
const fitHist = [];
let fitMax = 0;
function drawChart() {
  const W=chartC.width, H=chartC.height;
  cCtx.fillStyle='#0f1520'; cCtx.fillRect(0,0,W,H);
  const last = fitHist[fitHist.length-1] ?? 0;
  if (last > fitMax) fitMax = last;
  if (fitHist.length < 2 || fitMax < .001) return;
  cCtx.strokeStyle='#1e2a3a'; cCtx.lineWidth=1;
  [.25,.5,.75,1].forEach(f=>{
    const y = H - (f/fitMax*fitMax)*(H-16)-6;
    cCtx.beginPath(); cCtx.moveTo(0,y); cCtx.lineTo(W,y); cCtx.stroke();
  });
  cCtx.beginPath(); cCtx.strokeStyle='#3fb950'; cCtx.lineWidth=2;
  fitHist.forEach((v,i)=>{
    const x = i/(fitHist.length-1)*W;
    const y = H-(v/fitMax)*(H-16)-6;
    i===0 ? cCtx.moveTo(x,y) : cCtx.lineTo(x,y);
  });
  cCtx.stroke();
  cCtx.fillStyle='#8b949e'; cCtx.font='11px monospace';
  cCtx.fillText(`Best: ${fitMax.toFixed(3)}`, 6, 13);
  cCtx.fillText(`Gen ${fitHist.length}/${GENS}`, 6, H-4);
}

// ── State ─────────────────────────────────────────────────────────────────
let stopFlag=false, bestGenome=null, bestFitEver=-Infinity, pendingKick=null;

// ── Buttons ───────────────────────────────────────────────────────────────
const btnEvo  = document.getElementById('btnEvo');
const btnPlay = document.getElementById('btnPlay');
const btnStop = document.getElementById('btnStop');
function setMode(m) { document.getElementById('mode').textContent=m; }
function setButtons(e,p,s) { btnEvo.disabled=e; btnPlay.disabled=p; btnStop.disabled=s; }

// ── Evolution ─────────────────────────────────────────────────────────────
async function runEvolution() {
  stopFlag=false; stopIdle(); setMode('Evolving'); setButtons(true,true,false);
  let pop = Array.from({length:POP}, randGenome);
  for (let gen=0; gen<GENS && !stopFlag; gen++) {
    const fits = pop.map(evalFit);
    const bf = Math.max(...fits);
    const bi = fits.indexOf(bf);
    fitHist.push(bf);
    if (bf > bestFitEver) { bestFitEver=bf; bestGenome=pop[bi].slice(); }
    document.getElementById('gen').textContent = gen+1;
    document.getElementById('fit').textContent = bf.toFixed(3);
    document.getElementById('fitBest').textContent = bestFitEver.toFixed(3);
    drawChart();
    pop = evoStep(pop, fits);
    await new Promise(r=>setTimeout(r,0));
  }
  setButtons(false, bestGenome===null, false);
  setMode('Idle'); startIdle();
}

// ── Replay ────────────────────────────────────────────────────────────────
async function replayBest() {
  if (!bestGenome) return;
  stopFlag=false; stopIdle(); setMode('Replay'); setButtons(true,true,false);
  try {
    let s = [(Math.random()-.5)*.06, (Math.random()-.5)*.06, 0, 0];
    let t = 0;
    while (!stopFlag) {
      if (pendingKick) { s[0]+=pendingKick.dth; s[2]+=pendingKick.dw; pendingKick=null; }
      const [tau1,tau2] = nnFwd(bestGenome, normS(s));
      s = physStep(s, tau1, tau2);
      updateScene(s, tau1, tau2);
      drawHUD(t, s, tau1, tau2);
      t++;
      await new Promise(r=>requestAnimationFrame(r));
    }
  } finally {
    setButtons(false,false,false); setMode('Idle'); startIdle();
  }
}

// ── Mouse interaction ─────────────────────────────────────────────────────
let dragX = null;
viewC.addEventListener('mousedown', e=>{ dragX=e.clientX; });
viewC.addEventListener('mousemove', e=>{
  if (dragX===null) return;
  const dx = e.clientX-dragX;
  if (Math.abs(dx)>8) { pendingKick={dth:dx*.005, dw:dx*.05}; dragX=e.clientX; }
});
viewC.addEventListener('mouseup',    ()=>{ dragX=null; });
viewC.addEventListener('mouseleave', ()=>{ dragX=null; });

btnEvo.addEventListener('click',  runEvolution);
btnPlay.addEventListener('click', replayBest);
btnStop.addEventListener('click', ()=>{ stopFlag=true; });

window.addEventListener('resize', ()=>{
  renderer.setSize(viewC.clientWidth, viewC.clientHeight, false);
  cam.aspect = viewC.clientWidth/viewC.clientHeight;
  cam.updateProjectionMatrix();
});

startIdle();
