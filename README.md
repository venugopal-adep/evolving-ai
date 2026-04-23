# Evolving AI — Neuroevolution Demos

Five browser-based neuroevolution demos. Each one uses a genetic algorithm to train a neural network to control a physics simulation — no pre-training, no dataset, just evolution.

---

## Prerequisites

- [Node.js](https://nodejs.org) v18 or later
- npm (comes with Node.js)

---

## Setup

Run once from the project root to install dependencies:

```bash
npm install
```

---

## Running the demos

Each demo runs a local static file server. Open the URL shown after starting.

### Landing page (all demos)

```bash
npx serve . -p 3000
```

Open: [http://localhost:3000](http://localhost:3000)

---

### Individual demos

| Demo | Command | URL |
|---|---|---|
| Biped Walker | `npm run demo:biped` | http://localhost:3456 |
| Balance Pole | `npm run demo:balance` | http://localhost:3457 |
| Drone Hover | `npm run demo:drone` | http://localhost:3458 |
| Acrobat Gymnast | `npm run demo:acrobat` | http://localhost:3459 |
| Snake Swimmer | `npm run demo:snake` | http://localhost:3460 |

Example:

```bash
npm run demo:snake
# then open http://localhost:3460/snake-evolution/
```

---

## Demo descriptions

### Biped Walker
A two-legged robot evolves a stable walking gait using a rigid-body physics engine (Planck.js). The neural network controls hip and knee torques. Converges in ~50–100 generations.

### Balance Pole
Classic cart-pole balancing solved via neuroevolution. A neural network learns to apply left/right force to keep the pole upright indefinitely. Converges in ~20–40 generations.

### Drone Hover
A quadrotor drone evolves thrust control to hover and stabilise in 3D. The neural network controls four rotor speeds. Rendered in Three.js. Converges in ~40–80 generations.

### Acrobat Gymnast
A fully-actuated double pendulum (shoulder + hip joints) learns to swing up from hanging and hold a handstand. Rendered in Three.js. Converges in ~50–100 generations.
- Green body = upper torso / arms
- Blue legs = lower body
- Dashed ring = target handstand height

### Snake Swimmer
A 7-segment eel evolves an undulation gait. Lateral water drag converts body waves into forward thrust. Fitness = average horizontal speed (m/s). Rendered in Three.js. Converges in ~30–60 generations.
- Segments shade from green (head) to blue (tail)
- Blue arrows = joint torques

---

## How neuroevolution works

All demos follow the same loop:

1. **Initialise** a population of random neural network genomes
2. **Evaluate** each genome by running a physics simulation and measuring fitness
3. **Select** the top performers (elitism + tournament)
4. **Breed** the next generation via crossover and mutation
5. **Repeat** until convergence or the generation limit is reached

No gradients, no backpropagation — only selection pressure.

---

## Controls

| Action | How |
|---|---|
| Start evolution | Click **Run evolution** |
| Watch the best agent | Click **Replay best** (enabled after evolution finishes) |
| Stop at any time | Click **Stop** |
| Disturb the agent (acrobat) | Click and drag on the canvas during replay |
| Rotate view (3D demos) | Click and drag on the canvas |

---

## Project structure

```
evolving-ai/
├── index.html                  ← landing page
├── package.json
├── biped-evolution/
│   ├── index.html
│   └── biped.js
├── balance-evolution/
│   ├── index.html
│   └── balance.js
├── drone-evolution/
│   ├── index.html
│   └── drone.js
├── acrobat-evolution/
│   ├── index.html
│   └── acrobat.js
└── snake-evolution/
    ├── index.html
    └── snake.js
```

---

## GitHub Pages deployment

The demos are self-contained static files and deploy directly to GitHub Pages with no build step.

1. Push the repository to GitHub (do **not** commit `node_modules/`)
2. Go to **Settings → Pages**
3. Set source to **Branch: main**, folder **/ (root)**
4. Save — your site will be live at `https://YOUR-USERNAME.github.io/REPO-NAME/`
