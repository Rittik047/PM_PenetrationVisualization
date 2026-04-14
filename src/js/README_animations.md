# Animated Particle Penetration Simulation
## 2D & 3D Real-Time Visualization

Live animated simulation of particulate matter (PM) inhalation and deposition in human organs, with physics-based particle trajectories computed from the ICRP 66 Human Respiratory Tract Model.

---

## Files

| File | Type | Description |
|------|------|-------------|
| `particle_sim_2d.jsx` | React Component | 2D animated canvas simulation with anatomical body cross-section |
| `particle_sim_3d.html` | Standalone HTML | 3D WebGL simulation with CAD-style navigation (Three.js r128) |
| `particle_deposition_simulation.ipynb` | Jupyter Notebook | Full GPU-accelerated physics model (from previous delivery) |
| `simulation_engine.py` | Python Module | ICRP 66 computation engine |
| `gpu_monte_carlo.py` | Python Module | GPU Monte Carlo tracker |

---

## Running the 3D Simulation

### Option A: Direct file open (simplest)
```
Open particle_sim_3d.html in any modern browser (Chrome, Firefox, Edge, Safari)
```
That's it — the file is completely self-contained. No server needed. Three.js loads from CDN.

### Option B: Local HTTP server (if CDN blocked)
```bash
# Python 3
python -m http.server 8000

# Then open: http://localhost:8000/particle_sim_3d.html
```

### 3D Controls (CAD-style navigation)
- **Left-drag**: Orbit around the body
- **Right-drag**: Pan
- **Scroll wheel**: Zoom in/out
- **Touch**: Single-finger orbit (mobile)
- **Wireframe button**: Toggle body wireframe view
- **X-Ray button**: Increase organ visibility, decrease body opacity

---

## Running the 2D Simulation

The 2D simulation is a React component (`.jsx`). It renders in Claude.ai's artifact viewer directly.

### To run standalone:

```bash
# Create a new React project
npx create-react-app particle-sim
cd particle-sim

# Copy particle_sim_2d.jsx to src/App.jsx (rename the default export)
cp particle_sim_2d.jsx src/App.jsx

# Install dependencies (none beyond React)
npm start
```

Or paste the code into any React playground (CodeSandbox, StackBlitz, etc.).

---

## Physics Model

Both simulations implement identical physics from the ICRP 66 HRTM:

### Particle Fate Determination
Each particle's deposition region is sampled from the ICRP 66 probability distribution:
1. Compute regional deposition fractions (ET, BB, bb, AI) for the given diameter
2. Sample a uniform random number r ∈ [0, 1]
3. Map r to a region via cumulative distribution
4. Particle follows the anatomical path to that region

### Particle Dynamics During Transit
- **Trajectory**: Interpolation along Weibel airway centerlines
- **Brownian motion**: Random displacement ∝ √D perpendicular to flow (Wiener process)
- **Gravitational settling**: Downward drift ∝ V_ts (Stokes settling velocity with Cunningham correction)
- **Impaction at bifurcations**: Encoded in the ICRP 66 deposition probability (Stokes number dependent)

### Ultrafine Particle Translocation (PM₀.₁)
Particles < 100 nm can translocate through the alveolar epithelium into systemic circulation:
- ~25-30% of alveolar-deposited UFPs enter bloodstream (Oberdörster 2004, Kreyling 2017)
- Distributed to liver, kidneys, brain, spleen via blood flow
- Visualized as red particles following blood vessel paths

### Deposition Mechanisms by Size

| Diameter | Dominant Mechanism | Physics |
|----------|-------------------|---------|
| < 0.1 μm | Brownian diffusion | D = kT·Cc/(3πμdp), Δ = DL/UR² |
| 0.1–0.5 μm | Deposition minimum | Low Stk, low Vts, moderate D |
| 0.5–2.5 μm | Sedimentation | Vts = ρp·dp²·g·Cc/(18μ) |
| 2.5–10 μm | Inertial impaction | Stk = τ·U/D_aw at bifurcations |

### Key Equations Implemented

**Cunningham slip correction** (Allen & Raabe 1985):
```
Cc = 1 + Kn·(1.142 + 0.558·exp(-0.999/Kn))
where Kn = 2λ/dp (Knudsen number)
```

**Impaction efficiency** (Yeh & Schum 1980):
```
η_imp = 1 - (2/π)·arccos(θ·Stk)  for θ·Stk < 1
```

**Sedimentation efficiency**:
```
η_sed = 1 - exp(-4·Vts·tres·cos(φ) / (π·D_aw))
```

**Diffusion efficiency** (Ingham 1975):
```
η_diff = f(Δ), where Δ = D·L/(U·R²)
Ingham series: η = 1 - 0.819·exp(-14.63Δ) - 0.0976·exp(-89.22Δ) - ...
```

**Combined** (independent mechanisms):
```
η_total = 1 - (1 - η_imp)(1 - η_sed)(1 - η_diff)
```

---

## PM Size Bins

Toggle between these in both simulations:

| Bin | Representative d_ae | Visual Size | Color |
|-----|-------------------|-------------|-------|
| PM₀.₁ | 0.05 μm | Smallest | Pink |
| PM₀.₅ | 0.3 μm | Small | Orange |
| PM₁.₀ | 0.7 μm | Medium-small | Yellow |
| PM₂.₅ | 1.5 μm | Medium | Green |
| PM₄.₀ | 3.0 μm | Medium-large | Blue |
| PM₁₀ | 7.0 μm | Largest | Purple |

---

## Visual Features

### 2D Simulation
- Anatomical body outline with positioned organs
- Real-time particle trails with Brownian jitter
- Particle glow effects proportional to size
- Deposited particles pulse at deposition site
- UFP translocation shown as color change (→ red) following blood vessels
- Live deposition statistics with ICRP 66 predicted values
- Physics readout (Cc, D, Vts, τ)

### 3D Simulation
- Full procedural 3D human body with transparent skin
- Semi-transparent organs (lungs, heart, liver, kidneys, brain, stomach)
- Visible airway tree (trachea → bronchi → bronchioles → alveoli)
- Blood vessel paths for translocation
- Organ emission/glow proportional to local deposition
- CAD-style orbit/pan/zoom navigation
- Wireframe and X-Ray viewing modes
- Additive-blend particle rendering for depth perception

---

## References

1. ICRP Publication 66 (1994). Human Respiratory Tract Model for Radiological Protection.
2. Weibel, E.R. (1963). Morphometry of the Human Lung.
3. Oberdörster, G. et al. (2004). Translocation of inhaled ultrafine particles to the brain. Inhal. Toxicol. 16, 437-445.
4. Kreyling, W.G. et al. (2017). Air–blood barrier translocation of tracheally instilled gold nanoparticles inversely depends on particle size. ACS Nano 8, 222-233.
5. Hofmann, W. (2011). Modelling inhaled particle deposition in the human lung. J. Aerosol Sci. 42, 693-724.
6. Ingham, D.B. (1975). Diffusion of aerosols from a stream flowing through a cylindrical tube. J. Aerosol Sci. 6, 125-132.
