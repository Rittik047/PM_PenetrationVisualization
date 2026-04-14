# Particle Deposition in the Human Respiratory Tract
## GPU-Accelerated Simulation & Visualization

A physics-based simulation of aerosol particle penetration and deposition in human respiratory organs, implementing the ICRP 66 Human Respiratory Tract Model with Weibel Model A lung morphometry.

---

## Quick Start (Google Colab — Recommended)

1. **Upload the notebook** to Google Colab:
   - Go to [colab.research.google.com](https://colab.research.google.com)
   - File → Upload → select `particle_deposition_simulation.ipynb`

2. **Enable GPU runtime**:
   - Runtime → Change runtime type → **T4 GPU** (or any available NVIDIA GPU)
   - Click Save

3. **Run all cells**:
   - Runtime → Run all (Ctrl+F9)
   - The notebook is self-contained — all dependencies install automatically

4. **Interact**:
   - Cell 11 provides an interactive widget with PM size bin toggle buttons
   - Select any PM bin from PM₀.₁ (ultrafine) to PM₁₀ (coarse)
   - Switch breathing scenarios (sleeping, sitting, light/heavy exercise)

---

## Files

| File | Description |
|------|-------------|
| `particle_deposition_simulation.ipynb` | **Main notebook** — complete simulation + visualization (run this in Colab) |
| `simulation_engine.py` | Standalone Python module with the ICRP 66 deposition model |
| `gpu_monte_carlo.py` | GPU-accelerated Monte Carlo particle tracker (PyTorch) |
| `README.md` | This file |

---

## Physics Model

### Lung Morphometry
Weibel Model A symmetric dichotomous branching tree with 24 generations:
- **Generation 0**: Trachea (d = 18 mm, L = 120 mm)
- **Generations 1–7**: Bronchi (BB region)
- **Generations 8–16**: Bronchioles (bb region)
- **Generations 17–23**: Respiratory bronchioles + alveolar ducts/sacs (AI region)

### Deposition Mechanisms

**1. Inertial Impaction** (dominant for d > 2 μm):
```
Stk = ρ_p · d_p² · C_c · U / (18 · μ · D_aw)
η_imp = 1 - (2/π) · arccos(θ · Stk)    for θ·Stk < 1
```

**2. Gravitational Sedimentation** (dominant for 0.5 < d < 5 μm):
```
V_ts = ρ_p · d_p² · g · C_c / (18 · μ)
η_sed = 1 - exp(-4 · V_ts · t_res · cos(φ) / (π · D_aw))
```

**3. Brownian Diffusion** (dominant for d < 0.1 μm):
```
D = k_B · T · C_c / (3π · μ · d_p)
Δ = D · L / (U · R²)
η_diff = Ingham (1975) series solution
```

**4. Combined deposition** (independent mechanisms):
```
η_total = 1 - (1 - η_imp)(1 - η_sed)(1 - η_diff)
```

### Cunningham Slip Correction
```
C_c = 1 + Kn · (1.142 + 0.558 · exp(-0.999/Kn))
```
where Kn = 2λ/d_p (Allen & Raabe 1985 coefficients).

### Extrathoracic Deposition
ICRP 66 semi-empirical fits for inhalability, anterior nasal (ET1), and posterior nasal-to-larynx (ET2) regions.

---

## PM Size Bins

| Bin | Aerodynamic Diameter | Representative d_ae | Dominant Mechanism |
|-----|---------------------|--------------------|--------------------|
| PM₀.₁ | < 0.1 μm | 0.05 μm | Brownian diffusion |
| PM₀.₅ | 0.1 – 0.5 μm | 0.3 μm | Diffusion + sedimentation |
| PM₁.₀ | 0.5 – 1.0 μm | 0.7 μm | Minimum deposition zone |
| PM₂.₅ | 1.0 – 2.5 μm | 1.5 μm | Sedimentation |
| PM₄.₀ | 2.5 – 4.0 μm | 3.0 μm | Sedimentation + impaction |
| PM₁₀ | 4.0 – 10 μm | 7.0 μm | Impaction |

---

## Computation

### Analytical Model
- Deterministic evaluation of ICRP 66 equations
- ~300 μs per particle size on CPU
- Full size sweep (200 points) in ~60 ms

### Monte Carlo (GPU)
- Stochastic Individual Path (SIP) model
- Bernoulli sampling at each bifurcation
- 15% coefficient of variation for inter-subject variability
- 500,000 particles per bin on T4 GPU (~2s per bin)
- Falls back to CPU with 100,000 particles if no GPU

### Neural Network Surrogate
- 5-layer feedforward network (SiLU + LayerNorm)
- Input: [log₁₀(d_p), scenario one-hot encoding]
- Output: [ET, BB, bb, AI, exhaled] fractions (softmax)
- Trained on 20,000 physics evaluations
- Real-time inference (<1 ms) for interactive exploration

---

## Visualizations

The notebook produces 6 main visualization types:

1. **Regional deposition curves** — Stacked area plot of ET/BB/bb/AI vs particle diameter
2. **Anatomical lung map** — Schematic with deposition heatmap + generation-resolved bars
3. **Mechanism decomposition** — Impaction/sedimentation/diffusion per generation
4. **Interactive Plotly dashboard** — 4-panel with PM bin toggles
5. **Breathing scenario comparison** — Side-by-side sleeping/sitting/light/heavy exercise
6. **Physics parameter space** — C_c, D, V_ts, τ, Kn across particle sizes

---

## Running Standalone (Local)

```bash
# Install dependencies
pip install torch numpy matplotlib plotly scipy ipywidgets scikit-learn

# Run simulation engine
python simulation_engine.py

# Run Monte Carlo (GPU recommended)
python gpu_monte_carlo.py
```

---

## References

1. ICRP Publication 66 (1994). Human Respiratory Tract Model for Radiological Protection. *Ann. ICRP* 24(1-3).
2. Weibel, E.R. (1963). *Morphometry of the Human Lung*. Academic Press.
3. Hinds, W.C. (1999). *Aerosol Technology*, 2nd Ed. Wiley.
4. Hofmann, W. (2011). Modelling inhaled particle deposition in the human lung — A review. *J. Aerosol Sci.* 42, 693-724.
5. Longest, P.W. & Holbrook, L.T. (2012). In silico models of aerosol delivery to the respiratory tract. *J. Aerosol Sci.* 45, 1-17.
6. Ingham, D.B. (1975). Diffusion of aerosols from a stream flowing through a cylindrical tube. *J. Aerosol Sci.* 6, 125-132.
7. Allen, M.D. & Raabe, O.G. (1985). Slip correction measurements of spherical solid aerosol particles. *Aerosol Sci. Technol.* 4, 269-286.
8. Tian, G. et al. (2015). Stochastic individual path model for aerosol deposition. *Aerosol Sci. Technol.* 49, 875-890.
