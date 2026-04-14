import { useState, useEffect, useRef, useCallback } from "react";

// ═══════════════════════════════════════════════════════════════
// PHYSICS CONSTANTS (37°C, 100% RH, body conditions)
// ═══════════════════════════════════════════════════════════════
const KB = 1.380649e-23;
const G = 9.80665;
const MU = 1.89e-5;
const RHO_P = 1000;
const MFP = 6.87e-8;
const T_BODY = 310.15;

function cunninghamCc(dp) {
  const Kn = (2 * MFP) / dp;
  return 1.0 + Kn * (1.142 + 0.558 * Math.exp(-0.999 / Kn));
}

function diffusionCoeff(dp) {
  const Cc = cunninghamCc(dp);
  return (KB * T_BODY * Cc) / (3 * Math.PI * MU * dp);
}

function settlingVelocity(dp) {
  const Cc = cunninghamCc(dp);
  return (RHO_P * dp * dp * G * Cc) / (18 * MU);
}

function relaxationTime(dp) {
  const Cc = cunninghamCc(dp);
  return (RHO_P * dp * dp * Cc) / (18 * MU);
}

// ═══════════════════════════════════════════════════════════════
// PM SIZE BINS
// ═══════════════════════════════════════════════════════════════
const PM_BINS = {
  "PM₀.₁": { dp_um: 0.05, color: "#FF006E", glow: "#FF006E55", label: "Ultrafine", desc: "Viruses, combustion nuclei" },
  "PM₀.₅": { dp_um: 0.3, color: "#FB5607", glow: "#FB560755", label: "Fine", desc: "Car exhaust, smoke" },
  "PM₁.₀": { dp_um: 0.7, color: "#FFBE0B", glow: "#FFBE0B55", label: "Fine", desc: "Bacteria, cooking fumes" },
  "PM₂.₅": { dp_um: 1.5, color: "#8AC926", glow: "#8AC92655", label: "Fine", desc: "Biomass burning, dust" },
  "PM₄.₀": { dp_um: 3.0, color: "#1982C4", glow: "#1982C455", label: "Respirable", desc: "Construction dust" },
  "PM₁₀":  { dp_um: 7.0, color: "#6A4C93", glow: "#6A4C9355", label: "Coarse", desc: "Pollen, mold spores" },
};

// ═══════════════════════════════════════════════════════════════
// DEPOSITION PHYSICS — Regional probabilities from ICRP 66
// ═══════════════════════════════════════════════════════════════
function computeRegionalDeposition(dp_um) {
  const dp = dp_um * 1e-6;
  const Q = 7.5e-4 / ((60 / 12) * 0.42);
  const Q_lpm = Q * 6e4;
  const IF_inh = 1 - 0.5 * (1 - 1 / (7.6e-4 * dp_um * dp_um + 1));
  const da2Q = dp_um * dp_um * Q_lpm;
  const eta_ET1 = IF_inh * 0.5 * (1 - Math.exp(-3.5e-4 * da2Q));
  const eta_ET2_imp = IF_inh * (1 - eta_ET1) * (1 / (1 + Math.exp(6.84 + 1.183 * Math.log(Math.max(da2Q, 1e-30)))));
  const D = diffusionCoeff(dp);
  const eta_ET2_diff = Math.min(IF_inh * 0.5 * Math.sqrt(D / 1e-4), 0.15);
  const eta_ET2 = Math.min(eta_ET2_imp + eta_ET2_diff, 1 - eta_ET1);

  // Simplified regional fractions through Weibel generations
  let pen = IF_inh * (1 - eta_ET1 / IF_inh - eta_ET2 / IF_inh);
  pen = Math.max(pen, 0);

  // Weibel model simplified aggregation
  const weibel_d = [18e-3,12.2e-3,8.3e-3,5.6e-3,4.5e-3,3.5e-3,2.8e-3,2.3e-3,1.86e-3,1.54e-3,1.3e-3,1.09e-3,0.95e-3,0.82e-3,0.74e-3,0.66e-3,0.6e-3,0.54e-3,0.5e-3,0.47e-3,0.45e-3,0.43e-3,0.41e-3,0.41e-3];
  const weibel_l = [120e-3,47.6e-3,19e-3,7.6e-3,12.7e-3,10.7e-3,9e-3,7.6e-3,6.4e-3,5.4e-3,4.6e-3,3.9e-3,3.3e-3,2.7e-3,2.3e-3,2e-3,1.65e-3,1.41e-3,1.17e-3,0.99e-3,0.83e-3,0.7e-3,0.59e-3,0.5e-3];
  const weibel_n = [1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576,2097152,4194304,8388608];
  const weibel_a = [0,0.611,0.524,0.436,0.384,0.349,0.314,0.297,0.279,0.262,0.244,0.227,0.209,0.192,0.175,0.166,0.157,0.148,0.140,0.131,0.122,0.113,0.105,0.096];
  const weibel_reg = [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2]; // 0=BB,1=bb,2=AI

  const Vts = settlingVelocity(dp);
  const tau = relaxationTime(dp);
  let BB = 0, bb = 0, AI = 0;

  for (let i = 0; i < 24; i++) {
    const d_aw = weibel_d[i];
    const l_aw = weibel_l[i];
    const theta = weibel_a[i];
    const A = weibel_n[i] * Math.PI * (d_aw / 2) ** 2;
    const U = Q / A;
    const R = d_aw / 2;
    const Stk = tau * U / d_aw;
    let eta_imp = 0;
    if (theta > 0 && Stk > 0) {
      const x = theta * Stk;
      eta_imp = x < 1 ? 1 - (2 / Math.PI) * Math.acos(x) : 1;
    }
    const t_res = l_aw / Math.max(U, 1e-10);
    const eta_sed = 1 - Math.exp(-4 * Vts * t_res * Math.cos(Math.PI / 4) / (Math.PI * d_aw));
    const Delta = U > 0 ? D * l_aw / (U * R * R) : 0;
    let eta_diff = 0;
    if (Delta > 0) {
      if (Delta < 0.02) eta_diff = Math.max(5.784 * Delta ** (2 / 3) - 4.192 * Delta, 0);
      else if (Delta < 0.2) eta_diff = 1 - 0.819 * Math.exp(-14.63 * Delta) - 0.0976 * Math.exp(-89.22 * Delta);
      else eta_diff = 1 - 0.819 * Math.exp(-14.63 * Delta);
      eta_diff = Math.max(0, Math.min(1, eta_diff));
    }
    const eta_tot = 1 - (1 - eta_imp) * (1 - eta_sed) * (1 - eta_diff);
    const dep = pen * Math.max(0, Math.min(1, eta_tot));
    pen = Math.max(0, pen - dep);
    if (weibel_reg[i] === 0) BB += dep;
    else if (weibel_reg[i] === 1) bb += dep;
    else AI += dep;
  }

  const ET = eta_ET1 + eta_ET2;
  const total = ET + BB + bb + AI;
  const exhaled = Math.max(0, IF_inh - total);
  // For UFP: translocation to bloodstream
  const translocation = dp_um < 0.1 ? AI * 0.3 : dp_um < 0.5 ? AI * 0.05 : 0;

  return { ET, BB, bb, AI, total, exhaled, translocation, IF: IF_inh, Cc: cunninghamCc(dp), D, Vts, tau };
}

// ═══════════════════════════════════════════════════════════════
// ANATOMICAL PATHS — Bezier curves for particle flow
// ═══════════════════════════════════════════════════════════════
const BODY_W = 380;
const BODY_H = 720;
const CX = BODY_W / 2;

// Nose → Pharynx → Trachea path
const AIRWAY_PATH = [
  { x: CX - 15, y: 55 },   // nostril
  { x: CX - 10, y: 70 },   // nasal cavity
  { x: CX - 5, y: 85 },    // nasopharynx
  { x: CX, y: 100 },       // pharynx
  { x: CX, y: 120 },       // larynx
  { x: CX, y: 150 },       // trachea top
  { x: CX, y: 190 },       // trachea bottom / carina
];

// Bronchial tree paths (left and right)
const BRONCHI_L = [
  { x: CX, y: 190 },
  { x: CX - 30, y: 210 },
  { x: CX - 55, y: 235 },
  { x: CX - 70, y: 260 },
  { x: CX - 80, y: 290 },
];
const BRONCHI_R = [
  { x: CX, y: 190 },
  { x: CX + 30, y: 210 },
  { x: CX + 55, y: 235 },
  { x: CX + 70, y: 260 },
  { x: CX + 80, y: 290 },
];

// Alveolar endpoints (deep lung)
const ALVEOLI_L = [
  { x: CX - 90, y: 310 }, { x: CX - 100, y: 330 }, { x: CX - 85, y: 345 },
  { x: CX - 70, y: 355 }, { x: CX - 60, y: 340 }, { x: CX - 50, y: 320 },
];
const ALVEOLI_R = [
  { x: CX + 90, y: 310 }, { x: CX + 100, y: 330 }, { x: CX + 85, y: 345 },
  { x: CX + 70, y: 355 }, { x: CX + 60, y: 340 }, { x: CX + 50, y: 320 },
];

// Bloodstream paths (for UFP translocation)
const BLOOD_PATHS = [
  // Heart → aorta → organs
  [{ x: CX - 10, y: 280 }, { x: CX - 5, y: 320 }, { x: CX - 20, y: 380 }, { x: CX - 40, y: 430 }], // liver
  [{ x: CX - 10, y: 280 }, { x: CX + 5, y: 340 }, { x: CX + 30, y: 410 }, { x: CX + 20, y: 460 }], // kidney
  [{ x: CX - 10, y: 280 }, { x: CX, y: 250 }, { x: CX, y: 150 }, { x: CX, y: 80 }, { x: CX, y: 50 }], // brain
  [{ x: CX - 10, y: 280 }, { x: CX - 30, y: 350 }, { x: CX - 60, y: 450 }, { x: CX - 50, y: 550 }], // leg L
  [{ x: CX - 10, y: 280 }, { x: CX + 30, y: 350 }, { x: CX + 60, y: 450 }, { x: CX + 50, y: 550 }], // leg R
];

// ═══════════════════════════════════════════════════════════════
// PARTICLE CLASS
// ═══════════════════════════════════════════════════════════════
class Particle {
  constructor(dp_um, color, id) {
    this.id = id;
    this.dp_um = dp_um;
    this.dp = dp_um * 1e-6;
    this.color = color;
    this.x = CX - 15 + (Math.random() - 0.5) * 20;
    this.y = -5 - Math.random() * 30;
    this.vx = 0;
    this.vy = 0.8 + Math.random() * 0.4;
    this.phase = "inhaling"; // inhaling, deposited, translocating, exhaled
    this.depositRegion = null;
    this.pathProgress = 0;
    this.pathIndex = 0;
    this.currentPath = [...AIRWAY_PATH];
    this.opacity = 0.9;
    this.trail = [];
    this.brownianScale = Math.sqrt(diffusionCoeff(this.dp) * 1e8);
    this.size = Math.max(1.5, Math.min(6, dp_um * 1.5 + 1));
    this.deposited_at = null;
    this.age = 0;
    this.side = Math.random() > 0.5 ? "L" : "R";
    this.bloodPath = null;
    this.bloodProgress = 0;
    
    // Deposition probabilities
    const dep = computeRegionalDeposition(dp_um);
    this.dep = dep;
    const r = Math.random();
    const cumET = dep.ET;
    const cumBB = cumET + dep.BB;
    const cumbb = cumBB + dep.bb;
    const cumAI = cumbb + dep.AI;
    
    if (r < cumET) {
      this.fateRegion = "ET";
      this.fateProgress = 0.15 + Math.random() * 0.25;
    } else if (r < cumBB) {
      this.fateRegion = "BB";
      this.fateProgress = 0.5 + Math.random() * 0.2;
    } else if (r < cumbb) {
      this.fateRegion = "bb";
      this.fateProgress = 0.7 + Math.random() * 0.15;
    } else if (r < cumAI) {
      this.fateRegion = "AI";
      this.fateProgress = 0.9 + Math.random() * 0.1;
      // Check translocation
      if (dp_um < 0.1 && Math.random() < 0.3) {
        this.willTranslocate = true;
      } else if (dp_um < 0.5 && Math.random() < 0.05) {
        this.willTranslocate = true;
      }
    } else {
      this.fateRegion = "exhaled";
      this.fateProgress = 1.0;
    }

    // Build full path
    this.buildPath();
  }

  buildPath() {
    const bronchi = this.side === "L" ? BRONCHI_L : BRONCHI_R;
    const alveoli = this.side === "L" ? ALVEOLI_L : ALVEOLI_R;
    const alvTarget = alveoli[Math.floor(Math.random() * alveoli.length)];

    if (this.fateRegion === "ET") {
      this.fullPath = AIRWAY_PATH.slice(0, Math.floor(AIRWAY_PATH.length * this.fateProgress) + 1);
    } else if (this.fateRegion === "BB") {
      this.fullPath = [...AIRWAY_PATH, ...bronchi.slice(1, 3)];
    } else if (this.fateRegion === "bb") {
      this.fullPath = [...AIRWAY_PATH, ...bronchi.slice(1)];
    } else if (this.fateRegion === "AI" || this.fateRegion === "exhaled") {
      this.fullPath = [...AIRWAY_PATH, ...bronchi.slice(1), alvTarget];
    }
  }

  update(dt) {
    this.age += dt;
    
    if (this.phase === "inhaling") {
      this.pathProgress += dt * (0.4 + 0.15 * (1 / Math.max(this.dp_um, 0.01)));
      
      // Brownian motion perpendicular to flow
      this.x += (Math.random() - 0.5) * this.brownianScale * 3;
      
      // Gravity (sedimentation) — subtle downward drift for larger particles
      this.y += settlingVelocity(this.dp) * 1e4 * dt;

      if (this.pathProgress >= 1) {
        if (this.fateRegion === "exhaled") {
          this.phase = "exhaled";
          this.opacity = 0.3;
        } else {
          this.phase = "deposited";
          this.depositRegion = this.fateRegion;
          this.deposited_at = this.age;
          if (this.willTranslocate) {
            this.bloodPath = BLOOD_PATHS[Math.floor(Math.random() * BLOOD_PATHS.length)];
          }
        }
      }

      // Interpolate position along path
      const p = Math.min(this.pathProgress, 1);
      const totalLen = this.fullPath.length - 1;
      const idx = Math.min(Math.floor(p * totalLen), totalLen - 1);
      const frac = (p * totalLen) - idx;
      const a = this.fullPath[idx];
      const b = this.fullPath[Math.min(idx + 1, this.fullPath.length - 1)];
      this.x = a.x + (b.x - a.x) * frac + (Math.random() - 0.5) * this.brownianScale * 2;
      this.y = a.y + (b.y - a.y) * frac;

      // Trail
      if (this.age % 0.05 < dt) {
        this.trail.push({ x: this.x, y: this.y, age: 0 });
        if (this.trail.length > 12) this.trail.shift();
      }
    } else if (this.phase === "deposited" && this.willTranslocate && this.bloodPath) {
      // Translocation through bloodstream
      const timeSinceDeposit = this.age - this.deposited_at;
      if (timeSinceDeposit > 1.5) {
        this.phase = "translocating";
        this.bloodProgress = 0;
      }
    } else if (this.phase === "translocating" && this.bloodPath) {
      this.bloodProgress += dt * 0.25;
      if (this.bloodProgress >= 1) {
        this.phase = "deposited_systemic";
      }
      const p = Math.min(this.bloodProgress, 1);
      const totalLen = this.bloodPath.length - 1;
      const idx = Math.min(Math.floor(p * totalLen), totalLen - 1);
      const frac = (p * totalLen) - idx;
      const a = this.bloodPath[idx];
      const b = this.bloodPath[Math.min(idx + 1, this.bloodPath.length - 1)];
      this.x = a.x + (b.x - a.x) * frac;
      this.y = a.y + (b.y - a.y) * frac;
      
      this.trail.push({ x: this.x, y: this.y, age: 0 });
      if (this.trail.length > 20) this.trail.shift();
    }

    // Age trails
    this.trail.forEach(t => t.age += dt);
  }
}

// ═══════════════════════════════════════════════════════════════
// MAIN COMPONENT
// ═══════════════════════════════════════════════════════════════
export default function ParticleSimulation2D() {
  const canvasRef = useRef(null);
  const particlesRef = useRef([]);
  const animRef = useRef(null);
  const lastTimeRef = useRef(0);
  const particleIdRef = useRef(0);
  const statsRef = useRef({ ET: 0, BB: 0, bb: 0, AI: 0, exhaled: 0, translocated: 0, total: 0 });

  const [selectedBin, setSelectedBin] = useState("PM₂.₅");
  const [isRunning, setIsRunning] = useState(true);
  const [stats, setStats] = useState({ ET: 0, BB: 0, bb: 0, AI: 0, exhaled: 0, translocated: 0, total: 0 });
  const [physics, setPhysics] = useState(null);
  const [emissionRate, setEmissionRate] = useState(3);

  const binInfo = PM_BINS[selectedBin];

  useEffect(() => {
    const dep = computeRegionalDeposition(binInfo.dp_um);
    setPhysics({
      Cc: dep.Cc.toFixed(3),
      D: dep.D.toExponential(2),
      Vts: dep.Vts.toExponential(2),
      tau: dep.tau.toExponential(2),
      totalDep: (dep.total * 100).toFixed(1),
    });
  }, [selectedBin]);

  const resetSim = useCallback(() => {
    particlesRef.current = [];
    statsRef.current = { ET: 0, BB: 0, bb: 0, AI: 0, exhaled: 0, translocated: 0, total: 0 };
    setStats({ ...statsRef.current });
  }, []);

  useEffect(() => {
    resetSim();
  }, [selectedBin, resetSim]);

  // Animation loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    canvas.width = BODY_W * dpr;
    canvas.height = BODY_H * dpr;
    ctx.scale(dpr, dpr);

    let spawnAccum = 0;

    const draw = (timestamp) => {
      const dt = Math.min((timestamp - lastTimeRef.current) / 1000, 0.05);
      lastTimeRef.current = timestamp;

      if (isRunning) {
        // Spawn particles
        spawnAccum += dt * emissionRate;
        while (spawnAccum >= 1) {
          spawnAccum -= 1;
          const p = new Particle(binInfo.dp_um, binInfo.color, particleIdRef.current++);
          particlesRef.current.push(p);
          statsRef.current.total++;
        }

        // Update particles
        for (const p of particlesRef.current) {
          p.update(dt);
        }

        // Update stats periodically
        if (Math.random() < 0.05) {
          const s = { ET: 0, BB: 0, bb: 0, AI: 0, exhaled: 0, translocated: 0, total: statsRef.current.total };
          for (const p of particlesRef.current) {
            if (p.phase === "deposited" || p.phase === "deposited_systemic") {
              if (p.depositRegion) s[p.depositRegion]++;
              if (p.phase === "deposited_systemic") s.translocated++;
            }
            if (p.phase === "exhaled") s.exhaled++;
          }
          setStats(s);
        }

        // Remove old particles
        particlesRef.current = particlesRef.current.filter(p => p.age < 25);
      }

      // ═════ RENDER ═════
      ctx.clearRect(0, 0, BODY_W, BODY_H);

      // Background gradient
      const bgGrad = ctx.createLinearGradient(0, 0, 0, BODY_H);
      bgGrad.addColorStop(0, "#06060c");
      bgGrad.addColorStop(1, "#0a0a18");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, BODY_W, BODY_H);

      // ── Human body outline ──
      ctx.save();
      ctx.strokeStyle = "#1a1a3a";
      ctx.lineWidth = 1.5;
      ctx.globalAlpha = 0.6;
      
      // Head
      ctx.beginPath();
      ctx.ellipse(CX, 40, 28, 35, 0, 0, Math.PI * 2);
      ctx.stroke();
      
      // Neck
      ctx.beginPath();
      ctx.moveTo(CX - 12, 75); ctx.lineTo(CX - 12, 110);
      ctx.moveTo(CX + 12, 75); ctx.lineTo(CX + 12, 110);
      ctx.stroke();

      // Torso
      ctx.beginPath();
      ctx.moveTo(CX - 12, 110);
      ctx.lineTo(CX - 75, 140);
      ctx.lineTo(CX - 80, 200);
      ctx.lineTo(CX - 75, 370);
      ctx.lineTo(CX - 55, 400);
      ctx.lineTo(CX - 45, 410);
      ctx.moveTo(CX + 12, 110);
      ctx.lineTo(CX + 75, 140);
      ctx.lineTo(CX + 80, 200);
      ctx.lineTo(CX + 75, 370);
      ctx.lineTo(CX + 55, 400);
      ctx.lineTo(CX + 45, 410);
      ctx.stroke();

      // Pelvis
      ctx.beginPath();
      ctx.moveTo(CX - 45, 410); ctx.quadraticCurveTo(CX, 440, CX + 45, 410);
      ctx.stroke();

      // Legs
      ctx.beginPath();
      ctx.moveTo(CX - 45, 410); ctx.lineTo(CX - 50, 550); ctx.lineTo(CX - 55, 680); ctx.lineTo(CX - 45, 700);
      ctx.moveTo(CX - 35, 410); ctx.lineTo(CX - 30, 550); ctx.lineTo(CX - 25, 680); ctx.lineTo(CX - 35, 700);
      ctx.moveTo(CX + 45, 410); ctx.lineTo(CX + 50, 550); ctx.lineTo(CX + 55, 680); ctx.lineTo(CX + 45, 700);
      ctx.moveTo(CX + 35, 410); ctx.lineTo(CX + 30, 550); ctx.lineTo(CX + 25, 680); ctx.lineTo(CX + 35, 700);
      ctx.stroke();

      // Arms
      ctx.beginPath();
      ctx.moveTo(CX - 75, 140); ctx.lineTo(CX - 110, 220); ctx.lineTo(CX - 130, 320); ctx.lineTo(CX - 135, 370);
      ctx.moveTo(CX + 75, 140); ctx.lineTo(CX + 110, 220); ctx.lineTo(CX + 130, 320); ctx.lineTo(CX + 135, 370);
      ctx.stroke();
      ctx.restore();

      // ── Organs (semi-transparent) ──
      ctx.save();

      // Nasal cavity
      ctx.globalAlpha = 0.25;
      ctx.fillStyle = "#FF006E";
      ctx.beginPath();
      ctx.ellipse(CX - 8, 45, 12, 18, 0, 0, Math.PI * 2);
      ctx.fill();

      // Pharynx/Larynx
      ctx.fillStyle = "#FF006E";
      ctx.globalAlpha = 0.15;
      ctx.fillRect(CX - 8, 85, 16, 35);

      // Trachea
      ctx.fillStyle = "#3A86FF";
      ctx.globalAlpha = 0.2;
      ctx.fillRect(CX - 5, 120, 10, 70);

      // Lungs
      ctx.globalAlpha = 0.15;
      const lungGrad = ctx.createRadialGradient(CX - 55, 270, 10, CX - 55, 270, 100);
      lungGrad.addColorStop(0, "#3A86FF");
      lungGrad.addColorStop(1, "#3A86FF00");
      ctx.fillStyle = lungGrad;
      ctx.beginPath();
      ctx.ellipse(CX - 55, 270, 60, 90, 0, 0, Math.PI * 2);
      ctx.fill();

      const lungGradR = ctx.createRadialGradient(CX + 55, 270, 10, CX + 55, 270, 100);
      lungGradR.addColorStop(0, "#3A86FF");
      lungGradR.addColorStop(1, "#3A86FF00");
      ctx.fillStyle = lungGradR;
      ctx.beginPath();
      ctx.ellipse(CX + 55, 270, 60, 90, 0, 0, Math.PI * 2);
      ctx.fill();

      // Heart
      ctx.globalAlpha = 0.2;
      ctx.fillStyle = "#e63946";
      ctx.beginPath();
      ctx.ellipse(CX - 10, 280, 18, 22, 0.2, 0, Math.PI * 2);
      ctx.fill();

      // Liver
      ctx.globalAlpha = 0.15;
      ctx.fillStyle = "#a0522d";
      ctx.beginPath();
      ctx.ellipse(CX - 30, 380, 45, 25, -0.15, 0, Math.PI * 2);
      ctx.fill();

      // Kidneys
      ctx.fillStyle = "#cd5c5c";
      ctx.beginPath();
      ctx.ellipse(CX - 40, 420, 15, 20, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(CX + 40, 420, 15, 20, 0, 0, Math.PI * 2);
      ctx.fill();

      // Brain
      ctx.globalAlpha = 0.12;
      ctx.fillStyle = "#dda0dd";
      ctx.beginPath();
      ctx.ellipse(CX, 30, 22, 20, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();

      // ── Bronchial tree lines ──
      ctx.save();
      ctx.strokeStyle = "#3A86FF33";
      ctx.lineWidth = 1;
      const drawPath = (path) => {
        ctx.beginPath();
        ctx.moveTo(path[0].x, path[0].y);
        for (let i = 1; i < path.length; i++) {
          ctx.lineTo(path[i].x, path[i].y);
        }
        ctx.stroke();
      };
      drawPath(AIRWAY_PATH);
      drawPath(BRONCHI_L);
      drawPath(BRONCHI_R);
      
      // Secondary branches
      ctx.strokeStyle = "#3A86FF1a";
      for (const alv of [...ALVEOLI_L, ...ALVEOLI_R]) {
        const src = alv.x < CX ? BRONCHI_L[BRONCHI_L.length - 1] : BRONCHI_R[BRONCHI_R.length - 1];
        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(alv.x, alv.y);
        ctx.stroke();
      }

      // Blood vessels (faint)
      ctx.strokeStyle = "#e6394615";
      ctx.lineWidth = 0.8;
      for (const bp of BLOOD_PATHS) {
        drawPath(bp);
      }
      ctx.restore();

      // ── Particles ──
      for (const p of particlesRef.current) {
        if (p.y < -10 || p.y > BODY_H + 10) continue;

        ctx.save();
        
        // Trail
        if (p.trail.length > 1) {
          ctx.beginPath();
          ctx.moveTo(p.trail[0].x, p.trail[0].y);
          for (let i = 1; i < p.trail.length; i++) {
            ctx.lineTo(p.trail[i].x, p.trail[i].y);
          }
          ctx.strokeStyle = p.phase === "translocating" ? "#e6394640" : p.color + "30";
          ctx.lineWidth = p.size * 0.4;
          ctx.stroke();
        }

        // Glow
        const glowR = p.size * 3;
        const glow = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, glowR);
        glow.addColorStop(0, p.phase === "translocating" ? "#e6394640" : p.color + "40");
        glow.addColorStop(1, "transparent");
        ctx.fillStyle = glow;
        ctx.fillRect(p.x - glowR, p.y - glowR, glowR * 2, glowR * 2);

        // Particle
        let alpha = p.opacity;
        if (p.phase === "deposited" || p.phase === "deposited_systemic") {
          const timeSince = p.age - (p.deposited_at || 0);
          alpha = Math.max(0.15, p.opacity - timeSince * 0.03);
          // Pulse effect
          const pulse = 1 + Math.sin(p.age * 3) * 0.2;
          ctx.globalAlpha = alpha;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.size * pulse, 0, Math.PI * 2);
          ctx.fillStyle = p.color;
          ctx.fill();
        } else if (p.phase === "exhaled") {
          alpha = Math.max(0, 0.3 - (p.age - (p.deposited_at || p.age)) * 0.05);
          ctx.globalAlpha = alpha;
          ctx.beginPath();
          ctx.arc(p.x, p.y - (p.age * 5), p.size * 0.7, 0, Math.PI * 2);
          ctx.fillStyle = p.color + "80";
          ctx.fill();
        } else {
          ctx.globalAlpha = alpha;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
          ctx.fillStyle = p.phase === "translocating" ? "#e63946" : p.color;
          ctx.fill();
        }
        ctx.restore();
      }

      // ── Region labels ──
      ctx.save();
      ctx.font = "bold 9px 'JetBrains Mono', monospace";
      ctx.globalAlpha = 0.5;
      ctx.fillStyle = "#FF006E";
      ctx.fillText("ET", CX + 30, 55);
      ctx.fillStyle = "#3A86FF";
      ctx.fillText("BB", CX + 15, 160);
      ctx.fillStyle = "#8AC926";
      ctx.fillText("bb", CX - 50, 300);
      ctx.fillStyle = "#FFBE0B";
      ctx.fillText("AI", CX - 100, 340);
      ctx.fillStyle = "#e63946";
      ctx.fillText("♥", CX + 12, 285);
      ctx.restore();

      animRef.current = requestAnimationFrame(draw);
    };

    animRef.current = requestAnimationFrame(draw);
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [isRunning, selectedBin, emissionRate, binInfo]);

  const dep = computeRegionalDeposition(binInfo.dp_um);

  return (
    <div style={{
      background: "#06060c",
      color: "#c8c8d8",
      fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
      minHeight: "100vh",
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      padding: "12px 8px",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700;900&display=swap');
      `}</style>

      {/* Header */}
      <div style={{ textAlign: "center", marginBottom: 10 }}>
        <h1 style={{
          fontFamily: "'Outfit', sans-serif",
          fontSize: 22,
          fontWeight: 900,
          letterSpacing: "-0.5px",
          margin: 0,
          background: `linear-gradient(135deg, ${binInfo.color}, #ffffff)`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
        }}>
          Particle Inhalation Simulation
        </h1>
        <div style={{ fontSize: 10, opacity: 0.4, marginTop: 2 }}>
          ICRP 66 HRTM · Weibel Model A · Stokes-Einstein-Cunningham
        </div>
      </div>

      {/* PM Bin Toggle */}
      <div style={{
        display: "flex",
        gap: 4,
        marginBottom: 10,
        flexWrap: "wrap",
        justifyContent: "center",
      }}>
        {Object.entries(PM_BINS).map(([key, info]) => (
          <button key={key} onClick={() => setSelectedBin(key)} style={{
            padding: "6px 10px",
            borderRadius: 6,
            border: selectedBin === key ? `2px solid ${info.color}` : "1px solid #222244",
            background: selectedBin === key ? info.color + "20" : "#0c0c1a",
            color: selectedBin === key ? info.color : "#666688",
            fontFamily: "inherit",
            fontSize: 11,
            fontWeight: selectedBin === key ? 700 : 400,
            cursor: "pointer",
            transition: "all 0.2s",
            boxShadow: selectedBin === key ? `0 0 12px ${info.color}33` : "none",
          }}>
            {key}
          </button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 12, alignItems: "flex-start", flexWrap: "wrap", justifyContent: "center" }}>
        {/* Canvas */}
        <div style={{ position: "relative" }}>
          <canvas
            ref={canvasRef}
            style={{
              width: BODY_W,
              height: BODY_H,
              borderRadius: 12,
              border: `1px solid ${binInfo.color}15`,
              boxShadow: `0 0 40px ${binInfo.color}08`,
            }}
          />
        </div>

        {/* Stats Panel */}
        <div style={{
          width: 220,
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}>
          {/* Particle info */}
          <div style={{
            background: "#0c0c1a",
            borderRadius: 8,
            padding: 12,
            border: "1px solid #1a1a2e",
          }}>
            <div style={{ fontSize: 13, fontWeight: 700, color: binInfo.color, fontFamily: "'Outfit', sans-serif" }}>
              {binInfo.label} {selectedBin}
            </div>
            <div style={{ fontSize: 9, opacity: 0.5, marginTop: 2 }}>{binInfo.desc}</div>
            <div style={{ fontSize: 10, marginTop: 8, opacity: 0.7 }}>
              d<sub>ae</sub> = {binInfo.dp_um} μm
            </div>
            {physics && (
              <div style={{ fontSize: 9, marginTop: 6, lineHeight: 1.7, opacity: 0.5 }}>
                C<sub>c</sub> = {physics.Cc}<br/>
                D = {physics.D} m²/s<br/>
                V<sub>ts</sub> = {physics.Vts} m/s<br/>
                τ = {physics.tau} s
              </div>
            )}
          </div>

          {/* Regional deposition */}
          <div style={{
            background: "#0c0c1a",
            borderRadius: 8,
            padding: 12,
            border: "1px solid #1a1a2e",
          }}>
            <div style={{ fontSize: 10, fontWeight: 600, marginBottom: 8, opacity: 0.6 }}>
              PREDICTED DEPOSITION (ICRP 66)
            </div>
            {[
              { label: "Extrathoracic", val: dep.ET, color: "#FF006E" },
              { label: "Bronchial (BB)", val: dep.BB, color: "#3A86FF" },
              { label: "Bronchiolar (bb)", val: dep.bb, color: "#8AC926" },
              { label: "Alveolar (AI)", val: dep.AI, color: "#FFBE0B" },
              { label: "Exhaled", val: dep.exhaled, color: "#555577" },
            ].map(({ label, val, color }) => (
              <div key={label} style={{ marginBottom: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, marginBottom: 2 }}>
                  <span style={{ color }}>{label}</span>
                  <span style={{ opacity: 0.7 }}>{(val * 100).toFixed(1)}%</span>
                </div>
                <div style={{ height: 3, background: "#111122", borderRadius: 2, overflow: "hidden" }}>
                  <div style={{
                    width: `${val * 100}%`,
                    height: "100%",
                    background: color,
                    borderRadius: 2,
                    transition: "width 0.3s",
                  }} />
                </div>
              </div>
            ))}
            <div style={{
              fontSize: 11,
              fontWeight: 700,
              marginTop: 8,
              color: binInfo.color,
              textAlign: "center",
            }}>
              Total: {(dep.total * 100).toFixed(1)}%
            </div>
          </div>

          {/* Live counts */}
          <div style={{
            background: "#0c0c1a",
            borderRadius: 8,
            padding: 12,
            border: "1px solid #1a1a2e",
          }}>
            <div style={{ fontSize: 10, fontWeight: 600, marginBottom: 6, opacity: 0.6 }}>
              LIVE SIMULATION
            </div>
            <div style={{ fontSize: 9, lineHeight: 1.8, opacity: 0.6 }}>
              Emitted: {stats.total}<br/>
              Deposited ET: {stats.ET}<br/>
              Deposited BB: {stats.BB}<br/>
              Deposited bb: {stats.bb}<br/>
              Deposited AI: {stats.AI}<br/>
              {stats.translocated > 0 && <>Translocated: {stats.translocated}<br/></>}
              Exhaled: {stats.exhaled}
            </div>
          </div>

          {/* Controls */}
          <div style={{
            display: "flex",
            gap: 6,
          }}>
            <button onClick={() => setIsRunning(!isRunning)} style={{
              flex: 1, padding: "8px 0", borderRadius: 6,
              border: "1px solid #333355", background: "#0c0c1a",
              color: "#c8c8d8", fontFamily: "inherit", fontSize: 10,
              cursor: "pointer",
            }}>
              {isRunning ? "⏸ Pause" : "▶ Play"}
            </button>
            <button onClick={resetSim} style={{
              flex: 1, padding: "8px 0", borderRadius: 6,
              border: "1px solid #333355", background: "#0c0c1a",
              color: "#c8c8d8", fontFamily: "inherit", fontSize: 10,
              cursor: "pointer",
            }}>
              ↻ Reset
            </button>
          </div>

          {/* Emission rate */}
          <div style={{ fontSize: 9, opacity: 0.5 }}>
            <label>Emission rate: {emissionRate}/s</label>
            <input type="range" min={1} max={15} value={emissionRate}
              onChange={e => setEmissionRate(Number(e.target.value))}
              style={{ width: "100%", marginTop: 4 }}
            />
          </div>

          {/* Mechanism note */}
          <div style={{
            fontSize: 8,
            opacity: 0.3,
            lineHeight: 1.5,
            marginTop: 4,
          }}>
            {binInfo.dp_um < 0.1 ? 
              "Dominant mechanism: Brownian diffusion. UFPs can translocate through alveolar epithelium into systemic circulation." :
            binInfo.dp_um < 1 ?
              "Deposition minimum zone. Low impaction (small Stk), low sedimentation (small Vts), moderate diffusion." :
            binInfo.dp_um < 3 ?
              "Sedimentation becomes significant. Gravitational settling in small airways and alveolar ducts." :
              "Dominant mechanism: Inertial impaction at bifurcations. Large Stokes number → high ET deposition."
            }
          </div>
        </div>
      </div>
    </div>
  );
}
