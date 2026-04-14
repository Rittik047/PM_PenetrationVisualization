"""
Particle Deposition Simulation Engine
======================================
Implements the ICRP 66 Human Respiratory Tract Model (HRTM) with
semi-empirical deposition efficiency equations derived from:
- Stokes number (impaction)
- Sedimentation parameter (gravitational settling)
- Diffusion parameter (Brownian motion)
- Interception (for fibrous particles, simplified here)

Key references:
- ICRP Publication 66 (1994) - Human Respiratory Tract Model
- Hinds, W.C. (1999) - Aerosol Technology, 2nd Ed.
- Hofmann, W. (2011) - J. Aerosol Sci. 42, 693-724
- Longest, P.W. & Holbrook, L.T. (2012) - J. Aerosol Sci. 45, 1-17

Author: Simulation for research/educational purposes
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import json


# =============================================================================
# Physical Constants
# =============================================================================
BOLTZMANN_K = 1.380649e-23      # J/K
GRAVITY = 9.80665               # m/s^2
AIR_VISCOSITY_37C = 1.89e-5     # Pa·s at 37°C (body temp)
AIR_DENSITY_37C = 1.125         # kg/m^3 at 37°C, 100% RH
PARTICLE_DENSITY_DEFAULT = 1000 # kg/m^3 (unit density for aerodynamic diameter)
MEAN_FREE_PATH_37C = 6.87e-8   # m at 37°C


# =============================================================================
# Lung Morphometry (Weibel Model A, symmetric bifurcation)
# =============================================================================
@dataclass
class AirwayGeneration:
    """Single generation of the Weibel lung model."""
    generation: int
    num_airways: int
    diameter: float         # m
    length: float           # m
    branching_angle: float  # radians
    region: str             # ET, BB, bb, AI

    @property
    def cross_section_area(self) -> float:
        return np.pi * (self.diameter / 2) ** 2

    @property
    def total_cross_section(self) -> float:
        return self.num_airways * self.cross_section_area

    @property
    def volume(self) -> float:
        return self.num_airways * self.cross_section_area * self.length


def build_weibel_morphometry() -> List[AirwayGeneration]:
    """
    Weibel Model A symmetric morphometry (24 generations).
    Data from Weibel (1963) and ICRP 66 (1994).
    Diameters and lengths in meters.
    """
    # [generation, num_airways, diameter_mm, length_mm, angle_deg, region]
    weibel_data = [
        (0,  1,       18.0,   120.0,  0,    'BB'),   # Trachea
        (1,  2,       12.2,    47.6,  35,   'BB'),   # Main bronchi
        (2,  4,        8.3,    19.0,  30,   'BB'),
        (3,  8,        5.6,    7.6,   25,   'BB'),
        (4,  16,       4.5,    12.7,  22,   'BB'),   # Lobar bronchi
        (5,  32,       3.5,    10.7,  20,   'BB'),
        (6,  64,       2.8,    9.0,   18,   'BB'),
        (7,  128,      2.3,    7.6,   17,   'BB'),
        (8,  256,      1.86,   6.4,   16,   'bb'),   # Bronchioles
        (9,  512,      1.54,   5.4,   15,   'bb'),
        (10, 1024,     1.30,   4.6,   14,   'bb'),
        (11, 2048,     1.09,   3.9,   13,   'bb'),
        (12, 4096,     0.95,   3.3,   12,   'bb'),
        (13, 8192,     0.82,   2.7,   11,   'bb'),
        (14, 16384,    0.74,   2.3,   10,   'bb'),
        (15, 32768,    0.66,   2.0,   9.5,  'bb'),
        (16, 65536,    0.60,   1.65,  9.0,  'bb'),   # Terminal bronchioles
        (17, 131072,   0.54,   1.41,  8.5,  'AI'),   # Respiratory bronchioles
        (18, 262144,   0.50,   1.17,  8.0,  'AI'),
        (19, 524288,   0.47,   0.99,  7.5,  'AI'),
        (20, 1048576,  0.45,   0.83,  7.0,  'AI'),   # Alveolar ducts
        (21, 2097152,  0.43,   0.70,  6.5,  'AI'),
        (22, 4194304,  0.41,   0.59,  6.0,  'AI'),
        (23, 8388608,  0.41,   0.50,  5.5,  'AI'),   # Alveolar sacs
    ]

    airways = []
    for gen, n, d_mm, l_mm, angle_deg, region in weibel_data:
        airways.append(AirwayGeneration(
            generation=gen,
            num_airways=n,
            diameter=d_mm * 1e-3,
            length=l_mm * 1e-3,
            branching_angle=np.radians(angle_deg),
            region=region
        ))
    return airways


# =============================================================================
# Particle Physics
# =============================================================================
def cunningham_correction(dp: float, lambda_mfp: float = MEAN_FREE_PATH_37C) -> float:
    """
    Cunningham slip correction factor.
    Cc = 1 + (2λ/dp)[A1 + A2·exp(-A3·dp/λ)]

    Allen & Raabe (1985) coefficients.
    """
    Kn = 2 * lambda_mfp / dp  # Knudsen number
    A1, A2, A3 = 1.142, 0.558, 0.999
    Cc = 1 + Kn * (A1 + A2 * np.exp(-A3 / Kn))
    return Cc


def particle_diffusion_coefficient(dp: float, T: float = 310.15) -> float:
    """
    Stokes-Einstein diffusion coefficient with Cunningham correction.
    D = kT·Cc / (3π·μ·dp)
    """
    Cc = cunningham_correction(dp)
    D = (BOLTZMANN_K * T * Cc) / (3 * np.pi * AIR_VISCOSITY_37C * dp)
    return D


def settling_velocity(dp: float, rho_p: float = PARTICLE_DENSITY_DEFAULT) -> float:
    """
    Terminal settling velocity (Stokes regime).
    Vts = ρp·dp²·g·Cc / (18·μ)
    """
    Cc = cunningham_correction(dp)
    Vts = (rho_p * dp**2 * GRAVITY * Cc) / (18 * AIR_VISCOSITY_37C)
    return Vts


def relaxation_time(dp: float, rho_p: float = PARTICLE_DENSITY_DEFAULT) -> float:
    """
    Particle relaxation time.
    τ = ρp·dp²·Cc / (18·μ)
    """
    Cc = cunningham_correction(dp)
    tau = (rho_p * dp**2 * Cc) / (18 * AIR_VISCOSITY_37C)
    return tau


# =============================================================================
# Regional Deposition Efficiencies
# =============================================================================
def extrathoracic_deposition(dp: float, Q: float = 3.33e-4) -> Dict[str, float]:
    """
    Extrathoracic (ET) deposition: nose/mouth, pharynx, larynx.
    Uses ICRP 66 semi-empirical fits.

    Parameters
    ----------
    dp : float - aerodynamic diameter (m)
    Q  : float - inspiratory flow rate (m³/s), default ~20 L/min

    Returns dict with ET1 (anterior nose) and ET2 (posterior nose to larynx).
    """
    # Convert to μm for empirical formulas
    dp_um = dp * 1e6
    Q_lpm = Q * 6e4  # L/min

    # ICRP 66 inhalability convention (modified from Vincent & Mark 1982)
    # IF = 1 - 0.5(1 - 1/(7.6e-4·da² + 1)) for calm air
    IF_inhal = 1.0 - 0.5 * (1.0 - 1.0 / (7.6e-4 * dp_um**2 + 1.0))
    IF_inhal = np.clip(IF_inhal, 0, 1)

    # ET1: anterior nasal passage
    # η_ET1 = IF × 0.5 × (1 - exp(-0.00035·da²·Q))
    da2Q = dp_um**2 * Q_lpm
    eta_ET1 = IF_inhal * 0.5 * (1.0 - np.exp(-3.5e-4 * da2Q))

    # ET2: posterior nasal to larynx
    # Impaction + diffusion terms
    eta_imp = IF_inhal * (1.0 - eta_ET1) * (1.0 / (1.0 + np.exp(6.84 + 1.183 * np.log(da2Q))))
    # Diffusion in ET2
    D = particle_diffusion_coefficient(dp)
    eta_diff_ET2 = IF_inhal * 0.5 * (D / 1e-4)**0.5  # simplified
    eta_diff_ET2 = np.clip(eta_diff_ET2, 0, 0.15)

    eta_ET2 = np.clip(eta_imp + eta_diff_ET2, 0, 1.0 - eta_ET1)

    return {
        'inhalability': float(IF_inhal),
        'ET1': float(np.clip(eta_ET1, 0, 1)),
        'ET2': float(np.clip(eta_ET2, 0, 1)),
    }


def airway_deposition_efficiency(
    airway: AirwayGeneration,
    dp: float,
    flow_rate: float,
    rho_p: float = PARTICLE_DENSITY_DEFAULT,
    breathing_period: float = 5.0,
) -> Dict[str, float]:
    """
    Deposition efficiency in a single airway generation via three mechanisms:

    1. Impaction (Stokes number):
       Stk = ρp·dp²·Cc·U / (18·μ·D_airway)
       η_imp = 1 - (2/π)·arccos(θ·Stk) for θ·Stk < 1

    2. Sedimentation:
       η_sed = 1 - exp(-4·g·Cc·ρp·dp²·L·cos(φ) / (9·π·μ·D_airway·U))

    3. Diffusion (Ingham 1975):
       Δ = D·L / (U·R²)
       η_diff from Ingham analytical solution

    Parameters
    ----------
    airway : AirwayGeneration
    dp : float - particle aerodynamic diameter (m)
    flow_rate : float - total inspiratory flow (m³/s)
    rho_p : float - particle density
    breathing_period : float - full breath cycle (s)
    """
    D_airway = airway.diameter
    L = airway.length
    R = D_airway / 2
    theta = airway.branching_angle
    n = airway.num_airways

    # Flow velocity in this generation
    U = flow_rate / airway.total_cross_section
    Re = AIR_DENSITY_37C * U * D_airway / AIR_VISCOSITY_37C

    # --- Impaction ---
    tau = relaxation_time(dp, rho_p)
    Stk = tau * U / D_airway

    if theta > 0 and Stk > 0:
        x = theta * Stk
        if x < 1:
            eta_imp = 1.0 - (2.0 / np.pi) * np.arccos(x)
        else:
            eta_imp = 1.0
    else:
        eta_imp = 0.0

    # --- Sedimentation ---
    Vts = settling_velocity(dp, rho_p)
    # Average angle from vertical ~ 45° for most airways
    phi = np.pi / 4  # mean gravitational angle
    # Residence time
    t_res = L / max(U, 1e-10)
    # Sedimentation parameter
    sed_param = (Vts * t_res * np.cos(phi)) / D_airway
    eta_sed = 1.0 - np.exp(-4.0 * sed_param / np.pi)

    # --- Diffusion (Ingham 1975 for parabolic flow) ---
    D_diff = particle_diffusion_coefficient(dp)
    Delta = D_diff * L / (U * R**2) if U > 0 else 0

    if Delta > 0:
        if Delta < 0.02:
            # Developing BL approximation
            eta_diff = 5.784 * Delta**(2/3) - 4.192 * Delta - 1.7 * Delta**(4/3)
            eta_diff = max(eta_diff, 0)
        elif Delta < 0.2:
            # Ingham series
            eta_diff = 1.0 - 0.819 * np.exp(-14.63 * Delta) \
                           - 0.0976 * np.exp(-89.22 * Delta) \
                           - 0.0325 * np.exp(-228.0 * Delta)
        else:
            eta_diff = 1.0 - 0.819 * np.exp(-14.63 * Delta)
        eta_diff = np.clip(eta_diff, 0, 1)
    else:
        eta_diff = 0.0

    # Combined deposition (independent mechanisms, Lippmann 1977):
    # η_total = 1 - (1-η_imp)(1-η_sed)(1-η_diff)
    eta_total = 1.0 - (1.0 - eta_imp) * (1.0 - eta_sed) * (1.0 - eta_diff)
    eta_total = np.clip(eta_total, 0, 1)

    return {
        'impaction': float(eta_imp),
        'sedimentation': float(eta_sed),
        'diffusion': float(eta_diff),
        'total': float(eta_total),
        'reynolds': float(Re),
        'stokes': float(Stk),
        'velocity': float(U),
        'residence_time': float(t_res),
    }


# =============================================================================
# Full Lung Deposition Model
# =============================================================================
@dataclass
class BreathingScenario:
    """Breathing parameters."""
    name: str
    tidal_volume: float      # m³
    breathing_freq: float    # breaths/min
    insp_fraction: float     # fraction of cycle that is inspiration

    @property
    def minute_ventilation(self) -> float:
        return self.tidal_volume * self.breathing_freq

    @property
    def mean_insp_flow(self) -> float:
        """Mean inspiratory flow rate (m³/s)."""
        period = 60.0 / self.breathing_freq
        t_insp = period * self.insp_fraction
        return self.tidal_volume / t_insp

    @property
    def breathing_period(self) -> float:
        return 60.0 / self.breathing_freq


# Standard scenarios from ICRP 66
BREATHING_SCENARIOS = {
    'sitting': BreathingScenario('Sitting/resting', 7.5e-4, 12, 0.42),
    'light_exercise': BreathingScenario('Light exercise', 1.25e-3, 20, 0.42),
    'heavy_exercise': BreathingScenario('Heavy exercise', 2.5e-3, 26, 0.42),
    'sleeping': BreathingScenario('Sleeping', 6.25e-4, 12, 0.42),
}


# PM size bins
PM_SIZE_BINS = {
    'PM0.1':  {'label': 'Ultrafine (PM₀.₁)',   'range': (0.001, 0.1),  'representative': 0.05,  'color': '#FF006E'},
    'PM0.5':  {'label': 'Fine (PM₀.₅)',         'range': (0.1, 0.5),    'representative': 0.3,   'color': '#FB5607'},
    'PM1.0':  {'label': 'Fine (PM₁.₀)',         'range': (0.5, 1.0),    'representative': 0.7,   'color': '#FFBE0B'},
    'PM2.5':  {'label': 'Fine (PM₂.₅)',         'range': (1.0, 2.5),    'representative': 1.5,   'color': '#8AC926'},
    'PM4.0':  {'label': 'Respirable (PM₄.₀)',   'range': (2.5, 4.0),    'representative': 3.0,   'color': '#1982C4'},
    'PM10':   {'label': 'Coarse (PM₁₀)',        'range': (4.0, 10.0),   'representative': 7.0,   'color': '#6A4C93'},
}


def compute_full_deposition(
    dp_um: float,
    scenario: str = 'sitting',
    rho_p: float = PARTICLE_DENSITY_DEFAULT,
    n_sizes: int = 1,
) -> Dict:
    """
    Compute regional deposition fractions for the full respiratory tract.

    Parameters
    ----------
    dp_um : float - particle aerodynamic diameter in MICROMETERS
    scenario : str - breathing scenario key
    rho_p : float - particle material density (kg/m³)

    Returns
    -------
    Dict with regional and generation-resolved deposition data.
    """
    dp = dp_um * 1e-6  # convert to meters
    breath = BREATHING_SCENARIOS[scenario]
    Q = breath.mean_insp_flow

    airways = build_weibel_morphometry()

    # Extrathoracic
    et = extrathoracic_deposition(dp, Q)
    fraction_entering_lungs = et['inhalability'] * (1 - et['ET1'] - et['ET2'])

    # Track penetration through each generation
    penetration = fraction_entering_lungs
    generation_data = []
    regional_deposition = {'ET1': et['ET1'] * et['inhalability'],
                           'ET2': et['ET2'] * et['inhalability'],
                           'BB': 0.0, 'bb': 0.0, 'AI': 0.0}

    cumulative_deposited = et['ET1'] * et['inhalability'] + et['ET2'] * et['inhalability']

    for aw in airways:
        dep = airway_deposition_efficiency(aw, dp, Q, rho_p, breath.breathing_period)
        deposited_here = penetration * dep['total']
        penetration -= deposited_here

        # Ensure non-negative
        penetration = max(penetration, 0)
        deposited_here = max(deposited_here, 0)

        regional_deposition[aw.region] += deposited_here
        cumulative_deposited += deposited_here

        generation_data.append({
            'generation': aw.generation,
            'region': aw.region,
            'diameter_mm': aw.diameter * 1e3,
            'length_mm': aw.length * 1e3,
            'num_airways': aw.num_airways,
            'deposition_fraction': float(deposited_here),
            'cumulative_deposition': float(cumulative_deposited),
            'penetration': float(penetration),
            'efficiency': dep,
        })

    # Exhaled fraction
    exhaled = max(0, et['inhalability'] - cumulative_deposited)

    total_lung = regional_deposition['BB'] + regional_deposition['bb'] + regional_deposition['AI']

    return {
        'particle_diameter_um': dp_um,
        'scenario': scenario,
        'scenario_name': breath.name,
        'flow_rate_lpm': Q * 6e4,
        'tidal_volume_ml': breath.tidal_volume * 1e6,
        'inhalability': et['inhalability'],
        'regional_deposition': {k: float(v) for k, v in regional_deposition.items()},
        'total_deposition': float(cumulative_deposited),
        'total_lung_deposition': float(total_lung),
        'exhaled_fraction': float(exhaled),
        'generation_data': generation_data,
        'physics': {
            'cunningham_Cc': float(cunningham_correction(dp)),
            'diffusion_coeff_m2s': float(particle_diffusion_coefficient(dp)),
            'settling_velocity_ms': float(settling_velocity(dp, rho_p)),
            'relaxation_time_s': float(relaxation_time(dp, rho_p)),
            'knudsen_number': float(2 * MEAN_FREE_PATH_37C / dp),
        }
    }


def compute_size_sweep(
    dp_range_um: Tuple[float, float] = (0.001, 20.0),
    n_points: int = 200,
    scenario: str = 'sitting',
) -> Dict:
    """Compute deposition across a range of particle sizes."""
    diameters = np.logspace(np.log10(dp_range_um[0]), np.log10(dp_range_um[1]), n_points)

    results = {
        'diameters_um': diameters.tolist(),
        'ET1': [], 'ET2': [], 'BB': [], 'bb': [], 'AI': [],
        'total': [], 'total_lung': [], 'exhaled': [],
    }

    for dp_um in diameters:
        r = compute_full_deposition(dp_um, scenario)
        for region in ['ET1', 'ET2', 'BB', 'bb', 'AI']:
            results[region].append(r['regional_deposition'][region])
        results['total'].append(r['total_deposition'])
        results['total_lung'].append(r['total_lung_deposition'])
        results['exhaled'].append(r['exhaled_fraction'])

    return results


def compute_all_pm_bins(scenario: str = 'sitting') -> Dict:
    """Compute deposition for all PM size bins."""
    bin_results = {}
    for bin_key, bin_info in PM_SIZE_BINS.items():
        dp_um = bin_info['representative']
        result = compute_full_deposition(dp_um, scenario)
        result['bin_info'] = bin_info
        bin_results[bin_key] = result
    return bin_results


# =============================================================================
# Export for visualization
# =============================================================================
def generate_visualization_data(scenario: str = 'sitting') -> Dict:
    """Generate complete dataset for the interactive visualization."""
    sweep = compute_size_sweep(scenario=scenario)
    bins = compute_all_pm_bins(scenario=scenario)

    # Simplify bin data for JSON
    bin_summary = {}
    for k, v in bins.items():
        gen_simplified = []
        for g in v['generation_data']:
            gen_simplified.append({
                'generation': g['generation'],
                'region': g['region'],
                'deposition_fraction': g['deposition_fraction'],
                'cumulative_deposition': g['cumulative_deposition'],
                'penetration': g['penetration'],
                'impaction': g['efficiency']['impaction'],
                'sedimentation': g['efficiency']['sedimentation'],
                'diffusion': g['efficiency']['diffusion'],
                'velocity': g['efficiency']['velocity'],
                'reynolds': g['efficiency']['reynolds'],
            })
        bin_summary[k] = {
            'particle_diameter_um': v['particle_diameter_um'],
            'label': v['bin_info']['label'],
            'color': v['bin_info']['color'],
            'regional_deposition': v['regional_deposition'],
            'total_deposition': v['total_deposition'],
            'total_lung_deposition': v['total_lung_deposition'],
            'exhaled_fraction': v['exhaled_fraction'],
            'physics': v['physics'],
            'generation_data': gen_simplified,
        }

    return {
        'sweep': sweep,
        'bins': bin_summary,
        'scenario': scenario,
        'scenario_name': BREATHING_SCENARIOS[scenario].name,
    }


if __name__ == '__main__':
    # Generate data for all scenarios
    for scenario_key in BREATHING_SCENARIOS:
        data = generate_visualization_data(scenario_key)
        with open(f'deposition_data_{scenario_key}.json', 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Generated data for {scenario_key}: "
              f"{len(data['sweep']['diameters_um'])} sweep points, "
              f"{len(data['bins'])} PM bins")

    # Quick validation print
    for bin_key in PM_SIZE_BINS:
        r = compute_full_deposition(PM_SIZE_BINS[bin_key]['representative'], 'sitting')
        print(f"\n{bin_key} (d={r['particle_diameter_um']:.3f} μm):")
        print(f"  Total deposition: {r['total_deposition']:.3f}")
        print(f"  ET: {r['regional_deposition']['ET1'] + r['regional_deposition']['ET2']:.3f}")
        print(f"  BB+bb: {r['regional_deposition']['BB'] + r['regional_deposition']['bb']:.3f}")
        print(f"  AI: {r['regional_deposition']['AI']:.3f}")
        print(f"  Exhaled: {r['exhaled_fraction']:.3f}")
        print(f"  Cc={r['physics']['cunningham_Cc']:.2f}, "
              f"D={r['physics']['diffusion_coeff_m2s']:.2e}, "
              f"Vts={r['physics']['settling_velocity_ms']:.2e}")
