"""Pure-numpy degradation kernels for all three cumulative models.

Every function operates on arrays and maps directly to a physics equation.
No pandas, no PySpark — only numpy for testability and performance.

Grouped by model:
    A. Corrosion metal loss (Feliu power-law)
    B. Wood pole decay (Leicester model)
    C. Thermal conductor aging (annealing + connector fatigue)
    D. Shared: probabilistic remaining life, inspection priority
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ═══════════════════════════════════════════════════════════════════════════
# A. Corrosion Metal Loss
# ═══════════════════════════════════════════════════════════════════════════


def corrosion_first_year_rate(
    tow_mean: NDArray[np.float64],
    chloride_norm: NDArray[np.float64],
    sulfur_norm: NDArray[np.float64],
    marine_exposure: NDArray[np.float64],
    temperature_mean_c: NDArray[np.float64],
    k_base: float = 15.0,
    tow_exp: float = 0.8,
    cl_scale: float = 2.5,
    s_scale: float = 0.8,
    marine_amp: float = 1.8,
    temp_ref: float = 20.0,
    temp_sens: float = 0.03,
) -> NDArray[np.float64]:
    """Compute the first-year corrosion rate A (μm/year).

    A = k_base * TOW^tow_exp * (1 + cl_scale*Cl + s_scale*S)
        * (1 + (marine_amp-1)*M) * exp(temp_sens*(T-T_ref))

    Args:
        tow_mean: Mean annual time-of-wetness fraction [0,1].
        chloride_norm: Normalized chloride loading [0,1].
        sulfur_norm: Normalized sulfur loading [0,1].
        marine_exposure: Marine exposure index [0,1].
        temperature_mean_c: Mean annual temperature (°C).

    Returns:
        First-year corrosion rate A (μm/year).
    """
    tow_factor = np.power(np.clip(tow_mean, 0.01, 1.0), tow_exp)
    chem_factor = 1.0 + cl_scale * np.clip(chloride_norm, 0, 1) + s_scale * np.clip(sulfur_norm, 0, 1)
    marine_factor = 1.0 + (marine_amp - 1.0) * np.clip(marine_exposure, 0, 1)
    temp_factor = np.exp(temp_sens * (temperature_mean_c - temp_ref))

    return np.maximum(k_base * tow_factor * chem_factor * marine_factor * temp_factor, 0.1)


def corrosion_cumulative_loss(
    first_year_rate: NDArray[np.float64],
    age_years: NDArray[np.float64],
    n_exponent: float = 0.65,
) -> NDArray[np.float64]:
    """Feliu power-law cumulative metal loss.

    D(t) = A * t^n

    Args:
        first_year_rate: A (μm/year), from :func:`corrosion_first_year_rate`.
        age_years: Asset age in years.
        n_exponent: Power-law time exponent (0.5–0.9 typical).

    Returns:
        Cumulative metal loss (μm).
    """
    return first_year_rate * np.power(np.maximum(age_years, 0.0), n_exponent)


def corrosion_daily_rate(
    tow_daily: NDArray[np.float64],
    chloride_daily: NDArray[np.float64],
    marine_exposure: float,
    temperature_c: NDArray[np.float64],
    k_base: float = 15.0,
    cl_scale: float = 2.5,
    marine_amp: float = 1.8,
    temp_ref: float = 20.0,
    temp_sens: float = 0.03,
) -> NDArray[np.float64]:
    """Instantaneous daily corrosion rate (μm/year equivalent).

    Used for time-resolved tracking of how fast corrosion is progressing
    on any given day. Divide by 365 for μm/day.
    """
    tow_f = np.clip(tow_daily, 0.0, 1.0)
    cl_f = 1.0 + cl_scale * np.clip(chloride_daily, 0, 1)
    marine_f = 1.0 + (marine_amp - 1.0) * np.clip(marine_exposure, 0, 1)
    temp_f = np.exp(temp_sens * (temperature_c - temp_ref))
    return np.maximum(k_base * tow_f * cl_f * marine_f * temp_f, 0.0)


# ═══════════════════════════════════════════════════════════════════════════
# B. Wood Pole Decay
# ═══════════════════════════════════════════════════════════════════════════


def wood_moisture_factor(
    saturation_ratio: NDArray[np.float64],
    optimal: float = 0.6,
    sigma: float = 0.20,
) -> NDArray[np.float64]:
    """Bell-shaped moisture factor: peaks at optimal, drops at full saturation
    (fungi need oxygen) and at dry conditions.

    f_moisture = exp(-(θ - θ_opt)² / (2σ²))
    """
    return np.exp(-((saturation_ratio - optimal) ** 2) / (2 * sigma ** 2))


def wood_temperature_factor(
    temperature_c: NDArray[np.float64],
    optimal: float = 28.0,
    sigma: float = 10.0,
    floor: float = 5.0,
) -> NDArray[np.float64]:
    """Bell-shaped temperature factor: peaks at fungal optimum (~28°C),
    drops at cold temperatures, zero below floor.

    f_temp = exp(-(T - T_opt)² / (2σ²)) * gate(T > floor)
    """
    bell = np.exp(-((temperature_c - optimal) ** 2) / (2 * sigma ** 2))
    return np.where(temperature_c > floor, bell, 0.0)


def wood_preservative_factor(
    age_years: NDArray[np.float64],
    retention_initial: float = 0.95,
    half_life_years: float = 25.0,
) -> NDArray[np.float64]:
    """Preservative effectiveness decay over time.

    f_preservative(age) = 1 - retention * exp(-age * ln2 / half_life)

    Returns a value from ~0.05 (freshly treated) to ~1.0 (fully depleted).
    """
    retention = retention_initial * np.exp(-age_years * np.log(2) / half_life_years)
    return np.clip(1.0 - retention, 0.05, 1.0)


def wood_daily_decay_rate(
    saturation_ratio: NDArray[np.float64],
    temperature_c: NDArray[np.float64],
    age_years: NDArray[np.float64],
    k_base: float = 3.5,
    moisture_optimal: float = 0.6,
    moisture_sigma: float = 0.20,
    temp_optimal: float = 28.0,
    temp_sigma: float = 10.0,
    temp_floor: float = 5.0,
    retention_initial: float = 0.95,
    half_life: float = 25.0,
    soil_ph: float = 6.0,
    ph_sensitivity: float = 0.15,
) -> NDArray[np.float64]:
    """Daily wood decay rate (mm/year equivalent).

    r(x,t) = k_base * f_moisture * f_temp * f_preservative * f_pH
    """
    f_m = wood_moisture_factor(saturation_ratio, moisture_optimal, moisture_sigma)
    f_t = wood_temperature_factor(temperature_c, temp_optimal, temp_sigma, temp_floor)
    f_p = wood_preservative_factor(age_years, retention_initial, half_life)
    f_ph = 1.0 + ph_sensitivity * np.maximum(7.0 - soil_ph, 0.0)
    return np.maximum(k_base * f_m * f_t * f_p * f_ph, 0.0)


def wood_cumulative_shell_loss(
    daily_rates_mm_per_year: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Integrate daily rates into cumulative shell loss (mm).

    Each day contributes rate/365 mm.
    """
    return np.cumsum(daily_rates_mm_per_year / 365.0)


def wood_remaining_shell(
    cumulative_loss_mm: NDArray[np.float64],
    original_diameter_mm: float = 240.0,
) -> NDArray[np.float64]:
    """Remaining shell thickness (mm) = original_radius - cumulative_loss.

    Shell loss is radial (from outside in), so remaining shell =
    original_radius - loss, floored at 0.
    """
    original_radius = original_diameter_mm / 2.0
    return np.maximum(original_radius - cumulative_loss_mm, 0.0)


# ═══════════════════════════════════════════════════════════════════════════
# C. Thermal Conductor Aging
# ═══════════════════════════════════════════════════════════════════════════


def conductor_temperature_proxy(
    ambient_c: NDArray[np.float64],
    solar_gain: float = 15.0,
    load_gain: float = 10.0,
) -> NDArray[np.float64]:
    """Approximate conductor temperature from ambient.

    T_cond ≈ T_ambient + solar_gain + load_gain
    """
    return ambient_c + solar_gain + load_gain


def annealing_daily_damage(
    conductor_temp_c: NDArray[np.float64],
    onset_c: float = 90.0,
    rate_pct_per_1000h: float = 2.0,
) -> NDArray[np.float64]:
    """Daily annealing damage (% strength loss per day).

    Damage occurs only when T_conductor > onset.
    For each day above onset, assume the conductor spends ~8 hours
    (peak loading period) at that temperature.

    damage_per_day = (hours_above / 1000) * rate_pct_per_1000h
    """
    hours_above = np.where(conductor_temp_c > onset_c, 8.0, 0.0)
    return hours_above / 1000.0 * rate_pct_per_1000h


def cumulative_annealing_loss(
    daily_damages: NDArray[np.float64],
    max_loss_pct: float = 30.0,
) -> NDArray[np.float64]:
    """Cumulative tensile strength loss from annealing (%).

    Asymptotically bounded by max_loss_pct.
    """
    raw = np.cumsum(daily_damages)
    return np.minimum(raw, max_loss_pct)


def connector_fatigue_daily(
    diurnal_range_c: NDArray[np.float64],
    delta_t_ref: float = 30.0,
    exponent: float = 1.3,
    cycles_to_failure: float = 15000.0,
) -> NDArray[np.float64]:
    """Daily connector fatigue damage fraction (Miner's rule).

    damage_per_cycle = (ΔT / ΔT_ref)^m / N_f

    Each day = 1 thermal cycle.
    """
    normalized = np.clip(diurnal_range_c / delta_t_ref, 0.0, 3.0)
    return np.power(normalized, exponent) / cycles_to_failure


def cumulative_fatigue_damage(
    daily_damages: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Cumulative Miner's damage index. Failure when D ≥ 1.0."""
    return np.cumsum(daily_damages)


def thermal_combined_capacity_loss(
    annealing_pct: NDArray[np.float64],
    fatigue_fraction: NDArray[np.float64],
    anneal_weight: float = 0.6,
    fatigue_weight: float = 0.4,
) -> NDArray[np.float64]:
    """Combined capacity loss fraction [0,1] from annealing + fatigue.

    capacity_loss = w_a * (anneal/100) + w_f * min(fatigue, 1)
    """
    a = np.clip(annealing_pct / 100.0, 0.0, 1.0)
    f = np.clip(fatigue_fraction, 0.0, 1.0)
    return np.clip(anneal_weight * a + fatigue_weight * f, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════
# D. Shared: Probabilistic remaining life + inspection priority
# ═══════════════════════════════════════════════════════════════════════════


def remaining_life_deterministic(
    current_damage: float,
    current_rate: float,
    threshold: float,
) -> float:
    """Simple linear extrapolation of remaining life (years).

    years = (threshold - current_damage) / current_rate
    """
    if current_rate <= 0.0 or current_damage >= threshold:
        return 0.0
    return (threshold - current_damage) / current_rate


def remaining_life_probabilistic(
    current_damage: float,
    annual_rate_mean: float,
    annual_rate_cv: float,
    threshold: float,
    n_samples: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Monte Carlo remaining life distribution.

    Samples from a lognormal rate distribution and computes the year
    at which each sample path crosses the threshold.

    Returns:
        Dict with keys: mean, p10, p25, p50, p75, p90.
    """
    rng = np.random.default_rng(seed)
    if annual_rate_mean <= 0 or current_damage >= threshold:
        return {"mean": 0.0, "p10": 0.0, "p25": 0.0,
                "p50": 0.0, "p75": 0.0, "p90": 0.0}

    sigma = np.sqrt(np.log(1 + annual_rate_cv ** 2))
    mu = np.log(annual_rate_mean) - 0.5 * sigma ** 2
    rates = rng.lognormal(mu, sigma, n_samples)

    remaining = (threshold - current_damage) / np.maximum(rates, 1e-6)
    remaining = np.clip(remaining, 0, 200)  # cap at 200 years

    return {
        "mean": float(np.mean(remaining)),
        "p10": float(np.percentile(remaining, 10)),
        "p25": float(np.percentile(remaining, 25)),
        "p50": float(np.percentile(remaining, 50)),
        "p75": float(np.percentile(remaining, 75)),
        "p90": float(np.percentile(remaining, 90)),
    }


def threshold_exceedance_probability(
    current_damage: float,
    annual_rate_mean: float,
    annual_rate_cv: float,
    threshold: float,
    horizon_years: float,
    n_samples: int = 500,
    seed: int = 42,
) -> float:
    """P(damage > threshold at time t + horizon).

    Samples from a lognormal rate distribution and checks how many
    paths cross the threshold within the horizon.
    """
    rng = np.random.default_rng(seed)
    if annual_rate_mean <= 0:
        return 0.0
    if current_damage >= threshold:
        return 1.0

    sigma = np.sqrt(np.log(1 + annual_rate_cv ** 2))
    mu = np.log(annual_rate_mean) - 0.5 * sigma ** 2
    rates = rng.lognormal(mu, sigma, n_samples)

    future_damage = current_damage + rates * horizon_years
    return float(np.mean(future_damage > threshold))


def inspection_priority(
    damage_fraction: float,
    rate_percentile: float,
    age_fraction: float,
    env_severity: float,
    w_state: float = 0.35,
    w_rate: float = 0.30,
    w_age: float = 0.20,
    w_env: float = 0.15,
) -> float:
    """Compute a [0,1] inspection priority score.

    Args:
        damage_fraction: current_damage / threshold (0 = new, 1 = at threshold).
        rate_percentile: where this asset's rate sits in the population (0-1).
        age_fraction: age / expected_life (0 = new, 1 = at design life).
        env_severity: environmental severity index (0-1).

    Returns:
        Inspection priority score [0, 1].
    """
    score = (w_state * np.clip(damage_fraction, 0, 1)
             + w_rate * np.clip(rate_percentile, 0, 1)
             + w_age * np.clip(age_fraction, 0, 1)
             + w_env * np.clip(env_severity, 0, 1))
    return float(np.clip(score, 0, 1))
