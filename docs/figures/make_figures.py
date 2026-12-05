"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose. The
markdown embeds them behind a ``<picture>`` element so the browser picks.

Every number plotted is computed by calling the library, never transcribed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids: without a fixed salt matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "hzrd-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    kw.setdefault("fontsize", 9)
    leg = ax.legend(frameon=False, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


from hazard_platform.hazards.frost_heave import kernels as fh  # noqa: E402
from hazard_platform.hazards.galloping import kernels as gal  # noqa: E402
from hazard_platform.hazards.ice import kernels as ice  # noqa: E402
from hazard_platform.hazards.salt_spray import kernels as salt  # noqa: E402
from hazard_platform.hazards.thermal_sag import kernels as ts  # noqa: E402
from hazard_platform.hazards.wind_fatigue import kernels as wf  # noqa: E402

DRAKE_M = 0.0281  # 795 kcmil ACSR Drake, the common reference conductor
HEAT = dict(
    natural_coefficient=3.0,
    forced_coefficient=12.0,
    forced_exponent=0.6,
    emissivity=0.7,
    absorptivity=0.9,
    resistance_ohm_per_m_at_20c=7.28e-5,
    temperature_coefficient=0.00403,
    iterations=80,
    relaxation=0.5,
    max_rise_c=150.0,
)


# ---------------------------------------------------------------------------
# 1. The heat balance, and why still air is the dangerous case
# ---------------------------------------------------------------------------
def fig_heat_balance(mode):
    wind = np.linspace(0.1, 10.0, 90)
    n = wind.size
    temps = {}
    for current in (400.0, 800.0, 1200.0):
        out = ts.conductor_temperature(
            t_air_c=np.full(n, 35.0),
            wind_mps=wind,
            direction_factor=np.ones(n),
            radiation_w_m2=np.full(n, 900.0),
            current_a=np.full(n, current),
            diameter_m=np.full(n, DRAKE_M),
            **HEAT,
        )
        temps[current] = out["temperature_c"]

    fig, axes, t = styled(mode, figsize=(7.2, 3.8), ncols=2, gridspec_kw={"width_ratios": [1.25, 1]})
    left, right = axes

    # Label where the curves are still separated; at the right edge they
    # converge and the labels would sit on top of one another.
    label_at = np.argmin(np.abs(wind - 1.4))
    for (current, series), color in zip(temps.items(), (t["s3"], t["s1"], t["s2"]), strict=True):
        left.plot(wind, series, color=color, linewidth=2.0)
        left.annotate(
            f"{current:.0f} A",
            xy=(wind[label_at], series[label_at]),
            xytext=(10, 2),
            textcoords="offset points",
            color=color,
            fontsize=9,
            fontweight="bold",
        )
    left.axhline(35.0, color=t["ink2"], linewidth=1.0, linestyle=":")
    left.annotate(
        "air temperature 35 °C",
        xy=(9.8, 35.0),
        xytext=(0, -13),
        textcoords="offset points",
        ha="right",
        color=t["ink2"],
        fontsize=9,
    )
    left.set_ylim(28, None)
    left.set_xlabel("wind speed (m/s)")
    left.set_ylabel("conductor temperature (°C)")
    title(left, "Still air is the hot case", t)

    # the balance at two wind speeds, term by term
    labels = ["0.3 m/s", "5 m/s"]
    joule, solar, conv, rad = [], [], [], []
    for u in (0.3, 5.0):
        out = ts.conductor_temperature(
            t_air_c=np.array([35.0]),
            wind_mps=np.array([u]),
            direction_factor=np.ones(1),
            radiation_w_m2=np.array([900.0]),
            current_a=np.array([800.0]),
            diameter_m=np.array([DRAKE_M]),
            **HEAT,
        )
        tc = out["temperature_c"]
        joule.append(
            float(
                ts.joule_heating(
                    np.array([800.0]),
                    tc,
                    resistance_ohm_per_m_at_20c=HEAT["resistance_ohm_per_m_at_20c"],
                    temperature_coefficient=HEAT["temperature_coefficient"],
                )[0]
            )
        )
        solar.append(
            float(ts.solar_heat_gain(np.array([900.0]), np.array([DRAKE_M]), absorptivity=HEAT["absorptivity"])[0])
        )
        conv.append(
            float(
                ts.convective_cooling(
                    tc,
                    np.array([35.0]),
                    np.array([u]),
                    np.ones(1),
                    np.array([DRAKE_M]),
                    natural_coefficient=HEAT["natural_coefficient"],
                    forced_coefficient=HEAT["forced_coefficient"],
                    forced_exponent=HEAT["forced_exponent"],
                )[0]
            )
        )
        rad.append(
            float(ts.radiative_cooling(tc, np.array([35.0]), np.array([DRAKE_M]), emissivity=HEAT["emissivity"])[0])
        )

    x = np.arange(2)
    w = 0.34
    right.bar(x - w / 2, joule, width=w - 0.02, color=t["s2"], linewidth=0, label="Joule")
    right.bar(x - w / 2, solar, width=w - 0.02, bottom=joule, color=t["s1"], linewidth=0, label="solar")
    right.bar(x + w / 2, conv, width=w - 0.02, color=t["s3"], linewidth=0, label="convective")
    right.bar(x + w / 2, rad, width=w - 0.02, bottom=conv, color=t["ink2"], linewidth=0, label="radiative")
    right.set_xticks(x)
    right.set_xticklabels(labels)
    right.set_ylabel("W/m")
    right.set_ylim(0, max(max(joule) + max(solar), max(conv) + max(rad)) * 1.08)
    title(right, "Heat in = heat out", t)
    legend(right, t, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    save(fig, "heat-balance", mode)


# ---------------------------------------------------------------------------
# 2. Galloping is a shape problem
# ---------------------------------------------------------------------------
def fig_galloping(mode):
    temps = np.linspace(-12.0, 6.0, 160)
    ecc = gal.ice_eccentricity(
        temps, np.full(temps.size, 6.0), glaze_temp_c=-1.0, glaze_sigma_c=2.0, wind_reference_mps=5.0
    )

    loads = np.linspace(0.0, 3.0, 120)
    thin = gal.den_hartog_margin(
        np.full(loads.size, 0.85),
        loads,
        lift_slope_gain=2.5,
        drag_coefficient=1.0,
        load_reference=1.0,
        thickness_symmetry_scale=1.5,
    )
    thick = gal.den_hartog_margin(
        np.full(loads.size, 0.10),
        loads,
        lift_slope_gain=2.5,
        drag_coefficient=1.0,
        load_reference=1.0,
        thickness_symmetry_scale=1.5,
    )

    fig, axes, t = styled(mode, figsize=(7.2, 3.8), ncols=2)
    left, right = axes

    left.plot(temps, ecc, color=t["s1"], linewidth=2.0)
    left.axvspan(-3.0, 1.0, color=t["s1"], alpha=0.10, linewidth=0)
    left.annotate("glaze band", xy=(-1.0, ecc.max() * 0.96), ha="center", color=t["ink2"], fontsize=9)
    left.set_xlabel("air temperature (°C)")
    left.set_ylabel("ice eccentricity")
    title(left, "Asymmetry peaks near glaze", t)

    right.plot(loads, thick, color=t["s3"], linewidth=2.0)
    right.plot(loads, thin, color=t["s2"], linewidth=2.0)
    right.axhline(0.0, color=t["ink2"], linewidth=1.2)
    right.fill_between(loads, thin, 0, where=thin < 0, color=t["s2"], alpha=0.18, linewidth=0)
    right.annotate(
        "thin, asymmetric glaze",
        xy=(loads[-1], thin[-1]),
        xytext=(-6, -14),
        textcoords="offset points",
        ha="right",
        color=t["s2"],
        fontsize=9,
        fontweight="bold",
    )
    right.annotate(
        "thick, symmetric rime",
        xy=(loads[-1], thick[-1]),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        color=t["s3"],
        fontsize=9,
        fontweight="bold",
    )
    right.annotate("unstable", xy=(2.4, min(thin.min(), -0.05) * 0.55), ha="center", color=t["s2"], fontsize=9)
    right.set_xlabel("ice load")
    right.set_ylabel("Den Hartog margin")
    title(right, "Negative means unstable", t)
    save(fig, "galloping", mode)


# ---------------------------------------------------------------------------
# 3. Aeolian vibration is a low-wind, smooth-terrain problem
# ---------------------------------------------------------------------------
def fig_aeolian(mode):
    wind = np.linspace(0.5, 14.0, 120)
    freq = wf.vortex_shedding_frequency(wind, np.full(wind.size, DRAKE_M), strouhal=0.185)
    z0 = np.logspace(-4, 0.2, 120)
    ti = wf.turbulence_intensity(z0, height_m=10.0, floor=0.05, ceiling=0.5)

    fig, axes, t = styled(mode, figsize=(7.2, 3.8), ncols=2)
    left, right = axes

    left.plot(wind, freq, color=t["s1"], linewidth=2.0)
    left.axvspan(1.0, 7.0, color=t["s1"], alpha=0.10, linewidth=0)
    left.annotate("the damaging band", xy=(4.0, freq.max() * 0.35), ha="center", color=t["ink2"], fontsize=9)
    left.set_xlabel("wind speed (m/s)")
    left.set_ylabel("shedding frequency (Hz)")
    title(left, "Steady breeze, tens of hertz", t)

    right.semilogx(z0, ti, color=t["s2"], linewidth=2.0)
    for label, value in (("open water", 0.0002), ("grass", 0.03), ("scrub", 0.25), ("forest", 1.0)):
        y = float(wf.turbulence_intensity(np.array([value]), height_m=10.0, floor=0.05, ceiling=0.5)[0])
        right.scatter([value], [y], s=30, color=t["s2"], zorder=5)
        right.annotate(
            label, xy=(value, y), xytext=(0, 8), textcoords="offset points", ha="center", color=t["ink2"], fontsize=8
        )
    right.set_xlabel("surface roughness $z_0$ (m)")
    right.set_ylabel("turbulence intensity")
    title(right, "Rough terrain protects", t)
    save(fig, "aeolian", mode)


# ---------------------------------------------------------------------------
# 4. A freezing index that relaxes through a thaw
# ---------------------------------------------------------------------------
def fig_frost(mode):
    fdd = np.concatenate([np.full(45, 8.0), np.zeros(25), np.full(50, 10.0)])
    windowed = fh.air_freezing_index(fdd, window=30)
    cumulative = np.cumsum(fdd)
    depth_w = fh.frost_depth_from_index(windowed, coefficient_m_per_sqrt_dd=0.035, max_depth_m=2.0)
    depth_c = fh.frost_depth_from_index(cumulative, coefficient_m_per_sqrt_dd=0.035, max_depth_m=2.0)
    days = np.arange(fdd.size)

    fig, axes, t = styled(mode, figsize=(7.2, 4.8), nrows=2, sharex=True)
    top, bottom = axes

    top.plot(days, cumulative, color=t["s2"], linewidth=2.0)
    top.plot(days, windowed, color=t["s1"], linewidth=2.0)
    top.axvspan(45, 70, color=t["ink2"], alpha=0.12, linewidth=0)
    top.annotate("thaw", xy=(57, cumulative.max() * 0.8), ha="center", color=t["ink2"], fontsize=9)
    top.annotate(
        "open-ended",
        xy=(days[-1], cumulative[-1]),
        xytext=(-6, -4),
        textcoords="offset points",
        ha="right",
        color=t["s2"],
        fontsize=9,
        fontweight="bold",
    )
    top.annotate(
        "30-day window",
        xy=(days[-1], windowed[-1]),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        color=t["s1"],
        fontsize=9,
        fontweight="bold",
    )
    top.set_ylabel("freezing index\n(degree-days)")
    title(top, "An open-ended index can only go up", t)

    bottom.plot(days, depth_c, color=t["s2"], linewidth=2.0)
    bottom.plot(days, depth_w, color=t["s1"], linewidth=2.0)
    bottom.axvspan(45, 70, color=t["ink2"], alpha=0.12, linewidth=0)
    bottom.set_xlabel("day")
    bottom.set_ylabel("frost depth (m)")
    title(bottom, "Depth follows the square root, so penetration decelerates", t)
    save(fig, "frost-depth", mode)


# ---------------------------------------------------------------------------
# 5. Salt production has a threshold and a steep exponent
# ---------------------------------------------------------------------------
def fig_salt(mode):
    wind = np.linspace(0.0, 30.0, 200)
    whitecap = salt.whitecap_fraction(wind, coefficient=3.84e-6, exponent=3.41, threshold_mps=3.0)
    decay = salt.transport_decay_length_km(wind, base_length_km=2.0, wind_reference_mps=10.0)

    fig, axes, t = styled(mode, figsize=(7.2, 3.8), ncols=2)
    left, right = axes

    left.plot(wind, whitecap, color=t["s1"], linewidth=2.0)
    left.axvline(3.0, color=t["s2"], linewidth=1.5, linestyle="--")
    left.annotate(
        "threshold\n3 m/s",
        xy=(3.0, whitecap.max() * 0.55),
        xytext=(8, 0),
        textcoords="offset points",
        color=t["s2"],
        fontsize=9,
    )
    left.set_xlabel("wind speed (m/s)")
    left.set_ylabel("whitecap fraction")
    title(left, "No whitecaps, no aerosol", t)

    right.plot(wind, decay, color=t["s3"], linewidth=2.0)
    for u in (5.0, 15.0, 25.0):
        y = float(salt.transport_decay_length_km(np.array([u]), base_length_km=2.0, wind_reference_mps=10.0)[0])
        right.scatter([u], [y], s=30, color=t["s3"], zorder=5)
        right.annotate(
            f"{y:.1f} km", xy=(u, y), xytext=(6, -3), textcoords="offset points", color=t["ink2"], fontsize=8
        )
    right.set_xlabel("wind speed (m/s)")
    right.set_ylabel("inland decay length (km)")
    title(right, "Reach is meteorological, not geographic", t)
    save(fig, "salt-spray", mode)


# ---------------------------------------------------------------------------
# 6. Phase partitioning must be continuous
# ---------------------------------------------------------------------------
def fig_phase(mode):
    temps = np.linspace(-6.0, 6.0, 300)
    rain = ice.phase_fraction(temps, rain_thresh=2.0, snow_thresh=-2.0)
    hard = (temps > 0.0).astype(float)
    fr = ice.freezing_rain_fraction(temps, rain, fr_min=-3.0, fr_max=1.0)

    fig, ax, t = styled(mode)
    ax.plot(temps, hard, color=t["s2"], linewidth=2.0, linestyle="--")
    ax.plot(temps, rain, color=t["s1"], linewidth=2.0)
    ax.plot(temps, fr, color=t["s3"], linewidth=2.0)
    ax.annotate(
        "hard 0 °C cut",
        xy=(0.0, 0.5),
        xytext=(10, -6),
        textcoords="offset points",
        color=t["s2"],
        fontsize=9,
        fontweight="bold",
    )
    ax.annotate(
        "rain fraction",
        xy=(3.5, 1.0),
        xytext=(0, -16),
        textcoords="offset points",
        color=t["s1"],
        fontsize=9,
        fontweight="bold",
    )
    ax.annotate(
        "freezing rain",
        xy=(-1.0, float(fr[np.argmin(abs(temps + 1.0))])),
        xytext=(-10, 14),
        textcoords="offset points",
        ha="right",
        color=t["s3"],
        fontsize=9,
        fontweight="bold",
    )
    ax.set_xlabel("mean air temperature (°C)")
    ax.set_ylabel("fraction of precipitation")
    title(ax, "A discontinuity here becomes a seam in every downstream hazard", t)
    save(fig, "phase-partition", mode)


FIGURES = {
    "heat-balance": fig_heat_balance,
    "galloping": fig_galloping,
    "aeolian": fig_aeolian,
    "frost-depth": fig_frost,
    "salt-spray": fig_salt,
    "phase-partition": fig_phase,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
