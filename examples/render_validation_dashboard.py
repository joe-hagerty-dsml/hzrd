"""Render what the hazard models have actually been shown to predict.

Every other dashboard in this repo shows model OUTPUT. This one shows model
SKILL, and it exists because the two are easy to confuse: a choropleth of a
hazard index looks equally authoritative whether the model behind it has been
tested against reality or not. Thirteen of the sixteen have not been.

It reads the artefacts the validation scripts write - it does not re-run them,
so the numbers here are exactly the numbers that were measured:

    drought_validation/scores.csv            predictors vs USDM D2+ onset
    drought_validation/fitted_weights.json   the fitted composite weights
    ice_validation/scores.csv                predictors vs Storm Events
    ice_validation/config.json               the sampling design
    corrosion_validation/conformance.csv     ISO 9223 reference environments
    corrosion_validation/reachable_range.json   span before/after NADP
    corrosion_validation/marine_gradient.json   the gradient NADP supplies

What the panels are built to make unmissable
--------------------------------------------
**The baseline column.** For each hazard the trivial baseline is plotted next to
the model. On ice the baseline WINS, and a dashboard that quietly omitted that
would be misleading by construction.

**Average precision next to AUC.** Both validated hazards score far better on
AUC than on AP, because both events are rare. AUC 0.80 reads well; AP 0.037 on a
0.87 % base rate is the number that decides whether a ranked list is worth
acting on.

**Fold spread, not just a mean.** Held out by year and by state separately,
because a model can generalise across time and not across space - drought does
exactly that, and the per-state panel is where California's failure shows.

Usage::

    python examples/render_validation_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

DEMO = Path(__file__).parent / "demo_outputs"
OUTPUT = DEMO / "validation_dashboard"

DROUGHT = DEMO / "drought_validation"
ICE = DEMO / "ice_validation"
CORROSION = DEMO / "corrosion_validation"

#: The whole roster, so the unvalidated majority is visible rather than implied.
#: Labels must match ``HazardSpec.label`` exactly - a mismatch means a model is
#: silently missing from this page, which reads as "not applicable" rather than
#: "untested". tests/integration/test_validation_dashboard.py enforces it, and
#: caught two on the first run.
ROSTER: tuple[tuple[str, str, str], ...] = (
    ("Drought", "validated",
     "US Drought Monitor D2+ onset, 169 events"),
    ("Salt Spray", "validated-with-caveats",
     "NADP wet AND TDep dry chloride, ABSOLUTE flux. IT LEFT THE "
     "'validated' bucket on 2026-12-10 at a measured 35.9x LOW, where it "
     "had been calibrated to 1.00. Two source-region quantities were being "
     "measured at the RECEPTOR - the necessary open-water factor as the "
     "within-cell NLCD fraction, and the whitecap law fed the receptor's "
     "terrain-corrected wind, which drove the median whitecap fraction to "
     "exactly zero. The GRADIENT was wrong the same way - the decay length "
     "read the receptor's sheltered wind rather than the transport path's, "
     "and base_length_km was stale at 45.0 - so it was re-solved to 50.0 on "
     "decay error alone: 83.9 km against NTN's observed 84.4, with the "
     "unfitted contrast at 9.4x against 8.4x. Net total ratio 0.0279 -> "
     "0.374, a 13x improvement, partition holding at 7.1 % vs 5.5 %. STILL "
     "2.7x LOW, and the maxima are not re-solved because NTN and TDep "
     "disagree on the gradient (84.4 vs 103.5 km)"),

    ("Thermal", "validated-with-caveats",
     "Storm Events heat AND cold scored separately: AUC 0.906 / 0.765, and "
     "BEATEN BY RAW TEMPERATURE on both - 0.979 on heat, 0.899 on cold. It "
     "was listed as plainly 'validated' on 0.885 / 0.846 until the two "
     "baselines it declared were found never to have been scored"),
    ("Ice", "validated-with-caveats",
     "NOAA Storm Events ice storms, 63 events"),
    ("Wind", "validated-with-caveats",
     "Storm Events High/Strong Wind, 637 events: 0.822 vs a 0.931 baseline"),
    ("Wet Snow", "validated-with-caveats",
     "Storm Events heavy snow, 453 events: AUC 0.948 against a cold-and-wet "
     "baseline's 0.916 - the ONLY composite here that beats its baseline. It "
     "scored 0.707 until 2026-10-21: every strong term was multiplied by a "
     "WET-snow adhesion band that is 0.0012 at -5 C, while 28 % of reported "
     "events are colder. The band is right for snow sticking to a conductor "
     "and wrong for snow LOAD, which is mass - the name 'Wet Snow' encodes "
     "the same confusion. The phase partition now reads the daily minimum "
     "temperature, which bounds whether snow was possible at all"),
    ("Soil Saturation", "validated-with-caveats",
     "Storm Events floods as a loose proxy, 951 events: 0.719"),
    ("Flood Support", "validated-with-caveats",
     "USGS high-flow exceedance: 0.834 per gauge, but 0.748 pooled vs 0.793"),
    ("Tropical Cyclone", "validated-with-caveats",
     "Storm Events property damage, 386 county-days: composite +0.237 "
     "Spearman but its OWN wind-energy term scores +0.254"),
    ("Corrosion", "conformance-only",
     "ISO 9223 conformance; no public mass-loss data at scale"),
    ("Frost Heave Support", "no-observed-proxy",
     "Frost/Freeze is ANTI-PHASE with heave (peaks April vs February)"),
    ("Wet-Dry Cycling", "no-observed-proxy",
     "chronic soil cycling; no event is reported anywhere"),
    ("Wind-Induced Fatigue", "no-observed-proxy",
     "damage accrues over years; found by inspection, not weather reports"),
    ("Thermal Sag", "no-observed-proxy",
     "no dataset records the clearance; also BLOCKED: asset attributes are mock"),
    ("Galloping Support", "no-observed-proxy",
     "Storm Events has no code for it; also BLOCKED: asset attributes are mock"),
    ("Snow Shedding", "no-observed-proxy",
     "unreported unless it causes an outage; also BLOCKED: assets are mock"),
    ("Line Slap", "no-observed-proxy",
     "clash appears only in outage logs; also BLOCKED: assets are mock"),
)

BADGE = {
    "validated": ("VALIDATED", "#1d6b28", "#d7ecd9"),
    "no-observed-proxy": ("NO OBSERVED PROXY EXISTS", "#4a3a72", "#ede7f6"),
    "validated-with-caveats": ("BEATEN BY A TRIVIAL BASELINE", "#8a5a00", "#fdf0d5"),
    "conformance-only": ("CONFORMANCE ONLY", "#29477d", "#e3e9f5"),
    "unvalidated": ("UNVALIDATED", "#666", "#eeeeee"),
}


def _predictor_chart(scores: pd.DataFrame, title: str, baseline_col: str) -> go.Figure:
    """Model predictors and baselines on one axis, baselines marked."""
    frame = scores.sort_values("auc_pooled")
    colours = [
        "#c0663a" if bool(is_base) else "#2b5797"
        for is_base in frame[baseline_col]
    ]
    figure = go.Figure()
    figure.add_bar(
        y=frame["predictor"], x=frame["auc_pooled"], orientation="h",
        marker_color=colours, name="AUC",
        text=[f"{v:.3f}" for v in frame["auc_pooled"]], textposition="outside",
        error_x={
            "type": "data",
            "array": frame.get("auc_by_state_std", pd.Series(0, index=frame.index)),
            "visible": True, "color": "#888",
        },
    )
    figure.add_vline(
        x=0.5, line_dash="dash", line_color="#999",
        annotation_text="no skill", annotation_position="top",
    )
    figure.update_layout(
        title=f"{title}<br><sub>orange = trivial baseline the model must beat; "
              f"bars show AUC with the by-state fold spread</sub>",
        xaxis_title="ROC-AUC (higher is better; 0.5 is no skill)",
        yaxis_title="", height=420, margin={"l": 240, "r": 60, "t": 90},
        template="plotly_white", showlegend=False,
    )
    figure.update_xaxes(range=[0.35, 1.02])
    return figure


def _ap_chart(scores: pd.DataFrame, base_rate: float, title: str) -> go.Figure:
    """Average precision against the base rate, which is its no-skill floor."""
    frame = scores.sort_values("ap_pooled")
    figure = go.Figure()
    figure.add_bar(
        y=frame["predictor"], x=frame["ap_pooled"], orientation="h",
        marker_color="#4c7a34", text=[f"{v:.4f}" for v in frame["ap_pooled"]],
        textposition="outside",
    )
    figure.add_vline(
        x=base_rate, line_dash="dash", line_color="#c0392b",
        annotation_text=f"base rate {base_rate:.4f} = no skill",
        annotation_position="top",
    )
    figure.update_layout(
        title=f"{title}<br><sub>average precision; its no-skill value IS the "
              f"base rate, which is why a strong AUC can still mean the "
              f"top-ranked predictions are mostly wrong</sub>",
        xaxis_title="Average precision", yaxis_title="",
        height=420, margin={"l": 240, "r": 60, "t": 90},
        template="plotly_white", showlegend=False,
    )
    return figure


def _weights_chart(fitted: dict) -> go.Figure:
    """Hand-chosen against fitted drought weights."""
    hand = {
        "w_cwd_medium": 0.25, "w_spei_long": 0.20,
        "w_dryness_persistence": 0.20, "w_chronic": 0.15,
        "w_shrink_swell": 0.20,
    }
    weights = fitted["fitted_weights"]
    names = [k.replace("w_", "") for k in hand]
    figure = go.Figure()
    figure.add_bar(x=names, y=[hand[k] for k in hand], name="hand-chosen",
                   marker_color="#b0b7c3")
    figure.add_bar(x=names, y=[weights[k] for k in hand], name="fitted to outcomes",
                   marker_color="#2b5797")
    figure.update_layout(
        title="Drought composite weights: hand-chosen against fitted"
              "<br><sub>fitted against observed D2+ onset; SPEI carries roughly "
              "double the weight it was given by hand. Out-of-fold gain +0.023 "
              "by year, +0.032 by state</sub>",
        yaxis_title="weight (sums to 1)", barmode="group", height=420,
        template="plotly_white", margin={"t": 100},
    )
    return figure


def _corrosion_span_chart(span: dict) -> go.Figure:
    """How much of the corrosivity span the model can express."""
    rows = [
        ("pinned constants", span["pinned_min_um_yr"], span["pinned_max_um_yr"],
         span["pinned_categories"], "#b0b7c3"),
        ("measured TDep total", span["measured_min_um_yr"],
         span["measured_max_um_yr"],
         span["measured_categories"], "#2b5797"),
        ("physically reachable", span["physical_min_um_yr"],
         span["physical_max_um_yr"], span["physical_categories"], "#4c7a34"),
    ]
    figure = go.Figure()
    for label, low, high, cats, colour in rows:
        figure.add_bar(
            y=[label], x=[high - low], base=[low], orientation="h",
            marker_color=colour, name=label,
            text=[f"{low:.1f}-{high:.1f} um/yr, {cats:.0f} ISO categories"],
            textposition="outside",
        )
    figure.update_layout(
        title="Corrosion: expressible corrosivity span"
              f"<br><sub>measured deposition took this from "
              f"{span['pinned_fraction_of_span']:.1%} to "
              f"{span['measured_fraction_of_span']:.1%} of the physical span. "
              f"Deposition is now TDep TOTAL, the quantity ISO 9223 "
              f"specifies; the ceiling is the SAMPLING - county centroids sit "
              f"inland of the marine peak</sub>",
        xaxis_title="first-year carbon-steel corrosion rate (um/yr)",
        height=360, template="plotly_white", showlegend=False,
        margin={"l": 170, "r": 180, "t": 100},
    )
    return figure


def _roster_rows() -> str:
    cells = []
    for label, status, note in ROSTER:
        text, fg, bg = BADGE[status]
        cells.append(
            f'<tr><td>{label}</td>'
            f'<td><span class="badge" style="color:{fg};background:{bg}">'
            f'{text}</span></td><td class="note">{note}</td></tr>'
        )
    return "\n".join(cells)


def main() -> int:
    """Write the validation dashboard."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, str]] = []

    def _write(figure: go.Figure, name: str, label: str) -> None:
        path = OUTPUT / f"{name}.html"
        figure.write_html(path, include_plotlyjs="cdn")
        written.append((path.name, label))

    if (DROUGHT / "scores.csv").exists():
        scores = pd.read_csv(DROUGHT / "scores.csv")
        _write(_predictor_chart(scores, "Drought vs US Drought Monitor D2+ onset",
                                "is_baseline"),
               "drought_predictors", "Drought — predictors vs baselines (AUC)")
        _write(_ap_chart(scores, 0.0087, "Drought vs USDM — average precision"),
               "drought_ap", "Drought — average precision vs base rate")
    if (DROUGHT / "fitted_weights.json").exists():
        fitted = json.loads((DROUGHT / "fitted_weights.json").read_text())
        _write(_weights_chart(fitted), "drought_weights",
               "Drought — hand-chosen vs fitted weights")
    if (ICE / "scores.csv").exists():
        scores = pd.read_csv(ICE / "scores.csv")
        _write(_predictor_chart(scores, "Ice vs NOAA Storm Events ice storms",
                                "is_baseline"),
               "ice_predictors", "Ice — predictors vs baselines (AUC)")
        _write(_ap_chart(scores, 0.00039, "Ice vs Storm Events — average precision"),
               "ice_ap", "Ice — average precision vs base rate")
    if (CORROSION / "reachable_range.json").exists():
        span = json.loads((CORROSION / "reachable_range.json").read_text())
        _write(_corrosion_span_chart(span), "corrosion_span",
               "Corrosion — expressible corrosivity span")

    links = "\n".join(
        f'<li><a href="{name}">{label}</a></li>' for name, label in written
    )
    conformance = ""
    if (CORROSION / "conformance.csv").exists():
        table = pd.read_csv(CORROSION / "conformance.csv")
        rows = "\n".join(
            f"<tr><td>{r.environment}</td><td>{r.rate_um_yr:.1f}</td>"
            f"<td>{r.category}</td><td>{r.iso_expects}</td>"
            f"<td>{'yes' if r.agrees else 'NO'}</td></tr>"
            for r in table.itertuples()
        )
        conformance = (
            "<h2>Corrosion — ISO 9223 conformance</h2>"
            "<p class='note'>Verification against the standard's own described "
            "environments. This is agreement with a document, not with nature.</p>"
            "<table><tr><th>environment</th><th>um/yr</th><th>category</th>"
            f"<th>ISO expects</th><th>agrees</th></tr>{rows}</table>"
        )

    (OUTPUT / "index.html").write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hazard-platform — validation</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 900px;
       margin: 3em auto; padding: 0 1em; color: #222; line-height: 1.5; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ margin-top: 1.6em; color: #2b5797; }}
a {{ color: #2b5797; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9em; }}
th, td {{ text-align: left; padding: .35em .6em; border-bottom: 1px solid #e6e6e6; }}
th {{ background: #f6f7f9; }}
.note {{ color: #666; font-size: .9em; }}
.badge {{ font-size: .72em; font-weight: 600; padding: .15em .5em;
         border-radius: .8em; white-space: nowrap; }}
.warn {{ background: #fdf3f2; border-left: 4px solid #c0392b; padding: .8em 1.1em;
        margin: 1.2em 0; }}
</style></head><body>
<h1>What these models have been shown to predict</h1>

<div class="warn">
<strong>Read this before trusting any hazard map.</strong> Every hazard index in
this platform is a <em>domain-relative min-max composite</em>: it ranks cells
within a single run, and the same physical conditions produce a different index
value in a different run. <strong>No index here is calibrated</strong>, so none
of them is a probability. <strong>Three of sixteen models have been compared
against observed outcomes at all</strong>, and on one of those three a two-line
baseline beats the model.
<br><br>
And note what the charts elsewhere in this platform are computed FROM: terrain,
soils, land cover, conductor geometry and deposition chemistry are measured, but
<strong>the weather is SYNTHESIZED</strong> for a deterministic demo. No
dashboard chart is a hindcast of a real event. The skill figures on THIS page
are different - they were measured against real observed outcomes (US Drought
Monitor, NOAA Storm Events) using real gridMET forcing.
</div>

<h2>Validation status, all 16 models</h2>
<table><tr><th>model</th><th>status</th><th>basis</th></tr>
{_roster_rows()}
</table>
<p class="note">"BLOCKED" means validation is not merely unattempted: those four
models depend on asset attributes — span, sag, design clearance, conductor
diameter, tension — that are still invented, so a score today would be scoring a
fiction.</p>

<h2>Panels</h2>
<ul>{links}</ul>

{conformance}

<h2>What the two validated results actually say</h2>
<p><strong>Drought</strong> — AUC 0.802 pooled against USDM D2+ onset, holding
up when folds are held out by year (0.781) and by state (0.836), so it is not
leakage. It beats a dryness-only baseline. But average precision is 0.037 on a
0.87 % base rate, so most of its top-ranked county-weeks are still not onsets;
one term (<code>drought_anomaly</code>) nearly matches the whole five-term
composite; it fails outright in California (0.551); and it is weakest in 2012,
the largest drought in the sample.</p>
<p><strong>Ice</strong> — the absolute load out-discriminates the index, which is
why exposing it was worth doing. But <code>precipitation x
exp(-T^2/2&sigma;^2)</code>, two lines of arithmetic, scores 0.934 against the
accretion model's 0.919. Magnitude runs 2-10x below reported accretion because
daily surface met cannot see the warm nose aloft that defines freezing rain.</p>
<p><strong>Corrosion</strong> — conforms to ISO 9223 exactly, and measured
deposition took the expressible corrosivity span from 3.5% to 8.9% of the
physical range. The inputs are now NADP <strong>TDep total</strong>
deposition, which is what ISO 9223 specifies &mdash; NTN wet alone reaches
8.1% and omits the dry arm, a measured 8.4% of total chloride across CONUS and
20.0% within 25&nbsp;km of the coast. What still caps the span is the sampling
geometry: county <em>centroids</em> sit inland of where marine deposition
peaks, so 2 of 5 ISO categories remain reachable. It has never been compared
with an observed corrosion rate, because public mass-loss data is not
machine-readable at scale.</p>

<p class="note">Generated by <code>examples/render_validation_dashboard.py</code>
from the artefacts the validation scripts wrote; this page re-runs nothing, so
these are the measured numbers. Sources: US Drought Monitor (NDMC), NOAA Storm
Events (NCEI), ISO 9223:2012, NADP NTN and NADP TDep.</p>
</body></html>
""")
    print(f"validation dashboard: {len(written)} panels + index")
    print(f"open: file://{(OUTPUT / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
