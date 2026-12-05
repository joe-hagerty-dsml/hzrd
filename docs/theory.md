# Physical reference

This document derives every hazard model in `hzrd` from the physics it rests
on. It is long on purpose: the intermediate steps are where the modeling
decisions live, and a reader who disagrees with one should be able to find
exactly which line they disagree with.

> **Scope.** This describes the models *as implemented*. Parameter values live
> in `configs/hazards/*.yaml` and are **calibration inputs, not constants of
> nature** — they are expected to be fitted per territory against observed
> failures. Where a shipped value is a convention rather than a measurement,
> the text says so.

Figures regenerate from [`figures/make_figures.py`](figures/make_figures.py)
by calling the kernels; none of their numbers are transcribed by hand.

---

## 0. The design stance

Every hazard here is a **physics-first index**: a dimensional quantity computed
from weather, terrain and asset geometry, then normalized to `[0, 1]` for
comparability.

The alternative — fitting a classifier to historical outage records — is
tempting and usually worse, for three reasons:

1. **It learns the inspection process.** Outages are recorded where crews
   looked. A model trained on them reproduces patrol routes and reporting
   thresholds as faithfully as it reproduces weather.
2. **It cannot extrapolate.** The events worth modeling are the ones that have
   not happened yet at a given location. A statistical fit to a thirty-year
   record has nothing to say about the 1-in-200 ice load, which is precisely
   the load that decides a design.
3. **It cannot be argued with.** When a physics-based index is wrong, an
   engineer can point at the term that is wrong. When a gradient-boosted model
   is wrong, the available response is to retrain it.

The cost of the physics-first choice is that every coefficient is exposed and
must be defended. That is the intended trade.

---

## 1. Foundation: the shared physics

### 1.1 Evapotranspiration

Reference ET follows Hargreaves–Samani:

$$
ET_0 = 0.0023\,R_a\,(T_{\text{mean}} + 17.8)\sqrt{T_{\max} - T_{\min}}
$$

with $R_a$ the extraterrestrial radiation, a deterministic function of latitude
and day of year.

**Why not Penman–Monteith**, which is more accurate? Because it needs net
radiation, humidity and wind at quality, and on gridded reanalysis at the
resolution this platform runs, those inputs carry more error than the
model form saves. The $\sqrt{T_{\max}-T_{\min}}$ term is a proxy for exactly
the radiation and humidity information Penman–Monteith would use explicitly:
a large diurnal range implies clear skies and dry air.

### 1.2 Phase partitioning

Precipitation is split into rain, snow and freezing rain by a temperature ramp:

$$
f_{\text{rain}}(T) =
\operatorname{clip}\!\left(\frac{T - T_{\text{snow}}}{T_{\text{rain}} - T_{\text{snow}}},\;0,\;1\right)
$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/phase-partition-dark.svg">
  <img alt="Fraction of precipitation against mean air temperature. A dashed step function jumps from 0 to 1 at zero degrees; a smooth ramp rises from minus two to plus two degrees; a freezing-rain curve peaks in a narrow band below zero." src="figures/phase-partition-light.svg">
</picture>

**Why the ramp rather than the step.** A hard cut at 0 °C makes every
downstream hazard discontinuous in temperature. At a grid-cell boundary where
the interpolated temperature differs by a tenth of a degree, one cell receives
all snow and its neighbor all rain, and the resulting seam propagates through
accretion, loading and risk. The seam is an artifact of the discretization, and
it is indistinguishable in the output from a real frontal boundary.

The ramp also encodes something true: at $-1$ °C a real storm delivers a
*mixture*, because the temperature varies within the cell, within the hour, and
along the fall path. The fraction is not a probability of the phase; it is the
expected proportion.

**Freezing rain** is narrower still: liquid precipitation that arrives at a
surface below freezing, so it requires a warm layer aloft and a cold surface
simultaneously. The implementation gates the rain fraction to a band
(default $-3$ to $+1$ °C), which is the surface-temperature signature of that
profile.

### 1.3 Terrain

Derivatives — slope, aspect, curvature, the terrain ruggedness index, the
vector ruggedness measure, residual roughness, topographic position, heat load
— are computed on **padded** tiles over a nearest-land fill, then trimmed.

Both halves matter and each fixes a different artifact:

- **The halo** prevents a tile seam from reading as a scarp. A derivative
  operator needs neighbors; at a tile edge it has none, and an unpadded
  computation sees a cliff where there is only a boundary.
- **The fill** prevents a shoreline from reading as one. Ocean cells carry no
  elevation, so a coastal gradient computed against nodata produces a
  spurious escarpment along every coast — in a territory with islands, that is
  a large fraction of the high-slope cells.

---

## 2. Thermal: conductor temperature and sag

### 2.1 The steady-state balance

A conductor in still air under sun is hotter than the air by tens of degrees.
Modeling air temperature instead of conductor temperature is therefore not a
small approximation — it is the difference between a line that clears the
canopy and one that does not.

The balance, in the IEEE 738 tradition, is

$$
\underbrace{q_j(T_c)}_{\text{Joule}} + \underbrace{q_s}_{\text{solar}}
=
\underbrace{q_c(T_c)}_{\text{convective}} + \underbrace{q_r(T_c)}_{\text{radiative}}
$$

with, term by term:

$$
\begin{aligned}
q_j(T_c) &= I^2 R_{20}\big[1 + \alpha_R (T_c - 20)\big] && \text{resistance rises with temperature} \\
q_s &= \alpha_s\, G\, D && \text{absorptivity} \times \text{irradiance} \times \text{diameter} \\
q_c(T_c) &= \max\big(h_{\text{nat}} \Delta T^{0.25},\; h_{\text{for}} U^{m}\big)\, D\, \Delta T && \Delta T = T_c - T_a \\
q_r(T_c) &= \sigma \varepsilon \pi D \big[(T_c + 273)^4 - (T_a + 273)^4\big] &&
\end{aligned}
$$

### 2.2 Why it must be solved iteratively

The equation is implicit in $T_c$, and in three places at once: $q_j$ rises
with $T_c$ through the resistance coefficient, $q_c$ rises with $T_c$ through
$\Delta T$, and $q_r$ rises with the *fourth power* of $T_c$. There is no
closed form.

Write the balance as a fixed point, $T_c = g(T_c)$, where $g$ returns the
temperature at which the cooling terms absorb the heating terms. The iteration
converges because $g$ is a contraction over the physical range: the cooling
side grows faster in $T_c$ than the heating side does. The radiative term alone
grows as $T_c^4$ while Joule heating grows linearly, so a temperature that
overshoots is pushed back harder than it was pushed up.

The implementation applies under-relaxation,
$T^{(k+1)} = T^{(k)} + \lambda\,[g(T^{(k)}) - T^{(k)}]$ with $\lambda = 0.5$,
and returns the residual alongside the temperature so a non-converged cell is
visible rather than silently plausible.

### 2.3 What the solution looks like

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/heat-balance-dark.svg">
  <img alt="Left: conductor temperature against wind speed for 400, 800 and 1200 amps, each falling steeply from very high values in still air toward the 35 degree air temperature by 10 meters per second. Right: stacked bars showing Joule plus solar heating balancing convective plus radiative cooling at 0.3 and 5 meters per second." src="figures/heat-balance-light.svg">
</picture>

Two things are worth reading off the left panel. First, the curve is steepest
at low wind: the difference between 0.3 and 1 m/s is far larger than between 5
and 10. Forced convection scales as $U^{m}$ with $m \approx 0.6$, so the
*marginal* cooling from the first breath of wind is enormous. Second, the
curves converge: at high wind the conductor is pinned near air temperature
regardless of current, which is why thermal ratings are quoted at an assumed
low wind speed and why that assumption is the single most consequential number
in a rating.

The right panel is the balance itself. Notice that natural convection is
retained as a floor rather than letting forced convection go to zero — dead
calm is physically the hottest case, and a model that assumes some minimum wind
systematically understates the worst hour of the year.

### 2.4 From temperature to sag

Thermal elongation is linear:

$$
\frac{\Delta L}{L} = \alpha\,(T_c - T_{\text{ref}})
$$

With $\alpha \approx 2.3\times10^{-5}\,\text{K}^{-1}$, a 60 °C rise gives
$\Delta L/L \approx 1.4\times10^{-3}$ — about 1.4 mm per meter, which sounds
negligible until it is put through a catenary.

For a span of length $S$ with sag $d \ll S$, the arc length is approximately

$$
L \approx S\left(1 + \frac{8d^2}{3S^2}\right)
\quad\Longrightarrow\quad
d \approx \sqrt{\frac{3 S \,\Delta L}{8}}
$$

The square root is the whole story: **sag grows as the square root of
elongation**, so a small relative stretch produces a disproportionately large
vertical movement. For a 300 m span, $\Delta L/L = 1.4\times10^{-3}$ gives
$\Delta L = 0.42$ m and a sag increase on the order of half a meter — which is
the same order as a vegetation clearance margin.

### 2.5 Line slap

Adjacent phases swing under gust loading or after an ice release, and may
touch. The support model keeps **probability of contact** and **intensity**
separate, because one brush that clears itself and sustained clashing that
burns conductor are different events with different consequences, and a single
combined score cannot distinguish them.

---

## 3. Ice, snow and galloping

### 3.1 Ice accretion

Freezing rain requires a coincidence: liquid precipitation, a surface at or
below freezing, and wind to drive collection. The accreted mass per unit length
over time $\tau$ is, in the Makkonen formulation,

$$
\frac{dM}{dt} = \alpha_1 \alpha_2 \alpha_3\, w\, A\, U
$$

where $w$ is liquid water content, $A$ the collision cross-section, and the
three efficiencies are **collision** (does a droplet hit the conductor rather
than follow the airflow around it), **collection** (does it stick on contact),
and **accretion** (does it freeze rather than run off). The implementation
composes a freezing-opportunity term, a phase fraction and the freezing-rain
band into this product, then converts to **radial equivalent thickness** —
the quantity design standards state loads in, and therefore the only form in
which the output can be compared with a code requirement.

### 3.2 Wet snow sticks in a narrow band

Wet snow adheres only around 0 to 2 °C: colder and it is dry and blows off,
warmer and it melts before it bonds. Accreted mass is

$$
m = \alpha(T, U)\cdot P_{\text{liquid-equivalent}}
$$

with the sticking efficiency peaking inside the band and falling steeply on
both sides.

**The practical consequence is a sensitivity, not a formula.** Because the band
is roughly two degrees wide, wet-snow hazard is far more sensitive to
*temperature bias* in the forcing data than ice hazard is. A reanalysis that is
half a degree warm over a region will not noticeably change the ice field and
can halve or double the wet-snow field. Any calibration of this hazard should
therefore begin by checking the temperature bias of the forcing, not the
coefficients of the model.

### 3.3 Galloping: a shape problem, not a mass problem

Galloping is an **aeroelastic instability** — the conductor extracts energy
from the airflow and oscillates at large amplitude, sometimes meters — and it
is not a loading problem at all.

**The Den Hartog criterion, derived.** Consider a section oscillating
vertically with velocity $\dot{y}$ in a horizontal wind $U$. In the
quasi-steady approximation the section sees a relative wind at angle of attack

$$
\alpha \approx \alpha_0 - \frac{\dot y}{U}
$$

The vertical force is $F_y = \tfrac{1}{2}\rho U^2 A\,(C_L\cos\alpha + C_D\sin\alpha)$.
Linearizing about $\alpha_0$ for small $\dot y/U$:

$$
F_y \approx F_{y,0} - \frac{1}{2}\rho U A \left(\frac{\partial C_L}{\partial \alpha} + C_D\right)\dot y
$$

The bracket multiplies $\dot y$, so it is a **damping coefficient**. Damping
removes energy when it is positive. Therefore the motion grows when

$$
\boxed{\;\frac{\partial C_L}{\partial \alpha} + C_D < 0\;}
$$

which is Den Hartog's criterion. A circular conductor has
$\partial C_L/\partial\alpha = 0$ and $C_D > 0$, so a bare conductor cannot
gallop. **An eccentric ice deposit gives it an aerofoil section**, and an
aerofoil near stall has a steeply negative lift slope.

The implementation forms a margin, negative meaning unstable:

$$
\text{margin} = C_D - g\,e\,\phi(\text{load}),
\qquad
e = \exp\!\left(-\frac{(T - T_{\text{glaze}})^2}{2\sigma^2}\right)\cdot\frac{U}{U + U_{\text{ref}}}
$$

The eccentricity $e$ peaks near glaze-forming temperatures and grows with wind,
because it is wind that makes a deposit one-sided.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/galloping-dark.svg">
  <img alt="Left: ice eccentricity against air temperature, a bell peaking just below zero inside a shaded glaze band. Right: Den Hartog margin against ice load for two cases; the thin asymmetric glaze dips below zero into a shaded unstable region between loads of about 0.8 and 2.7, while the thick symmetric rime stays positive throughout." src="figures/galloping-light.svg">
</picture>

The right panel is the entire argument. **A thin asymmetric glaze goes
unstable; a thick symmetric rime never does.** A model that treats galloping as
a function of ice *mass* gets this exactly backwards, and would rank the heavy
rime event as the dangerous one.

Onset additionally requires the crosswind component to sit inside a window: too
little and there is no energy to extract, too much and the deposit is stripped
or the span is simply blown static.

### 3.4 Snow shedding

Shedding is a *dynamic* event. A loaded span releases suddenly, the conductor
jumps, and the damage — to clearances, to hardware, to adjacent phases — comes
from the jump rather than the load. The model therefore tracks accumulated load
and a release trigger as separate states, because the hazard is a transition,
not a level.

---

## 4. Wind loading and fatigue

### 4.1 Static loading

Pressure scales with the square of speed, $q = \tfrac12 \rho U^2$. The modeling
work is not in that formula but in getting $U$ *at the conductor* from a
reanalysis value at a reference height, through roughness, topographic
position, slope and exposure. Each factor is a multiplier, and because pressure
goes as $U^2$, a 20% error in the speed adjustment is a 44% error in load.

### 4.2 Aeolian vibration is a low-wind phenomenon

This is the most counter-intuitive hazard in the platform, and it has its own
model because the conditions that cause it look benign.

Vortices shed alternately from a cylinder at the Strouhal frequency

$$
f_v = \frac{S\,U}{d}, \qquad S \approx 0.185
$$

For a 28 mm conductor at 3 m/s that is about 20 Hz. Over a day of steady
breeze that is **1.7 million cycles**. Aeolian vibration is a high-cycle
fatigue problem, and it accumulates in exactly the weather nobody reports.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/aeolian-dark.svg">
  <img alt="Left: vortex shedding frequency rising linearly with wind speed, with a shaded damaging band between one and seven meters per second. Right: turbulence intensity falling with surface roughness on a log axis, annotated at open water, grass, scrub and forest." src="figures/aeolian-light.svg">
</picture>

**Turbulence suppresses it**, which makes rough terrain protective. The neutral
log-law estimate is

$$
TI = \frac{1}{\ln(z/z_0)}
$$

Vortex shedding requires *coherent* shedding along the span; turbulence breaks
that coherence and prevents the lock-in that sustains resonance. The practical
inversion is worth stating plainly: **the exposed crossing over open water is
at higher fatigue risk than the sheltered line through forest**, which is the
opposite of the intuition that governs static wind loading.

---

## 5. Moisture, soil and frost

### 5.1 The water balance

A bucket, stepped daily:

$$
S_t = \operatorname{clip}\big(S_{t-1} + P^{\text{eff}}_t - ET_t - D_t,\; 0,\; S_{\max}\big)
$$

with effective precipitation after interception, Hargreaves $ET$, and drainage
$D$. The saturation ratio $S_t/S_{\max}$ feeds pole-foundation stability and
flood support. The clip at both ends is what makes it a bucket rather than a
reservoir: soil cannot hold negative water, and beyond field capacity the
surplus leaves rather than accumulating.

### 5.2 Drought

Cumulative climatic water deficit, $\mathrm{CWD} = \sum (ET_0 - P)$, with
antecedent-precipitation and persistence terms. Drought reaches a utility
through two channels that have nothing to do with each other: **fuel moisture**
for ignition risk, and **soil shrinkage** around foundations. Both are driven
by the same deficit, which is why one index serves both.

### 5.3 Wet–dry cycling, and a feedback

Repeated swelling and shrinking damages foundations and opens desiccation
cracks — and the cracks then **enhance subsequent infiltration**, which
deepens the next wet phase. The model carries that positive feedback
explicitly rather than treating each cycle as independent.

Damage accumulates over *turning points* of the moisture series rather than
over its level, which is the same cycle-counting logic used for mechanical
fatigue, and for the same reason: it is the reversals that do the work.

### 5.4 Frost penetration, derived

Frost depth follows the Stefan form, and the derivation explains the square
root.

Let the frozen layer have depth $z$ and thermal conductivity $k$. With the
surface at $T_s < 0$ and the freezing front at $0$ °C, the heat flux through
the frozen layer is conductive:

$$
q = \frac{k\,|T_s|}{z}
$$

Advancing the front by $dz$ releases the latent heat of the water it freezes,
$L\,w\,dz$, where $w$ is the volumetric water content. Equating:

$$
L\,w\,\frac{dz}{dt} = \frac{k\,|T_s|}{z}
\quad\Longrightarrow\quad
z\,dz = \frac{k\,|T_s|}{L\,w}\,dt
$$

Integrating from zero depth:

$$
\frac{z^2}{2} = \frac{k}{L\,w}\int |T_s|\,dt
\quad\Longrightarrow\quad
z = \sqrt{\frac{2k}{L\,w}\,\mathrm{AFI}}
\;=\; C\sqrt{\mathrm{AFI}}
$$

where $\mathrm{AFI} = \int |T_s|\,dt$ is the air freezing index in
degree-days and $C$ lumps conductivity, latent heat and water content. The
modified Berggren correction multiplies $C$ by a coefficient accounting for
sensible heat, which the implementation absorbs into the fitted $C$.

**The square root is the physics**: the frozen layer insulates what lies
beneath it, so each additional centimeter of penetration is harder won than
the last.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/frost-depth-dark.svg">
  <img alt="Top: freezing index against day for an open-ended accumulation, which rises monotonically through a shaded thaw period, and a thirty-day windowed index, which falls during the thaw. Bottom: the frost depths implied by each, where the windowed version retreats during the thaw and the open-ended one does not." src="figures/frost-depth-light.svg">
</picture>

### 5.5 Why the index is windowed

The integral above runs from the start of freezing. Taken literally over a
season, it can only increase — so a thaw in the middle of winter leaves the
modeled frost depth unchanged, and by March every northern cell looks
maximally frozen regardless of what February did.

A **windowed** index relaxes through a thaw, as the upper panel shows. This is
not merely cosmetic: the lower panel shows the modeled depth retreating, which
matches the physical reality that a thaw melts the frozen layer from the top
and the front retreats. The window length is a calibration parameter standing
in for the thermal memory of the ground.

---

## 6. Corrosion and salt

### 6.1 Time of wetness

Atmospheric corrosion is **electrochemical**: it requires an electrolyte film
on the metal. Dry metal in hot air does not corrode appreciably; wet metal does.
ISO 9223 defines time of wetness as the hours with RH > 80% and T > 0 °C.

The implementation uses a continuous $[0,1]$ daily estimate rather than an hour
count, combining a humidity score, a dew boost and a precipitation term, gated
by a temperature penalty so that frozen conditions do not count as wet. The
continuous form exists for the same reason the phase ramp does: a hard RH
threshold produces a discontinuity at the 80% contour, which then appears as a
boundary in the corrosion field that no physical boundary explains.

### 6.2 Marine aerosol

Sea salt is produced by bursting bubbles in whitecaps, so production begins
only once whitecaps form. The Monahan & O'Muircheartaigh parameterization:

$$
W = a\,\max(U - U_0,\ 0)^{b}, \qquad b \approx 3.4,\quad U_0 \approx 3\text{–}4\ \text{m/s}
$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/salt-spray-dark.svg">
  <img alt="Left: whitecap fraction against wind speed, exactly zero below a dashed threshold at three meters per second and rising steeply above it. Right: inland decay length rising linearly with wind speed, annotated at 5, 15 and 25 meters per second." src="figures/salt-spray-light.svg">
</picture>

Two consequences follow from the shape of that curve. The **threshold** means
there is a wind speed below which coastal corrosion simply does not advance,
so the annual mean wind is the wrong statistic entirely. The **exponent near
3.4** means production is dominated by a handful of storm days: doubling the
wind raises production more than tenfold.

**Inland reach is meteorological.** Treating the aerosol as advected inland
while depositing at a rate proportional to its concentration gives
$dC/dx = -C/L$, hence exponential decay $C(x) = C_0 e^{-x/L}$ — and the decay
length itself grows with wind speed:

$$
L = L_0\left(1 + \frac{U}{U_{\text{ref}}}\right)
$$

because faster air carries particles further before they settle. The salt
exposure of an inland substation is therefore a function of the weather, not a
fixed property of its distance from the coast.

---

## 7. Flood and tropical cyclone

**Flood support** separates liquid precipitation from snow water equivalent
using a wet-bulb proxy, and treats **rain-on-snow** explicitly. That
combination is singled out because it is the one that produces the most severe
runoff: rain supplies water while simultaneously melting the stored snowpack,
so the catchment receives more water than fell.

**Tropical cyclone** carries Saffir–Simpson category, dynamic pressure
$q = \tfrac12\rho U^2$, duration above threshold, integrated wind energy, the
onshore component and surge exposure. Duration and integrated energy appear
alongside peak gust because structural failure is frequently a **cumulative**
process: hardware works loose, foundations soften, and the span that fails does
so in hour six rather than at the peak.

---

## 8. From index to decision

Each hazard produces a per-cell, per-day index in $[0,1]$ on a common grid.

**Normalization makes hazards comparable. It does not make them
probabilities.** An ice index of 0.8 does not mean an 80% chance of anything;
it means the modeled ice load sits at the 80th percentile of the normalization
range chosen for that hazard. Two implications follow:

1. **The normalization cap is editorial.** It sets what "1.0" means, and it
   must be held fixed across a study or indices from different runs are not
   comparable.
2. **Converting to expected loss requires more than the index** — an asset
   inventory, a fragility relation and an exposure model. That is
   [`rsk`](https://github.com/joe-hagerty-dsml/rsk), deliberately a separate
   library, because the hazard field is a property of the world while the
   consequence is a property of the utility.

---

## 9. Validation

Kernels are validated against analytic limits and published behavior, never
against a previous version of themselves. The conformance suite
(`src/hazard_platform/validation/`) checks, among others:

| Check | Why it would otherwise go wrong |
|---|---|
| Heat balance converges and matches IEEE 738 worked examples | A non-converged fixed point returns a plausible temperature |
| Frost depth scales as $\sqrt{\mathrm{AFI}}$ | A linear fit looks fine over one winter and fails over three |
| Whitecap fraction is zero below threshold, monotone above | A smooth fit through the origin overstates calm-weather salt |
| Phase fractions are continuous and sum to one | Discontinuity produces grid seams indistinguishable from fronts |
| Den Hartog margin changes sign where the criterion says | A margin that never crosses zero silently disables the hazard |

---

## Bibliography

1. IEEE Std 738-2012. *Standard for Calculating the Current-Temperature Relationship of Bare Overhead Conductors*. IEEE.
2. Den Hartog, J. P. (1932). Transmission Line Vibration Due to Sleet. *Transactions of the AIEE*, 51(4), 1074–1076.
3. Den Hartog, J. P. (1956). *Mechanical Vibrations* (4th ed.). McGraw-Hill. — the quasi-steady derivation in §3.3.
4. CIGRÉ WG B2.16 (2007). *Modelling of Aeolian Vibration of Single Conductors*. Technical Brochure 273.
5. Makkonen, L. (2000). Models for the growth of rime, glaze, icicles and wet snow on structures. *Philosophical Transactions of the Royal Society A*, 358(1776), 2913–2939.
6. Farzaneh, M. (ed.) (2008). *Atmospheric Icing of Power Networks*. Springer.
7. Hargreaves, G. H., & Samani, Z. A. (1985). Reference Crop Evapotranspiration from Temperature. *Applied Engineering in Agriculture*, 1(2), 96–99.
8. ISO 9223:2012. *Corrosion of metals and alloys — Corrosivity of atmospheres — Classification, determination and estimation*.
9. Monahan, E. C., & O'Muircheartaigh, I. (1980). Optimal Power-Law Description of Oceanic Whitecap Coverage. *Journal of Physical Oceanography*, 10(12), 2094–2099.
10. Aldrich, H. P. (1956). Frost Penetration Below Highway and Airfield Pavements. *Highway Research Board Bulletin*, 135. — the modified Berggren coefficient.
11. Lunardini, V. J. (1981). *Heat Transfer in Cold Climates*. Van Nostrand Reinhold. — the Stefan derivation in §5.4.
12. ASCE Manual 74 (2020). *Guidelines for Electrical Transmission Line Structural Loading* (4th ed.). ASCE.
