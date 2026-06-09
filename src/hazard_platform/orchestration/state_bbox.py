"""State code -> bounding box + FIPS lookup.

Hardcoded bbox table for the lower 48 states (and DC), pulled from the
Census TIGER state extents (rounded to 3 decimal degrees). RI is the
initial implementation focus; the other states are advertised so the CLI
can fail fast on a typo and the auto H3-resolution heuristic in
:func:`recommend_h3_resolution` can answer for any state.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateBBox:
    """Bounding box + FIPS + area for one US state."""

    code: str
    name: str
    fips: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    area_km2: float

    def as_dict(self) -> dict:
        return {
            "min_lon": self.min_lon,
            "min_lat": self.min_lat,
            "max_lon": self.max_lon,
            "max_lat": self.max_lat,
        }


# Census TIGER 2023 state extents rounded to 3 dp + USGS-listed land area.
STATE_BBOXES: dict[str, StateBBox] = {
    "AL": StateBBox("AL", "Alabama", "01", -88.473, 30.144, -84.889, 35.008, 131171),
    "AR": StateBBox("AR", "Arkansas", "05", -94.618, 33.004, -89.644, 36.500, 134771),
    "AZ": StateBBox("AZ", "Arizona", "04", -114.818, 31.332, -109.045, 37.004, 295233),
    "CA": StateBBox("CA", "California", "06", -124.482, 32.529, -114.131, 42.010, 423970),
    "CO": StateBBox("CO", "Colorado", "08", -109.060, 36.993, -102.041, 41.003, 269601),
    "CT": StateBBox("CT", "Connecticut", "09", -73.728, 40.980, -71.787, 42.050, 14357),
    "DC": StateBBox("DC", "DC", "11", -77.120, 38.791, -76.910, 38.996, 177),
    "DE": StateBBox("DE", "Delaware", "10", -75.789, 38.451, -75.049, 39.842, 6446),
    "FL": StateBBox("FL", "Florida", "12", -87.635, 24.523, -80.031, 31.001, 170304),
    "GA": StateBBox("GA", "Georgia", "13", -85.605, 30.358, -80.840, 35.001, 153910),
    "IA": StateBBox("IA", "Iowa", "19", -96.640, 40.378, -90.140, 43.501, 145746),
    "ID": StateBBox("ID", "Idaho", "16", -117.243, 41.988, -111.044, 49.001, 216443),
    "IL": StateBBox("IL", "Illinois", "17", -91.513, 36.970, -87.020, 42.508, 149995),
    "IN": StateBBox("IN", "Indiana", "18", -88.098, 37.772, -84.785, 41.761, 94326),
    "KS": StateBBox("KS", "Kansas", "20", -102.052, 36.993, -94.589, 40.003, 213100),
    "KY": StateBBox("KY", "Kentucky", "21", -89.572, 36.498, -81.965, 39.147, 104656),
    "LA": StateBBox("LA", "Louisiana", "22", -94.043, 28.928, -88.817, 33.020, 135659),
    "MA": StateBBox("MA", "Massachusetts", "25", -73.508, 41.187, -69.928, 42.887, 27336),
    "MD": StateBBox("MD", "Maryland", "24", -79.487, 37.886, -75.049, 39.723, 32131),
    "ME": StateBBox("ME", "Maine", "23", -71.084, 42.977, -66.949, 47.460, 91633),
    "MI": StateBBox("MI", "Michigan", "26", -90.418, 41.696, -82.413, 48.306, 250487),
    "MN": StateBBox("MN", "Minnesota", "27", -97.239, 43.499, -89.483, 49.385, 225163),
    "MO": StateBBox("MO", "Missouri", "29", -95.774, 35.996, -89.099, 40.614, 180540),
    "MS": StateBBox("MS", "Mississippi", "28", -91.655, 30.174, -88.098, 34.996, 125438),
    "MT": StateBBox("MT", "Montana", "30", -116.050, 44.358, -104.040, 49.001, 380831),
    "NC": StateBBox("NC", "North Carolina", "37", -84.322, 33.842, -75.460, 36.588, 139391),
    "ND": StateBBox("ND", "North Dakota", "38", -104.049, 45.935, -96.554, 49.001, 183108),
    "NE": StateBBox("NE", "Nebraska", "31", -104.053, 39.999, -95.308, 43.002, 200330),
    "NH": StateBBox("NH", "New Hampshire", "33", -72.557, 42.697, -70.604, 45.305, 24214),
    "NJ": StateBBox("NJ", "New Jersey", "34", -75.560, 38.928, -73.894, 41.357, 22591),
    "NM": StateBBox("NM", "New Mexico", "35", -109.050, 31.332, -103.001, 37.000, 314917),
    "NV": StateBBox("NV", "Nevada", "32", -120.005, 35.001, -114.040, 42.000, 286380),
    "NY": StateBBox("NY", "New York", "36", -79.763, 40.496, -71.856, 45.016, 141297),
    "OH": StateBBox("OH", "Ohio", "39", -84.820, 38.403, -80.519, 41.978, 116098),
    "OK": StateBBox("OK", "Oklahoma", "40", -103.003, 33.616, -94.431, 37.002, 181037),
    "OR": StateBBox("OR", "Oregon", "41", -124.566, 41.992, -116.463, 46.292, 254799),
    "PA": StateBBox("PA", "Pennsylvania", "42", -80.520, 39.720, -74.690, 42.270, 119283),
    "RI": StateBBox("RI", "Rhode Island", "44", -71.907, 41.095, -71.120, 42.019, 3144),
    "SC": StateBBox("SC", "South Carolina", "45", -83.354, 32.034, -78.541, 35.215, 82933),
    "SD": StateBBox("SD", "South Dakota", "46", -104.058, 42.480, -96.436, 45.945, 199729),
    "TN": StateBBox("TN", "Tennessee", "47", -90.310, 34.983, -81.647, 36.679, 109153),
    "TX": StateBBox("TX", "Texas", "48", -106.646, 25.840, -93.508, 36.501, 695662),
    "UT": StateBBox("UT", "Utah", "49", -114.053, 36.998, -109.041, 42.002, 219882),
    "VA": StateBBox("VA", "Virginia", "51", -83.675, 36.541, -75.242, 39.466, 110787),
    "VT": StateBBox("VT", "Vermont", "50", -73.438, 42.726, -71.464, 45.017, 24906),
    "WA": StateBBox("WA", "Washington", "53", -124.736, 45.544, -116.917, 49.002, 184661),
    "WI": StateBBox("WI", "Wisconsin", "55", -92.889, 42.491, -86.805, 47.080, 169635),
    "WV": StateBBox("WV", "West Virginia", "54", -82.644, 37.202, -77.719, 40.638, 62756),
    "WY": StateBBox("WY", "Wyoming", "56", -111.057, 40.995, -104.052, 45.006, 253335),
}


def bbox_for_state(code: str) -> StateBBox:
    """Return the :class:`StateBBox` for a 2-letter state code (case-insensitive)."""
    key = code.upper()
    if key not in STATE_BBOXES:
        raise ValueError(
            f"unknown state code {code!r}; known: {sorted(STATE_BBOXES)}"
        )
    return STATE_BBOXES[key]


def recommend_h3_resolution(state: StateBBox) -> int:
    """Pick an H3 resolution that keeps the canonical grid pandas-viable.

    Heuristic by area so the pipelines (currently pure pandas) don't blow
    up RAM at multi-million-cell states. Override with ``--h3-resolution``
    when you have the Spark/Delta publish path wired in.

    Cell counts are approximate per `h3.cell_area`:
        res 10 ~ 0.015 km² / cell  -> ~70 m hex
        res 9  ~ 0.105 km² / cell  -> ~330 m hex
        res 8  ~ 0.737 km² / cell  -> ~870 m hex
        res 7  ~ 5.161 km² / cell  -> ~2.3 km hex
    """
    a = state.area_km2
    if a <= 5_000:
        return 10  # 70 m hex (RI fits here ~440k cells)
    if a <= 50_000:
        return 9
    if a <= 200_000:
        return 8
    return 7
