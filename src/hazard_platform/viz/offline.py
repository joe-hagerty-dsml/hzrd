"""Self-contained HTML: no CDN, no tile server, no runtime network at all.

Why this exists
---------------

Every generated dashboard page loaded plotly from ``cdn.plot.ly``, MathJax from
``cdn.jsdelivr.net``, and basemap raster tiles from CARTO at render time. On any
machine where those hosts are blocked - a corporate proxy, an air-gapped
analysis box, a browser extension - the result is not a degraded page but a
**blank** one: plotly is the renderer, so losing it loses every figure.

A page that only works with internet access is not much use as an artifact you
hand to someone, so everything needed is embedded.

The version mismatch this also fixes
------------------------------------

The pages requested ``plotly-2.35.2.min.js`` while the figures were serialised
by plotly.py **6.6.0**. That mostly works and is nobody's intention: the
bundled script is by construction the one matching the library that wrote the
JSON.

What is given up
----------------

The basemap. ``carto-positron`` is a raster tile layer fetched per pan and zoom,
and there is no offline equivalent - so the map traces use plotly's
``white-bg`` style, which draws the markers on a blank ground and requests
nothing. Geographic context then has to come from a drawn outline rather than
from the basemap, which is what :func:`state_outline_layer` is for.

Cost: about 4.8 MB per page for the plotly bundle. On a 40 MB dashboard page
that is noise; on a small standalone figure it is not, which is why
:func:`plotly_script_tag` can still be pointed at a CDN deliberately.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "OFFLINE_BASEMAP",
    "assert_self_contained",
    "assert_traces_present",
    "bundled_plotly_js",
    "external_requests",
    "offline_mapbox_layout",
    "plotly_script_tag",
    "rendered_trace_names",
    "state_outline_layer",
]

#: Mapbox style that requests no tiles. ``white-bg`` is plotly's blank ground;
#: every other style in the mapbox family fetches raster tiles at render time.
OFFLINE_BASEMAP = "white-bg"

#: Hosts a generated page must not FETCH FROM. See
#: :func:`assert_self_contained` for why the check is on resource attributes
#: and map styles rather than on these strings appearing anywhere.
_FORBIDDEN_HOSTS = (
    "cdn.plot.ly",
    "cdn.jsdelivr.net",
    "unpkg.com",
    "cdnjs.cloudflare.com",
    "basemaps.cartocdn.com",
    "api.mapbox.com",
    "tile.openstreetmap.org",
)

#: Mapbox styles that render without fetching tiles. Every other style - and
#: plotly's default is ``basic``, which is tiled - requests raster imagery at
#: render time.
_TILELESS_STYLES = frozenset({"white-bg", "none", ""})

#: Matches an HTML attribute that makes the browser fetch something: a script,
#: a stylesheet, an image, an iframe. This is what a page actually requests,
#: as opposed to a hostname that merely appears in it.
_RESOURCE_ATTR = re.compile(
    r"""(?:src|href)\s*=\s*["'](https?://[^"']+)["']""", re.IGNORECASE,
)

#: Matches an inline ``<script>`` body, which is stripped before scanning.
#: The bundled plotly.js is 4.8 MB and legitimately contains
#: ``api.mapbox.com``, ``basemaps.cartocdn.com`` and the rest inside its
#: built-in map-style definitions - strings it only uses if a figure asks for
#: a tiled style. Scanning them as if they were requests is what made the
#: first version of this guard fail on a page that was in fact self-contained.
_INLINE_SCRIPT = re.compile(
    r"<script(?![^>]*\ssrc=)[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL,
)


@functools.lru_cache(maxsize=1)
def bundled_plotly_js() -> str:
    """The plotly.js shipped with the installed plotly.py, as a string.

    Cached: it is nearly 5 MB and a dashboard embeds it once per page.
    """
    import plotly

    path = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    if not path.exists():  # pragma: no cover - depends on the wheel layout
        raise FileNotFoundError(
            f"no bundled plotly.js at {path}; the installed plotly wheel does "
            "not carry one, so a page cannot be made self-contained without a "
            "CDN",
        )
    return path.read_text(encoding="utf-8")


def plotly_script_tag(*, offline: bool = True) -> str:
    """A ``<script>`` tag that provides plotly, inline by default.

    Pass ``offline=False`` only where page weight matters more than working
    without a network, and say so where you do.
    """
    if not offline:
        import plotly

        major = plotly.__version__.split(".")[0]
        logger.warning(
            "emitting a CDN plotly tag: the page will be blank wherever "
            "cdn.plot.ly is blocked",
        )
        return (
            f'<script src="https://cdn.plot.ly/plotly-{major}.min.js"></script>'
        )
    return f"<script>{bundled_plotly_js()}</script>"


def state_outline_layer(
    geometry: object,
    *,
    color: str = "#444",
    width: float = 1.4,
) -> list[dict]:
    """A mapbox layer drawing a polygon outline, for use without a basemap.

    With :data:`OFFLINE_BASEMAP` there is no coastline under the markers, so
    the domain boundary has to be drawn or the reader is looking at a cloud of
    points in empty space. Accepts anything with ``__geo_interface__`` - a
    shapely geometry or a GeoJSON mapping.
    """
    if geometry is None:
        return []
    shape = getattr(geometry, "__geo_interface__", geometry)
    return [{
        "source": {"type": "Feature", "geometry": shape, "properties": {}},
        "type": "line",
        "color": color,
        "line": {"width": width},
        "below": "traces",
    }]


def offline_mapbox_layout(
    *,
    center_lon: float,
    center_lat: float,
    zoom: float,
    outline: object = None,
) -> dict:
    """Mapbox layout dict that renders without any network request."""
    return {
        "style": OFFLINE_BASEMAP,
        "center": {"lon": center_lon, "lat": center_lat},
        "zoom": zoom,
        "layers": state_outline_layer(outline),
    }


def external_requests(html: str | Path) -> dict[str, list[str]]:
    """What a page would actually fetch: resource URLs and tiled map styles.

    Inline ``<script>`` bodies are stripped first, and that is the whole
    subtlety. The bundled plotly.js contains ``api.mapbox.com``,
    ``basemaps.cartocdn.com`` and ``tile.openstreetmap.org`` inside its
    built-in style table - strings it uses only when a figure asks for a tiled
    style. A guard that greps the page for hostnames therefore fails on a page
    that is genuinely self-contained, which is exactly what the first version
    of this one did.

    So: hostnames are read out of ``src``/``href`` attributes, which are
    requests, and tile fetching is detected from the map ``style`` each figure
    declares, which is where the decision actually lives.
    """
    text = Path(html).read_text(errors="replace") if isinstance(html, Path) else html
    without_inline = _INLINE_SCRIPT.sub("", text)
    urls = sorted({m.group(1) for m in _RESOURCE_ATTR.finditer(without_inline)})
    # Templates carry DEFAULTS, not requests. plotly's default template sets
    # `layout.template.layout.mapbox.style = "light"`, which is tiled - and it
    # is inert both for a figure with no mapbox subplot and for one that sets
    # its own style. Scanning it flagged a page that fetches nothing.
    scannable = _strip_templates(text)
    styles = sorted({
        style
        for style in re.findall(r'"mapbox"\s*:\s*\{\s*"style"\s*:\s*"([a-z0-9_-]*)"', scannable)
        if style not in _TILELESS_STYLES
    })
    return {"urls": urls, "tiled_styles": styles}


def _strip_templates(text: str) -> str:
    """Remove every ``"template":{...}`` object, matching braces.

    Regex cannot match a balanced object, and the template is deeply nested
    with its own quoted braces, so this walks the string instead. Returns the
    text unchanged if a template is unterminated, which is safer than
    truncating the half that holds the real layout.
    """
    out: list[str] = []
    cursor = 0
    marker = '"template":'
    while (start := text.find(marker, cursor)) != -1:
        out.append(text[cursor:start])
        brace = text.find("{", start)
        if brace == -1:
            break
        depth, index, in_string, escaped = 0, brace, False, False
        while index < len(text):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        if depth != 0:
            return text
        cursor = index + 1
    out.append(text[cursor:])
    return "".join(out)


#: Matches a plotly trace ``"name"`` in a rendered page.
_TRACE_NAME = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"')


def rendered_trace_names(html: str | Path) -> set[str]:
    """Decoded trace names from a rendered page, for verifying what it drew.

    Exists because checking a page for a label with ``in`` is unreliable and
    repeatedly fooled me. Plotly's JSON encoder escapes a forward slash as
    ``\u002f`` - for HTML safety, so a label can never close a ``</script>``
    tag - and an em dash as ``\u2014``. So ``"Ocean / sea / bay (NHD)" in html``
    is **False** for a page that contains exactly that trace, and the obvious
    conclusion ("the ocean layer is missing") is wrong.

    The labels that tripped it were precisely the two containing a slash,
    while every slash-free one matched - which is the signature of an encoding
    problem rather than a missing trace, and worth recognising quickly.

    Returns the names with escapes decoded, so a caller can compare against
    the label it asked for.
    """
    text = Path(html).read_text(errors="replace") if isinstance(html, Path) else html
    names: set[str] = set()
    for match in _TRACE_NAME.finditer(text):
        raw = match.group(1)
        try:
            names.add(json.loads(f'"{raw}"'))
        except json.JSONDecodeError:
            names.add(raw)
    return names


def assert_traces_present(
    html: str | Path, expected: tuple[str, ...], *, prefix: bool = True,
) -> None:
    """Raise unless every name in ``expected`` appears as a drawn trace.

    ``prefix`` matches on the start of the name, because a trace label usually
    carries a feature count - ``"Lakes & reservoirs (NHD) (721)"`` - and the
    count is not known to the caller.
    """
    drawn = rendered_trace_names(html)
    missing = [
        want for want in expected
        if not any(
            name.startswith(want) if prefix else name == want for name in drawn
        )
    ]
    if missing:
        raise AssertionError(
            f"page is missing trace(s): {', '.join(missing)}. "
            f"Drawn: {', '.join(sorted(drawn)[:12])}",
        )


def assert_self_contained(html: str | Path, *, allow: tuple[str, ...] = ()) -> None:
    """Raise if ``html`` would fetch anything when opened.

    The guard that matters: every one of these pages was self-contained in
    intent and none was in fact, because a ``<script src>`` in a template is
    invisible until the page is opened somewhere the host is blocked - and
    then it fails completely rather than visibly.

    ``allow`` names hosts whose absence only degrades the page. MathJax
    qualifies: without it a formula renders as its own LaTeX source. Plotly
    never does, because plotly is the renderer.
    """
    found = external_requests(html)
    problems: list[str] = []
    for url in found["urls"]:
        host = url.split("/")[2] if "//" in url else url
        if any(a in host for a in allow):
            continue
        problems.append(f"fetches {url}")
    problems += [
        f"declares the tiled map style {style!r}"
        for style in found["tiled_styles"]
    ]
    if problems:
        raise AssertionError(
            "page will not render fully where its hosts are blocked: "
            + "; ".join(problems)
            + ". Use plotly_script_tag() and OFFLINE_BASEMAP.",
        )
