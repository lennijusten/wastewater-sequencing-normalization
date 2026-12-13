"""
Shared plotting configuration for WW-MGS normalization manuscript.

Provides consistent styling, colors, site ordering, and MMWR smoothing
for all figures. Uses site_name (public names) as the primary identifier.
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# =============================================================================
# Font and style
# =============================================================================

FONT_FAMILY = "sans-serif"
FONT_SANS_SERIF = ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"]
FONT_SIZE_BASE = 14
FONT_SIZE_SMALL = 12
FONT_SIZE_LARGE = 18
FONT_WEIGHT = "normal"
DPI = 300

# Line and scatter defaults
LINE_WIDTH = 2.5
LINE_WIDTH_THIN = 1.5
LINE_ALPHA = 0.8
SCATTER_SIZE = 20
SCATTER_SIZE_SMALL = 10
SCATTER_ALPHA = 0.6

# Legend
LEGEND_FONTSIZE = FONT_SIZE_SMALL
LEGEND_FRAMEON = False

# =============================================================================
# Pathogen ordering and labels
# =============================================================================

PATHOGEN_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "RSV", "HMPV",
    "Norovirus", "Rotavirus", "Enterovirus D68",
]

# Display names — short labels used as plot/axis labels (canonical reference).
# Internal pathogen keys map to manuscript-style display names.
PATHOGEN_DISPLAY = {
    "Enterovirus D68": "EV-D68",
    "Norovirus GII": "Norovirus",
    "Influenza (combined)": "Influenza",
}

# =============================================================================
# Normalization method ordering and labels
# =============================================================================

# Logical ordering: baseline → compositional → diet-associated fecal viruses → endogenous human markers
NORM_ORDER = ["ra", "rrna", "pmmov", "tobrfv", "tobamovirus", "human", "crassvirales", "sabc"]

NORM_LABELS = {
    "ra": "$A_{total}$",
    "rrna": "$A_{non\\text{-}rRNA}$",
    "pmmov": "$A_{PMMoV}$",
    "tobrfv": "$A_{ToBRFV}$",
    "tobamovirus": "$A_{Tobamovirus}$",
    "human": "$A_{human}$",
    "crassvirales": "$A_{Crassvirales}$",
    "sabc": "$A_{SABC}$",
}

# Short labels for tight spaces (heatmaps, etc.)
NORM_LABELS_SHORT = {
    "ra": "$A_{total}$",
    "rrna": "$A_{non-rRNA}$",
    "pmmov": "$A_{PMMoV}$",
    "tobrfv": "$A_{ToBRFV}$",
    "tobamovirus": "$A_{Tobamo.}$",
    "human": "$A_{human}$",
    "crassvirales": "$A_{Crass.}$",
    "sabc": "$A_{SABC}$",
}

# Plain-text labels (no LaTeX) for CSV/markdown table generators.
NORM_LABELS_PLAIN = {
    "ra": "A_total",
    "rrna": "A_non-rRNA",
    "pmmov": "A_PMMoV",
    "tobrfv": "A_ToBRFV",
    "tobamovirus": "A_Tobamovirus",
    "human": "A_human",
    "crassvirales": "A_Crassvirales",
    "sabc": "A_SABC",
}

# =============================================================================
# Comparison source labels and colors
# =============================================================================

SOURCE_LABELS = {
    "pcr": "Wastewater PCR",
    "epic": "Epic Cosmos",
    "nhsn": "NHSN HRD",
}

SOURCE_COLORS = {
    "pcr": "#1b9e77",
    "Wastewater PCR": "#1b9e77",
    "epic": "#d95f02",
    "Epic clinical": "#d95f02",
    "nhsn": "#e7298a",
    "NHSN HRD": "#e7298a",
}

# =============================================================================
# Highlighted sites (for pathogen abundance, marker panels, etc.)
# =============================================================================

HIGHLIGHT_ENTRIES = [
    {"site": "Columbia WWTP, MO",     "label": "Columbia WWTP, MO"},
    {"site": "Boston DITP North, MA", "label": "Boston DITP North, MA"},
    {"site": "Riverside WQCP, CA",    "label": "Riverside WQCP, CA"},
    {"site": "Boise RWF, ID",         "label": "Boise RWF, ID"},
    {"site": "Chicago (CHI-A), IL",   "label": "Chicago (CHI-A), IL"},
]


def iter_highlight_entries():
    """Yield (site, lab, label) tuples for each highlighted entry."""
    for e in HIGHLIGHT_ENTRIES:
        yield e["site"], "MU", e["label"]


HIGHLIGHT_SITES = [e["site"] for e in HIGHLIGHT_ENTRIES]
HIGHLIGHT_LABEL_BY_SITE = {e["site"]: e["label"] for e in HIGHLIGHT_ENTRIES}


def get_highlight_label(site, lab=None):
    """Return the legend label for a highlight site."""
    return HIGHLIGHT_LABEL_BY_SITE.get(site, site)

# =============================================================================
# State colors (Okabe-Ito palette, distinguishable with colour vision deficiency)
# =============================================================================

_tab10 = plt.cm.tab10.colors

STATE_COLORS = {
    "Missouri": "#D55E00",       # vermilion
    "Massachusetts": "#0072B2",  # blue
    "California": "#E69F00",     # orange
    "Florida": "#F0E442",        # yellow
    "Illinois": "#009E73",       # bluish green
    "New York": mcolors.rgb2hex(_tab10[8]),
    "Iowa": "#000000",           # black
    "Idaho": "#CC79A7",          # reddish purple
    "Oklahoma": "#56B4E9",       # sky blue
    "Hawaii": mcolors.rgb2hex(_tab10[9]),
}

# Region ordering for site sorting
REGION_ORDER = {
    "Northeast": 0, "Midwest": 1, "South": 2, "West": 3,
}

STATE_REGION = {
    "Massachusetts": "Northeast", "New York": "Northeast",
    "Illinois": "Midwest", "Iowa": "Midwest", "Missouri": "Midwest",
    "Florida": "South", "Oklahoma": "South",
    "California": "West", "Idaho": "West", "Hawaii": "West",
}


def _lighten_color(color, amount=0.3):
    """Lighten a color by mixing with white."""
    rgb = mcolors.to_rgb(color)
    return tuple(c + (1 - c) * amount for c in rgb)


def _darken_color(color, amount=0.3):
    """Darken a color by mixing with black."""
    rgb = mcolors.to_rgb(color)
    return tuple(c * (1 - amount) for c in rgb)


# =============================================================================
# Site color assignment (based on state, with lightening for multiple sites)
# =============================================================================

# Sites grouped by state for color assignment
_SITES_BY_STATE = {
    "California": [
        "Ontario, CA", "Palo Alto RWQCP, CA", "Riverside WQCP, CA",
        "Sacramento, CA", "Southern California, CA",
    ],
    "Florida": ["Miami-Dade CDWWTP, FL"],
    "Idaho": ["Boise RWF, ID"],
    "Illinois": [
        "Chicago (CHI-A), IL", "Chicago (CHI-B), IL",
        "Chicago (CHI-D1), IL", "Chicago (CHI-D2), IL",
    ],
    "Iowa": ["Ottumwa WPCF, IA"],
    "Massachusetts": [
        "Boston DITP North, MA", "Boston DITP South, MA",
    ],
    "Missouri": [
        "Bissell Point WWTP, MO", "Coldwater Creek WWTP, MO",
        "Columbia WWTP, MO", "Kansas City Blue River WWTP, MO",
        "Kansas City Westside WWTP, MO", "Lemay WWTP, MO",
        "Milan WWTF, MO", "Missouri River WWTP, MO", "Monett WWTP, MO",
    ],
    "Oklahoma": ["Central Oklahoma (OK-A), OK", "Central Oklahoma (OK-B), OK"],
}

_SITE_COLORS = {}
for state, sites in _SITES_BY_STATE.items():
    base = STATE_COLORS.get(state, "#888888")
    n = len(sites)
    for i, site in enumerate(sites):
        amount = i * 0.7 / max(n - 1, 1)  # spread evenly up to 0.7
        _SITE_COLORS[site] = mcolors.rgb2hex(_lighten_color(base, amount))

# Highlighted sites take the full state colour (swapped with the state's first
# site), so that the highlighted lines stay distinct from one another.
for _site in HIGHLIGHT_SITES:
    for _sites in _SITES_BY_STATE.values():
        if _site in _sites and _sites[0] != _site:
            _SITE_COLORS[_site], _SITE_COLORS[_sites[0]] = _SITE_COLORS[_sites[0]], _SITE_COLORS[_site]


def get_site_color(site_name):
    """Get color for a site_name."""
    return _SITE_COLORS.get(site_name, "#888888")


def get_state_color(state):
    """Get base color for a state."""
    return STATE_COLORS.get(state, "#888888")


def get_state_for_site(site_name):
    """Get state name from site_name (parses the state abbreviation after comma)."""
    for state, sites in _SITES_BY_STATE.items():
        if site_name in sites:
            return state
    # Fallback: parse from name
    parts = site_name.rsplit(", ", 1)
    if len(parts) == 2:
        abbrev = parts[1]
        abbrev_map = {
            "CA": "California", "FL": "Florida", "ID": "Idaho",
            "IL": "Illinois", "IA": "Iowa", "MA": "Massachusetts",
            "MO": "Missouri", "OK": "Oklahoma",
        }
        return abbrev_map.get(abbrev, "")
    return ""


# =============================================================================
# Site sorting
# =============================================================================

def get_sorted_sites(site_names, by_region=True):
    """Sort site names by region → state → name.

    Args:
        site_names: iterable of site_name strings
        by_region: if True, sort by region first

    Returns list of sorted site_names.
    """
    def sort_key(name):
        state = get_state_for_site(name)
        region = STATE_REGION.get(state, "ZZZ")
        region_idx = REGION_ORDER.get(region, 99)
        return (region_idx, state, name) if by_region else (state, name)

    return sorted(set(site_names), key=sort_key)


# =============================================================================
# Date formatting
# =============================================================================

def format_date_axis(ax, date_range_days=None, interval_months=None,
                     date_format="%b %Y", labelsize=None):
    """Apply consistent date axis formatting.

    By default, picks a tick interval based on the visible date range:
    2 months for ≤180 days, 4 months for ≤365 days, 6 months above. Pass
    ``interval_months`` to override (e.g. 8 months for very wide panels)
    or ``date_format`` to switch the strftime format (e.g. ``"%Y"`` for
    year-only ticks on long-span SI figures). ``labelsize`` overrides
    the default ``FONT_SIZE_BASE`` for callers that need tighter ticks.
    """
    if interval_months is not None:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    elif date_range_days is not None and date_range_days > 365:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    elif date_range_days is not None and date_range_days > 180:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    else:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right",
             fontsize=labelsize if labelsize is not None else FONT_SIZE_BASE)


# =============================================================================
# MMWR smoothing — re-export for back-compat
# =============================================================================
# The analytical kernel lives in `code/smoothing.py`; it is re-exported
# here so `from plot_config import calculate_mmwr_smoothed_trend` works.
from smoothing import calculate_mmwr_smoothed_trend  # noqa: F401, E402


# =============================================================================
# Figure utilities
# =============================================================================

def save_figure(fig, filepath, dpi=DPI):
    """Save figure as a PNG with consistent settings."""
    from pathlib import Path
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to {path}")


def add_panel_labels(fig, axes, labels=None, x_offset=-0.01, y_offset=0.12, fontsize=None):
    """Add panel labels (a, b, c, ...) to figure axes."""
    if labels is None:
        labels = [chr(ord("a") + i) for i in range(len(axes))]
    if fontsize is None:
        fontsize = FONT_SIZE_LARGE + 2
    for ax, label in zip(axes, labels):
        ax.text(
            x_offset, 1 + y_offset, label,
            transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", va="top", ha="right",
        )


def add_seasonal_shading(ax, date_min, date_max, alpha=0.3):
    """Add winter (blue) and summer (yellow) background shading."""
    start_year = date_min.year
    end_year = date_max.year + 1
    for year in range(start_year - 1, end_year + 1):
        ws = pd.Timestamp(f"{year}-12-01")
        we = pd.Timestamp(f"{year + 1}-03-01")
        s, e = max(ws, date_min), min(we, date_max)
        if s < e:
            ax.axvspan(s, e, color="#E6F2FF", alpha=alpha, zorder=0)
        ss = pd.Timestamp(f"{year}-06-01")
        se = pd.Timestamp(f"{year}-09-01")
        s, e = max(ss, date_min), min(se, date_max)
        if s < e:
            ax.axvspan(s, e, color="#FFF3B0", alpha=alpha, zorder=0)


def init_plotting_style():
    """Apply global matplotlib style settings."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.sans-serif": FONT_SANS_SERIF,
        "font.size": FONT_SIZE_BASE,
        "font.weight": FONT_WEIGHT,
        "axes.labelweight": FONT_WEIGHT,
        "axes.titleweight": FONT_WEIGHT,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
    })
