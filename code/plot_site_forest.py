#!/usr/bin/env python
"""
Per-site normalization benefit (forest / arrow plot).

Each arrow starts at R(A_total) and ends at R(A_Tobamovirus), colored by
comparison source. Sites sorted by region/state/name.

Columns = pathogens. Rows = sites.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *

init_plotting_style()
from compute_correlations import load_correlations

FIGURES_DIR = Path(__file__).parent.parent / 'figures'


def compute_delta_r(df, norm_method='best', candidate_norms=None):
    """Compute ΔR per site×pathogen from a correlation dataframe."""
    sub = df[df['spearman_r'].notna()].copy()
    rows = []
    for (site, pathogen), grp in sub.groupby(['site_name', 'pathogen']):
        r_ra_row = grp[grp['mgs_normalization'] == 'ra']
        if r_ra_row.empty:
            continue
        r_ra = r_ra_row['spearman_r'].iloc[0]

        if norm_method == 'best':
            if candidate_norms is None:
                candidate_norms = ['pmmov', 'tobrfv', 'tobamovirus', 'rrna']
            norm_rows = grp[grp['mgs_normalization'].isin(candidate_norms)]
            if norm_rows.empty:
                continue
            best_idx = norm_rows['spearman_r'].idxmax()
            r_norm = norm_rows.loc[best_idx, 'spearman_r']
            best_norm = norm_rows.loc[best_idx, 'mgs_normalization']
        else:
            norm_row = grp[grp['mgs_normalization'] == norm_method]
            if norm_row.empty:
                continue
            r_norm = norm_row['spearman_r'].iloc[0]
            best_norm = norm_method

        rows.append({
            'site_name': site,
            'pathogen': pathogen,
            'r_ra': r_ra,
            'r_best': r_norm,
            'best_norm': best_norm,
            'delta_r': r_norm - r_ra,
        })
    return pd.DataFrame(rows)

# Respiratory viruses first, then GI/enteric viruses
PATHOGENS = ['SARS-CoV-2', 'Influenza A', 'Influenza B', 'RSV', 'HMPV',
             'Norovirus', 'Rotavirus', 'Enterovirus D68']

SOURCE_COLORS = {
    'Wastewater PCR': '#1b9e77',
    'Epic Cosmos': '#d95f02',
    'NHSN HRD': '#e7298a',
}
SOURCE_ORDER = ['Wastewater PCR', 'Epic Cosmos', 'NHSN HRD']


def _load_all_delta_r():
    """Load ΔR for Tobamovirus normalization across all sources."""
    df = load_correlations()
    source_map = {
        'pcr': 'Wastewater PCR',
        'epic': 'Epic Cosmos',
        'nhsn': 'NHSN HRD',
    }

    all_dr = []
    for source_key, source_label in source_map.items():
        source_df = df[df['source'] == source_key].copy()
        if source_df.empty:
            continue
        dr = compute_delta_r(
            source_df,
            norm_method='tobamovirus',
        )
        if not dr.empty:
            dr['source'] = source_label
            all_dr.append(dr)

    return pd.concat(all_dr, ignore_index=True) if all_dr else pd.DataFrame()


def plot_site_forest(save_path=None):
    """Create per-site forest plot."""

    all_dr = _load_all_delta_r()
    if all_dr.empty:
        print("No data")
        return None

    sorted_sites = get_sorted_sites(all_dr['site_name'].unique().tolist())
    site_display = {s: s for s in sorted_sites}
    n_sites = len(sorted_sites)

    sources_present = [s for s in SOURCE_ORDER if s in all_dr['source'].unique()]
    n_sources = len(sources_present)

    pathogens_with_data = [p for p in PATHOGENS if p in all_dr['pathogen'].unique()]
    n_cols = len(pathogens_with_data)

    # Layout
    arrow_spacing = 0.16
    group_spacing = 0.24
    group_height = n_sources * arrow_spacing + group_spacing

    fig_height = max(5, n_sites * group_height * 0.33 + 2)
    fig = plt.figure(figsize=(11.69, fig_height))

    gs = gridspec.GridSpec(
        1, n_cols, figure=fig,
        wspace=0.06,
        left=0.20, right=0.98, top=0.88, bottom=0.06,
    )

    # Global x-limits
    all_r = pd.concat([all_dr['r_ra'], all_dr['r_best']]).dropna()
    xmin = min(all_r.min() - 0.08, -0.5)
    xmax = max(all_r.max() + 0.08, 1.0)

    for col_idx, pathogen in enumerate(pathogens_with_data):
        ax = fig.add_subplot(gs[0, col_idx])
        pdata = all_dr[all_dr['pathogen'] == pathogen]

        # Use global site list for consistent y-alignment across columns
        pathogen_sites = sorted_sites
        pathogen_display = [site_display[s] for s in pathogen_sites]

        for site_idx, site in enumerate(pathogen_sites):
            site_data = pdata[pdata['site_name'] == site]
            y_center = site_idx * group_height

            for src_idx, source in enumerate(sources_present):
                src_row = site_data[site_data['source'] == source]
                if src_row.empty:
                    continue

                r_ra = src_row['r_ra'].iloc[0]
                r_best = src_row['r_best'].iloc[0]
                dr = r_best - r_ra
                y = y_center + (src_idx - (n_sources - 1) / 2) * arrow_spacing
                color = SOURCE_COLORS[source]

                if abs(dr) < 0.015:
                    ax.plot(r_ra, y, 'o', color=color, markersize=2.5, zorder=4)
                else:
                    ax.annotate(
                        '', xy=(r_best, y), xytext=(r_ra, y),
                        arrowprops=dict(
                            arrowstyle='->,head_width=0.15,head_length=0.1',
                            color=color, lw=1.2, alpha=0.85,
                        ), zorder=2,
                    )
                ax.plot(r_ra, y, 'o', color=color, markersize=2.5, zorder=4)

        # Dividing lines between sites
        for site_idx in range(len(pathogen_sites) - 1):
            y_div = (site_idx + 0.5) * group_height
            ax.axhline(y=y_div, color='#dddddd', linewidth=0.4, zorder=0)

        ax.axvline(x=0, color='gray', linestyle=':', linewidth=0.5, alpha=0.4, zorder=1)
        ax.set_xlim(xmin, xmax)

        y_ticks = [i * group_height for i in range(len(pathogen_sites))]
        ax.set_yticks(y_ticks)
        if col_idx == 0:
            ax.set_yticklabels(pathogen_display, fontsize=12)
        else:
            ax.set_yticklabels([])

        ax.set_ylim(-group_height * 0.6,
                     (len(pathogen_sites) - 1) * group_height + group_height * 0.6)
        ax.invert_yaxis()

        display_name = PATHOGEN_DISPLAY.get(pathogen, pathogen)
        ax.set_title(display_name, fontsize=11, fontweight='bold', pad=10)
        ax.grid(True, axis='x', alpha=0.2, zorder=0)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        import numpy as _np
        from matplotlib.ticker import FuncFormatter
        ax.set_xticks([t for t in _np.arange(-1.0, 1.5, 0.5) if xmin <= t <= xmax])
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, p: f"{x:g}"))
        ax.tick_params(labelsize=10, width=0.4, length=2)

        if col_idx == n_cols // 2:
            ax.set_xlabel('Spearman R', fontsize=13)


    # Legend — two columns: sources on left, symbols on right
    from matplotlib.patches import FancyArrowPatch

    class ArrowHandler:
        def legend_artist(self, legend, orig_handle, fontsize, handlebox):
            x0, y0 = handlebox.xdescent, handlebox.ydescent
            w, h = handlebox.width, handlebox.height
            arrow = FancyArrowPatch(
                (x0, y0 + h / 2), (x0 + w, y0 + h / 2),
                arrowstyle='->,head_width=3,head_length=2',
                color='gray', lw=1.5, alpha=0.85,
                mutation_scale=1,
            )
            handlebox.add_artist(arrow)
            return arrow

    # Pad sources to 3 rows, symbols to 3 rows (with blank spacer)
    source_handles = [
        Line2D([0], [0], color=SOURCE_COLORS[s], lw=2, label=s, alpha=0.85)
        for s in sources_present
    ]
    dot_handle = Line2D([0], [0], marker='o', linestyle='None', markerfacecolor='black',
                        markeredgecolor='none', markersize=5, label='$R$($A_{total}$)')
    arrow_handle = Line2D([], [], label='$\\Delta R$ ($A_{Tobamovirus}$)')

    # Build legend with ncol=2: first col = sources, second col = symbols
    all_handles = source_handles.copy()
    # Pad to ensure 2-col layout: sources fill left col, symbols fill right
    while len(all_handles) < 3:
        blank = Line2D([], [], label=' ')
        all_handles.append(blank)
    all_handles.extend([dot_handle, arrow_handle])

    # Two separate legends side by side, left-aligned with first panel
    leg1 = fig.legend(handles=source_handles, loc='upper left',
                      ncol=1, fontsize=10, frameon=False,
                      bbox_to_anchor=(0.20, 1.02), handlelength=1.0)
    fig.add_artist(leg1)

    fig.legend(handles=[dot_handle, arrow_handle], loc='upper left',
               ncol=1, fontsize=10, frameon=False,
               bbox_to_anchor=(0.34, 1.02), handlelength=1.0,
               handler_map={arrow_handle: ArrowHandler()})

    if save_path:
        save_figure(fig, save_path)
        print(f"  Saved: {save_path}")

    return fig


def run():
    save_path = FIGURES_DIR / 'si_site_forest.png'
    fig = plot_site_forest(save_path=str(save_path))
    return {'site_forest': fig}


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='Per-site arrow plot of Tobamovirus normalization benefit')
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    save_path = args.output or str(FIGURES_DIR / 'si_site_forest.png')
    plot_site_forest(save_path=save_path)


if __name__ == '__main__':
    main()
