from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL_DIR = ROOT / "panel_data"
UNIMPUTED_FILE = PANEL_DIR / "panel_region_year_2016_2023_75_variables_from_raw.csv"
PAPER_DIR = ROOT / "figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

REGION = "TOWN_ID"
YEAR = "year"

def main():
    # Load dataset
    df = pd.read_csv(UNIMPUTED_FILE, dtype={REGION: str})
    
    years = sorted(df[YEAR].unique())
    
    # Prepare data lists for violin plots
    natural_data = [df[df[YEAR] == y]['population_growth_rate_natural'].dropna().to_numpy() for y in years]
    social_data = [df[df[YEAR] == y]['population_growth_rate_social'].dropna().to_numpy() for y in years]
    
    # Calculate medians for overlay line plot
    natural_medians = [np.median(d) for d in natural_data]
    social_medians = [np.median(d) for d in social_data]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    
    # 1. Natural Growth Rate Violin Plot (Orange theme)
    ax_nat = axes[0]
    ax_nat.grid(axis='y', color='#E5E8EB', linestyle='-', linewidth=0.8, zorder=1)
    ax_nat.set_axisbelow(True)
    
    vp_nat = ax_nat.violinplot(
        natural_data,
        positions=range(len(years)),
        widths=0.7,
        showmeans=False,
        showextrema=True,
        showmedians=True
    )
    
    # Customizing violin bodies
    for body in vp_nat['bodies']:
        body.set_facecolor('#FFE8D6')
        body.set_edgecolor('#F58220')
        body.set_linewidth(1.5)
        body.set_alpha(0.7)
        body.set_zorder(3)
        
    # Customizing lines
    vp_nat['cbars'].set_color('#7A8B99')    # center bar
    vp_nat['cbars'].set_linewidth(1.0)
    vp_nat['cmaxes'].set_color('#7A8B99')   # max cap
    vp_nat['cmaxes'].set_linewidth(1.0)
    vp_nat['cmins'].set_color('#7A8B99')    # min cap
    vp_nat['cmins'].set_linewidth(1.0)
    vp_nat['cmedians'].set_color('#D45A00')  # median indicator line
    vp_nat['cmedians'].set_linewidth(2.5)
    
    # Overlay median trend line
    ax_nat.plot(
        range(len(years)),
        natural_medians,
        color='#D45A00',
        linestyle='-',
        linewidth=2.0,
        marker='o',
        markersize=6,
        label='Median Natural Growth Rate',
        zorder=4
    )
    
    ax_nat.spines['top'].set_visible(False)
    ax_nat.spines['right'].set_visible(False)
    ax_nat.spines['left'].set_visible(False)
    ax_nat.spines['bottom'].set_color('#7A8B99')
    ax_nat.spines['bottom'].set_linewidth(1.0)
    
    ax_nat.set_xlabel('Year', fontsize=13, fontweight='bold', color='#1F2D3D', labelpad=12)
    ax_nat.set_ylabel('Natural Growth Rate', fontsize=13, fontweight='bold', color='#1F2D3D', labelpad=12)
    ax_nat.set_title('Natural Growth Rate Distribution across Townships', fontsize=14, fontweight='bold', color='#1F2D3D', pad=15)
    
    ax_nat.set_xticks(range(len(years)))
    ax_nat.set_xticklabels([str(y) for y in years], fontsize=11, color='#4A5568')
    ax_nat.get_yaxis().set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))
    ax_nat.tick_params(colors='#4A5568', labelsize=11, width=0, length=0)
    ax_nat.axhline(0, color='#9CA3AF', linestyle='--', linewidth=1.0, zorder=2)
    ax_nat.legend(loc='lower left', frameon=False, fontsize=10, labelcolor='#1F2D3D')
    
    # 2. Social Growth Rate Violin Plot (Steel Blue theme)
    ax_soc = axes[1]
    ax_soc.grid(axis='y', color='#E5E8EB', linestyle='-', linewidth=0.8, zorder=1)
    ax_soc.set_axisbelow(True)
    
    vp_soc = ax_soc.violinplot(
        social_data,
        positions=range(len(years)),
        widths=0.7,
        showmeans=False,
        showextrema=True,
        showmedians=True
    )
    
    # Customizing violin bodies
    for body in vp_soc['bodies']:
        body.set_facecolor('#E6F0FA')
        body.set_edgecolor('#467297')
        body.set_linewidth(1.5)
        body.set_alpha(0.7)
        body.set_zorder(3)
        
    # Customizing lines
    vp_soc['cbars'].set_color('#7A8B99')
    vp_soc['cbars'].set_linewidth(1.0)
    vp_soc['cmaxes'].set_color('#7A8B99')
    vp_soc['cmaxes'].set_linewidth(1.0)
    vp_soc['cmins'].set_color('#7A8B99')
    vp_soc['cmins'].set_linewidth(1.0)
    vp_soc['cmedians'].set_color('#264B6E')
    vp_soc['cmedians'].set_linewidth(2.5)
    
    # Overlay median trend line
    ax_soc.plot(
        range(len(years)),
        social_medians,
        color='#264B6E',
        linestyle='-',
        linewidth=2.0,
        marker='o',
        markersize=6,
        label='Median Social Growth Rate',
        zorder=4
    )
    
    ax_soc.spines['top'].set_visible(False)
    ax_soc.spines['right'].set_visible(False)
    ax_soc.spines['left'].set_visible(False)
    ax_soc.spines['bottom'].set_color('#7A8B99')
    ax_soc.spines['bottom'].set_linewidth(1.0)
    
    ax_soc.set_xlabel('Year', fontsize=13, fontweight='bold', color='#1F2D3D', labelpad=12)
    ax_soc.set_ylabel('Social Growth Rate', fontsize=13, fontweight='bold', color='#1F2D3D', labelpad=12)
    ax_soc.set_title('Social Growth Rate Distribution across Townships', fontsize=14, fontweight='bold', color='#1F2D3D', pad=15)
    
    ax_soc.set_xticks(range(len(years)))
    ax_soc.set_xticklabels([str(y) for y in years], fontsize=11, color='#4A5568')
    ax_soc.get_yaxis().set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))
    ax_soc.tick_params(colors='#4A5568', labelsize=11, width=0, length=0)
    ax_soc.axhline(0, color='#9CA3AF', linestyle='--', linewidth=1.0, zorder=2)
    ax_soc.legend(loc='lower left', frameon=False, fontsize=10, labelcolor='#1F2D3D')
    
    fig.suptitle('Township-Level Population Growth Rate Distributions with Median Trends (2016–2023)', fontsize=16, fontweight='bold', color='#111827', y=0.98)
    
    plt.tight_layout()
    output_png = PAPER_DIR / 'eda_annual_distribution.png'
    output_pdf = PAPER_DIR / 'eda_annual_distribution.pdf'
    plt.savefig(output_png, bbox_inches='tight')
    plt.savefig(output_pdf, bbox_inches='tight')
    plt.close()
    
    print(f"Saved yearly growth rate violin plots with median overlay to: {output_png}")

if __name__ == "__main__":
    main()
