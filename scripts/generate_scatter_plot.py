from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
    df = pd.read_csv(UNIMPUTED_FILE, dtype={REGION: str})
    
    # Use training data (2016-2022) to compute correlation and plot
    train_mask = df[YEAR].isin(set(range(2016, 2023)))
    
    x = df.loc[train_mask, 'population_growth_rate_natural']
    y = df.loc[train_mask, 'population_growth_rate_social']
    
    from scipy.stats import pearsonr
    corr, p_val = pearsonr(x, y)
    
    # Fit linear regression line
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    
    # Set up figure to replicate the format of the uploaded image
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    # Scatter plot: semi-transparent blue-grey dots with thin border
    ax.scatter(
        x, 
        y, 
        color='#5C7A95', 
        alpha=0.6, 
        s=30, 
        edgecolors='#3A4F63', 
        linewidths=0.5, 
        label='Township-Year Observations',
        zorder=3
    )
    
    # Regression line: orange/yellowish solid line
    ax.plot(
        x_line, 
        y_line, 
        color='#F58220', 
        linewidth=2.5, 
        zorder=4
    )
    
    # Y-axis grid only
    ax.grid(axis='y', color='#E5E8EB', linestyle='-', linewidth=0.8, zorder=1)
    ax.set_axisbelow(True)
    
    # Spines styling: remove top, right, and left spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#7A8B99')
    ax.spines['bottom'].set_linewidth(1.0)
    
    # Axis labels in dark bold sans-serif font
    ax.set_xlabel('Natural Growth Rate', fontsize=13, fontweight='bold', color='#1F2D3D', labelpad=12)
    ax.set_ylabel('Social Growth Rate', fontsize=13, fontweight='bold', color='#1F2D3D', labelpad=12)
    
    # Tick formatting
    # For rate variables, let's use percentage format for readability, e.g., 1.0% or 0.01 decimals
    # Decimals are cleaner here to preserve the exact rate units (decimals)
    ax.tick_params(colors='#4A5568', labelsize=11, width=0, length=0)
    
    # Place bold correlation text on the plot (upper-right quadrant)
    # Using relative transform to prevent overlap with data
    p_text = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
    label_text = f'Correlation = {corr:.3f}\n({p_text})'
    
    ax.text(
        0.70, 
        0.76, 
        label_text, 
        transform=ax.transAxes, 
        color='#F58220', 
        fontweight='bold', 
        fontsize=14,
        ha='left',
        va='center'
    )
    
    plt.tight_layout()
    
    # Save the output images
    output_png = PAPER_DIR / 'eda_scatter.png'
    output_pdf = PAPER_DIR / 'eda_scatter.pdf'
    plt.savefig(output_png, bbox_inches='tight')
    plt.savefig(output_pdf, bbox_inches='tight')
    plt.close()
    
    print(f"Saved scatter plot to: {output_png}")

if __name__ == "__main__":
    main()
