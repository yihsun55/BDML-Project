from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
import requests
import geopandas as gpd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL_DIR = ROOT / "panel_data"
UNIMPUTED_FILE = PANEL_DIR / "panel_region_year_2016_2023_75_variables_from_raw.csv"
PAPER_DIR = ROOT / "figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

REGION = "TOWN_ID"
YEAR = "year"

def main():
    # 1. Load panel dataset
    df = pd.read_csv(UNIMPUTED_FILE, dtype={REGION: str})
    df[REGION] = df[REGION].str.zfill(8)
    
    # Calculate geometric mean growth rates for each township across years 2016-2023
    # Formula: G = exp(mean(log(1 + r))) - 1
    geom_means = df.groupby(REGION).apply(lambda sub: pd.Series({
        'natural_geom_mean': np.exp(np.log(1 + sub['population_growth_rate_natural']).mean()) - 1,
        'social_geom_mean': np.exp(np.log(1 + sub['population_growth_rate_social']).mean()) - 1
    }), include_groups=False).reset_index()
    
    # 2. Fetch Taiwan township GeoJSON boundaries from g0v twgeojson
    url = 'https://raw.githubusercontent.com/ronnywang/twgeojson/master/twtown2010.json'
    print("Fetching Taiwan township GeoJSON boundaries...")
    try:
        response = requests.get(url, timeout=30)
        data = response.json()
    except Exception as e:
        print(f"Error fetching GeoJSON: {e}")
        return
        
    gdf = gpd.GeoDataFrame.from_features(data['features'])
    gdf['town_id'] = gdf['town_id'].astype(str).str.zfill(8)
    
    # Map Taoyuan County codes (10003...) in the 2010 GeoJSON to Taoyuan City codes (68000...)
    # since Taoyuan County upgraded to a special municipality on Dec 25, 2014.
    gdf['town_id'] = gdf['town_id'].apply(lambda x: '68000' + x[-3:] if x.startswith('10003') else x)
    
    # Dissolve township polygons by county name to get county-level boundaries
    county_gdf = gdf.dissolve(by='county')
    
    # 3. Merge data
    merged = gdf.merge(geom_means, left_on='town_id', right_on=REGION, how='inner')
    print(f"Matched {merged.shape[0]} townships for plotting.")
    
    # 5. Plot setup (1 row, 2 columns)
    # Increased vertical space slightly to accommodate the bottom colorbars
    fig, axes = plt.subplots(1, 2, figsize=(15, 10), dpi=300)
    
    # Determine robust symmetric limits for colorbars (e.g. 98th percentile of absolute values to prevent outlier skew)
    max_nat = np.percentile(merged['natural_geom_mean'].abs(), 98)
    max_soc = np.percentile(merged['social_geom_mean'].abs(), 98)
    
    # Ensure vmin is exactly -vmax so that 0.0 is mapped to the neutral center (white) of the coolwarm colormap
    col_limits = {
        'natural': (-max_nat, max_nat),
        'social': (-max_soc, max_soc)
    }
    
    # Define county name tags and coordinates for text placement
    # These point to the centroid of the respective county with a line indicator
    labels = {
        '臺北市': {'text': 'Taipei', 'xytext': (122.2, 25.35)},
        '新北市': {'text': 'New Taipei', 'xytext': (122.3, 24.85)},
        '桃園縣': {'text': 'Taoyuan', 'xytext': (120.4, 25.1)},
        '新竹縣': {'text': 'Hsinchu', 'xytext': (120.3, 24.55)},
        '臺中市': {'text': 'Taichung', 'xytext': (120.1, 24.25)},
        '臺南市': {'text': 'Tainan', 'xytext': (119.6, 23.15)},
        '高雄市': {'text': 'Kaohsiung', 'xytext': (119.5, 22.55)},
        '花蓮縣': {'text': 'Hualien', 'xytext': (122.2, 23.75)},
        '臺東縣': {'text': 'Taitung', 'xytext': (121.8, 22.45)}
    }
    
    # Plot Subplot 1: Natural Growth Rate Map
    ax_nat = axes[0]
    divider_nat = make_axes_locatable(ax_nat)
    # Placed at the bottom horizontally to prevent blocking the map and label spaces
    cax_nat = divider_nat.append_axes("bottom", size="3%", pad=0.3)
    
    merged.plot(
        column='natural_geom_mean',
        cmap='coolwarm',
        vmin=col_limits['natural'][0],
        vmax=col_limits['natural'][1],
        legend=True,
        cax=cax_nat,
        ax=ax_nat,
        legend_kwds={'orientation': 'horizontal'},
        edgecolor='#9CA3AF', # light border for townships
        linewidth=0.15
    )
    cax_nat.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=2))
    cax_nat.tick_params(labelsize=9, width=0, length=0)
    ax_nat.set_title("Natural Growth Rate\n(Geometric Mean, 2016–2023)", fontsize=13, fontweight='bold', color='#1F2D3D', pad=10)
    
    # Plot Subplot 2: Social Growth Rate Map
    ax_soc = axes[1]
    divider_soc = make_axes_locatable(ax_soc)
    # Placed at the bottom horizontally to prevent blocking the map and label spaces
    cax_soc = divider_soc.append_axes("bottom", size="3%", pad=0.3)
    
    merged.plot(
        column='social_geom_mean',
        cmap='coolwarm',
        vmin=col_limits['social'][0],
        vmax=col_limits['social'][1],
        legend=True,
        cax=cax_soc,
        ax=ax_soc,
        legend_kwds={'orientation': 'horizontal'},
        edgecolor='#9CA3AF',
        linewidth=0.15
    )
    cax_soc.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=2))
    cax_soc.tick_params(labelsize=9, width=0, length=0)
    ax_soc.set_title("Social Growth Rate\n(Geometric Mean, 2016–2023)", fontsize=13, fontweight='bold', color='#1F2D3D', pad=10)
    
    # Post-processing for each axis: overlay county boundaries and add text tags
    for ax in axes:
        # Plot county boundaries (thick dark grey lines)
        county_gdf.plot(
            ax=ax,
            facecolor='none',
            edgecolor='#374151', # dark grey for clean visual separation
            linewidth=0.7,
            zorder=5 # draw on top of townships
        )
        
        # Add labels pointing to county centroids
        for county_name, info in labels.items():
            if county_name in county_gdf.index:
                centroid = county_gdf.loc[county_name].geometry.centroid
                ax.annotate(
                    info['text'],
                    xy=(centroid.x, centroid.y),
                    xytext=info['xytext'],
                    arrowprops=dict(
                        arrowstyle="-",
                        color='#4B5563', # grey pointer line
                        linewidth=0.8,
                        alpha=0.8
                    ),
                    fontsize=9,
                    fontweight='bold',
                    color='#1F2D3D',
                    zorder=10
                )
        
        # Geographic zoom to main island of Taiwan to avoid outlying island coordinate distortion
        ax.set_xlim(119.9, 122.3)
        ax.set_ylim(21.8, 25.4)
        ax.set_axis_off()
        
    fig.suptitle('Geographic Distribution of Township Population Growth Rates (2016–2023)', fontsize=15, fontweight='bold', color='#111827', y=0.98)
    
    plt.tight_layout()
    
    # Save the output files
    output_png = PAPER_DIR / 'eda_geographic_distribution.png'
    output_pdf = PAPER_DIR / 'eda_geographic_distribution.pdf'
    plt.savefig(output_png, bbox_inches='tight')
    plt.savefig(output_pdf, bbox_inches='tight')
    plt.close()
    
    print(f"Saved geographic distribution maps to: {output_png}")

if __name__ == "__main__":
    main()
