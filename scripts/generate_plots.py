from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------
# Plot 1: SHAP Block Importance for Natural Growth Rate
# ----------------------------------------------------
def plot_shap():
    shap_data = {
        'Industry': 0.002564,
        'Elementary school': 0.001616,
        'Income': 0.000877,
        'Junior high school': 0.000870,
        'Medical': 0.000576,
        'Consumption': 0.000479,
        'Education level': 0.000452,
        'High school': 0.000170,
        'Social welfare': 0.000134,
        'Housing': 0.000088,
        'Colleges': 0.000062
    }

    # Sort in ascending order for plotting bottom-up
    sorted_shap = sorted(shap_data.items(), key=lambda x: x[1])
    labels = [x[0] for x in sorted_shap]
    values = [x[1] for x in sorted_shap]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    bars = ax.barh(labels, values, color='#708CA9', height=0.7, edgecolor='none')

    # Add tick marks and enable outline (spines) to replicate original format
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)

    max_val = max(values)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.6f}",
            va='center',
            ha='left',
            fontsize=10,
            color='black'
        )

    ax.set_xlim(0, max_val * 1.08)
    ax.set_xlabel('Total Mean Absolute SHAP', fontsize=11, labelpad=10)
    ax.set_title('SHAP Block Importance for Natural Growth Rate', fontsize=13, pad=15)
    
    plt.tight_layout()
    plt.savefig(PAPER_DIR / 'shap_block_importance.png', bbox_inches='tight')
    plt.savefig(PAPER_DIR / 'shap_block_importance.pdf', bbox_inches='tight')
    plt.close()
    print("Saved SHAP block importance plot.")

# ----------------------------------------------------
# Plot 2: Natural Growth Rate Model Results
# ----------------------------------------------------
def plot_natural_growth():
    models = [
        'Region-specific\ntrend',
        'Region FE\nonly',
        'Random\nForest',
        'GBDT\n(Unimputed)',
        'GBDT\n(Imputed)'
    ]
    
    csv_path = ROOT / "panel_data/five_model_pipeline_from_75_panel.csv"
    df_all = pd.read_csv(csv_path)
    df = df_all[df_all['target'] == 'natural_growth']
    
    def get_metrics(model_name, strategy_name):
        row = df[(df['model'] == model_name) & (df['strategy'] == strategy_name)]
        if len(row) == 0:
            raise ValueError(f"Could not find row for {model_name} / {strategy_name} in {csv_path}")
        val = row.iloc[0]['avg_val_r2']
        test = row.iloc[0]['test_r2_2023']
        return round(val, 4), round(test, 4)

    val_trend, test_trend = get_metrics('Region-specific-trend', 'Baseline OLS')
    val_fe, test_fe = get_metrics('Region FE only', 'Baseline OLS')
    val_rf, test_rf = get_metrics('Random Forest', 'County-Year Imputed')
    val_gbdt_unimp, test_gbdt_unimp = get_metrics('GBDT (HistGBDT)', 'Original (Unimputed)')
    val_gbdt_imp, test_gbdt_imp = get_metrics('GBDT (HistGBDT)', 'County-Year Imputed')

    val_r2 = [val_trend, val_fe, val_rf, val_gbdt_unimp, val_gbdt_imp]
    test_r2 = [test_trend, test_fe, test_rf, test_gbdt_unimp, test_gbdt_imp]

    x = np.arange(len(models))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    rects1 = ax.bar(x - width/2, val_r2, width, label='Avg. Rolling Val $R^2$', color='#D98A7A', edgecolor='none')
    rects2 = ax.bar(x + width/2, test_r2, width, label='2023 Test $R^2$', color='#5D7B93', edgecolor='none')

    # Grid line at y=0 (though not strictly necessary since all are positive here, good for consistency)
    ax.axhline(0, color='black', linewidth=0.8)

    # Enable outline border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)

    # Label formatting
    ax.set_ylabel('$R^2$', fontsize=11)
    ax.set_title('Natural Growth Rate Model Results', fontsize=13, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0.15, 1.0)
    
    # Legend
    ax.legend(loc='upper right', frameon=False, fontsize=10)

    # Autolabel
    def label_bars(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.4f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9.5)

    label_bars(rects1)
    label_bars(rects2)

    plt.tight_layout()
    plt.savefig(PAPER_DIR / 'natural_growth_rate_model_results.png', bbox_inches='tight')
    plt.savefig(PAPER_DIR / 'natural_growth_rate_model_results.pdf', bbox_inches='tight')
    plt.close()
    print("Saved natural growth rate results plot.")

# ----------------------------------------------------
# Plot 3: Social Growth Rate Model Results
# ----------------------------------------------------
def plot_social_growth():
    models = [
        'Region-specific\ntrend',
        'Region FE\nonly',
        'Random\nForest',
        'GBDT\n(Unimputed)',
        'GBDT\n(Imputed)'
    ]
    
    csv_path = ROOT / "panel_data/five_model_pipeline_from_75_panel.csv"
    df_all = pd.read_csv(csv_path)
    df = df_all[df_all['target'] == 'social_growth_rate']

    def get_metrics(model_name, strategy_name):
        row = df[(df['model'] == model_name) & (df['strategy'] == strategy_name)]
        if len(row) == 0:
            raise ValueError(f"Could not find row for {model_name} / {strategy_name} in {csv_path}")
        val = row.iloc[0]['avg_val_r2']
        test = row.iloc[0]['test_r2_2023']
        return round(val, 4), round(test, 4)

    val_trend, test_trend = get_metrics('Region-specific-trend', 'Baseline OLS')
    val_fe, test_fe = get_metrics('Region FE only', 'Baseline OLS')
    val_rf, test_rf = get_metrics('Random Forest', 'County-Year Imputed')
    val_gbdt_unimp, test_gbdt_unimp = get_metrics('GBDT (HistGBDT)', 'Original (Unimputed)')
    val_gbdt_imp, test_gbdt_imp = get_metrics('GBDT (HistGBDT)', 'County-Year Imputed')

    val_r2 = [val_trend, val_fe, val_rf, val_gbdt_unimp, val_gbdt_imp]
    test_r2 = [test_trend, test_fe, test_rf, test_gbdt_unimp, test_gbdt_imp]

    x = np.arange(len(models))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    rects1 = ax.bar(x - width/2, val_r2, width, label='Avg. Rolling Val $R^2$', color='#D98A7A', edgecolor='none')
    rects2 = ax.bar(x + width/2, test_r2, width, label='2023 Test $R^2$', color='#5D7B93', edgecolor='none')

    # Baseline line at y=0
    ax.axhline(0, color='black', linewidth=0.8)

    # Enable outline border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)

    # Label formatting
    ax.set_ylabel('$R^2$', fontsize=11)
    ax.set_title('Social Growth Rate Model Results', fontsize=13, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(-1.65, 0.45)
    
    # Legend
    ax.legend(loc='lower right', frameon=False, fontsize=10)

    # Autolabel handling negative values
    def label_bars(rects):
        for rect in rects:
            height = rect.get_height()
            if height >= 0:
                ax.annotate(f"{height:.4f}",
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 4),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9.5)
            else:
                ax.annotate(f"{height:.4f}",
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, -4),
                            textcoords="offset points",
                            ha='center', va='top', fontsize=9.5)

    label_bars(rects1)
    label_bars(rects2)

    plt.tight_layout()
    plt.savefig(PAPER_DIR / 'social_growth_rate_model_results.png', bbox_inches='tight')
    plt.savefig(PAPER_DIR / 'social_growth_rate_model_results.pdf', bbox_inches='tight')
    plt.close()
    print("Saved social growth rate results plot.")

if __name__ == "__main__":
    plot_shap()
    plot_natural_growth()
    plot_social_growth()
