from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL_DIR = ROOT / "panel_data"
UNIMPUTED_FILE = PANEL_DIR / "panel_region_year_2016_2023_75_variables_from_raw.csv"
PAPER_DIR = ROOT / "figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

REGION = "TOWN_ID"
YEAR = "year"

def feature_blocks(columns: list[str]) -> dict[str, list[str]]:
    def starts(prefix: str) -> list[str]:
        return [col for col in columns if col.startswith(prefix)]

    return {
        "income": ["log_total_income", "log_tax_units", "log_income_per_unit"],
        "consumption": ["log_invoice_amount", "log_invoice_count", "log_transaction_value"],
        "housing": ["housing_price_mean"],
        "education_level": starts("education_level__"),
        "elementary": starts("education_elementary_school__"),
        "junior_high": starts("education_junior_high_school__"),
        "high_school": starts("education_high_school__"),
        "colleges": starts("education_colleges__"),
        "industry": starts("industry__"),
        "medical": starts("medical_facilities__"),
        "social_welfare": starts("social_welfare__"),
    }

def main():
    df = pd.read_csv(UNIMPUTED_FILE, dtype={REGION: str})
    
    drop_cols = ["COUNTY_ID", "COUNTY", "TOWN", "roc_year", "split"]
    target_cols = [
        "population_fluctuations__natural_increase",
        "population_growth_rate_natural",
        "population_fluctuations__social_increase",
        "population_growth_rate_social",
        "population_social_balance_rate",
        "population_log_in_out_migration_ratio"
    ]
    predictor_columns = [col for col in df.columns if col not in (drop_cols + target_cols + [REGION, YEAR])]
    blocks = feature_blocks(predictor_columns)
    blocks["natural_change"] = ["population_growth_rate_natural", "population_fluctuations__natural_increase"]
    blocks["social_change"] = ["population_growth_rate_social", "population_fluctuations__social_increase"]
    
    # 13 blocks in the requested order:
    ordered_block_names = [
        "natural_change",
        "social_change",
        "income",
        "consumption",
        "housing",
        "industry",
        "medical",
        "social_welfare",
        "education_level",
        "elementary",
        "junior_high",
        "high_school",
        "colleges"
    ]
    
    # Group features by block
    ordered_features = []
    for b in ordered_block_names:
        ordered_features.extend(blocks[b])
        
    # Compute correlation matrix on the training data (2016-2022)
    train_mask = df[YEAR].isin(set(range(2016, 2023)))
    X_train = df.loc[train_mask, ordered_features]
    feat_corr = X_train.corr()
    
    # Construct 13x13 block-level correlation matrix by averaging feature correlations
    block_corr = pd.DataFrame(index=ordered_block_names, columns=ordered_block_names, dtype=float)
    for b1 in ordered_block_names:
        for b2 in ordered_block_names:
            feats1 = blocks[b1]
            feats2 = blocks[b2]
            block_corr.loc[b1, b2] = feat_corr.loc[feats1, feats2].mean().mean()
            
    # Map to display labels
    label_map = {
        "natural_change": "Natural Change",
        "social_change": "Social Change",
        "income": "Income",
        "consumption": "Consumption",
        "housing": "Housing Price",
        "industry": "Industry",
        "medical": "Medical",
        "social_welfare": "Social Welfare",
        "education_level": "Education Level",
        "elementary": "Elementary",
        "junior_high": "Junior High",
        "high_school": "High School",
        "colleges": "Colleges"
    }
    display_names = [label_map[b] for b in ordered_block_names]
    block_corr.index = display_names
    block_corr.columns = display_names
    
    # Create mask for upper triangular part (keep diagonal)
    mask = np.triu(np.ones_like(block_corr, dtype=bool), k=1)
    
    # Set up matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
    
    # Draw the heatmap
    sns.heatmap(
        block_corr, 
        mask=mask, 
        cmap='coolwarm', 
        vmin=-1, 
        vmax=1, 
        center=0, 
        square=True, 
        annot=True,
        fmt=".2f",
        annot_kws={"size": 9},
        linewidths=0.5, 
        cbar_kws={"shrink": .8, "label": "Pearson Correlation ($r$)"},
        ax=ax
    )
    
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    ax.set_title('Block-Averaged Correlation Heatmap', fontsize=14, pad=20, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(PAPER_DIR / 'eda_correlation_heatmap.png', bbox_inches='tight')
    plt.savefig(PAPER_DIR / 'eda_correlation_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print("Saved feature correlation heatmap.")

if __name__ == "__main__":
    main()
