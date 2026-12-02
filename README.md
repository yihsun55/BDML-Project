# Five-Model 75-Variable Recreation Sources

This folder contains the minimal code and data needed to:

1. Recreate the 75-variable township-year panel from raw data.
2. Run the five-model pipeline for both Natural and Social Growth Rate.
3. Generate all figures and charts presented in Section 8 of the paper report.

## Contents

### Scripts
- `scripts/extract_75_variable_panel_from_raw.py`: Compiles the 75-variable panel from raw data.
- `scripts/run_five_model_pipeline_from_75_panel.py`: Trains OLS baseline and tree models, computing rolling validation and test metrics.
- `scripts/generate_plots.py`: Generates the model result bar charts and SHAP block importance plot.
- `scripts/generate_geographic_maps.py`: Generates the geographic growth rate maps.
- `scripts/generate_growth_rate_violinplots.py`: Generates the annual growth rate violin plots.
- `scripts/generate_scatter_plot.py`: Generates the correlation scatter plot.
- `scripts/generate_correlation_heatmap.py`: Generates the block-averaged feature correlation heatmap.

### Directories
- `raw_data/`: Contains raw demographic, education, industry, income, consumption, and housing CSV files.
- `panel_data/`: Holds the extracted panel and output metric tables.
- `figures/`: Holds the generated plots.

---

## Run Order

To extract the panel, run the modeling pipeline, and generate all figures, execute the following commands in order:

```bash
# 1. Extract the panel
python scripts/extract_75_variable_panel_from_raw.py

# 2. Run the modeling pipeline
python scripts/run_five_model_pipeline_from_75_panel.py

# 3. Generate all figures
python scripts/generate_plots.py
python scripts/generate_geographic_maps.py
python scripts/generate_growth_rate_violinplots.py
python scripts/generate_scatter_plot.py
python scripts/generate_correlation_heatmap.py
```

Expected generated files:

### Data & Metrics
- `panel_data/panel_region_year_2016_2023_75_variables_from_raw.csv`
- `panel_data/panel_region_year_2016_2023_75_variables_from_raw_report.md`
- `panel_data/five_model_pipeline_from_75_panel.csv`
- `panel_data/natural_and_social_growth_rate_metrics.csv`
- `panel_data/five_model_pipeline_from_75_panel_report.md`

### Figures (saved as both PNG and PDF)
- `figures/eda_geographic_distribution.png` (Geographic maps)
- `figures/eda_annual_distribution.png` (Yearly violin plot)
- `figures/eda_scatter.png` (Correlation scatter plot)
- `figures/eda_correlation_heatmap.png` (Correlation heatmap)
- `figures/natural_growth_rate_model_results.png` (Natural growth model chart)
- `figures/social_growth_rate_model_results.png` (Social growth model chart)
- `figures/shap_block_importance.png` (SHAP block importance chart)

---

## Python Dependencies

- `numpy`
- `pandas`
- `scikit-learn`
- `geopandas`
- `matplotlib`
- `seaborn`
- `scipy`
- `requests`

