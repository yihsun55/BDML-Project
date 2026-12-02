# Five-Model Pipeline From 75-Variable Panel

Source: `/Users/tim/Documents/BDML Project/panel_data/panel_region_year_2016_2023_75_variables_from_raw.csv`
Output: `/Users/tim/Documents/BDML Project/panel_data/five_model_pipeline_from_75_panel.csv`

## Exact Model Settings
- Rolling validation splits: train `2016-2019` validate `2020`; train `2016-2020` validate `2021`; train `2016-2021` validate `2022`.
- Final test split: train `2016-2022`, test `2023`.
- Random Forest: `n_estimators=400`, `max_depth=4`, `min_samples_leaf=25`, `max_features='sqrt'`, `random_state=42`, `n_jobs=-1`.
- RF pipeline: `SimpleImputer(strategy='median', add_indicator=True)` followed by `RandomForestRegressor`.
- HistGBDT: `max_iter=100`, `learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=30`, `l2_regularization=1.0`, `random_state=42`.
- County-year imputation is applied only to `housing_price_mean`, `log_invoice_amount`, `log_invoice_count`, and `log_transaction_value`.
- Remaining imputed-panel predictor NaNs are filled with global medians computed from 2016-2022 training rows.

## Results
| target | model | strategy | avg_val_r2 | test_r2_2023 | rmse_2023 | mae_2023 |
| --- | --- | --- | --- | --- | --- | --- |
| natural_growth | Region-specific-trend | Baseline OLS | 0.821097192232 | 0.869796271396 | 0.00170275940903 | 0.00121515128378 |
| natural_growth | Region FE only | Baseline OLS | 0.696279281729 | 0.553901624091 | 0.00315178728568 | 0.00284677371406 |
| natural_growth | Random Forest | County-Year Imputed | 0.367751965505 | 0.207533217737 | 0.0042008010292 | 0.00337620332185 |
| natural_growth | GBDT (HistGBDT) | Original (Unimputed) | 0.6886619309 | 0.421757449688 | 0.00358836491172 | 0.00300246302911 |
| natural_growth | GBDT (HistGBDT) | County-Year Imputed | 0.668419469053 | 0.494337185926 | 0.00335561468879 | 0.00281653474293 |
| social_growth_rate | Region-specific-trend | Baseline OLS | 0.206900884257 | -1.46943286497 | 0.0163349169526 | 0.0115124456936 |
| social_growth_rate | Region FE only | Baseline OLS | 0.323719641847 | -0.159742329845 | 0.0111943549515 | 0.00837661539304 |
| social_growth_rate | Random Forest | County-Year Imputed | 0.0772469014981 | -0.124000358597 | 0.0110205062162 | 0.0084436397006 |
| social_growth_rate | GBDT (HistGBDT) | Original (Unimputed) | 0.23289011308 | -0.0319506846394 | 0.010559607863 | 0.00791891035601 |
| social_growth_rate | GBDT (HistGBDT) | County-Year Imputed | 0.243890121301 | -0.220841481062 | 0.0114854484657 | 0.00848294740313 |
