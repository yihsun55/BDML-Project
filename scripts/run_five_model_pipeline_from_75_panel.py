from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]
PANEL_DIR = ROOT / "panel_data"
SOURCE = PANEL_DIR / "panel_region_year_2016_2023_75_variables_from_raw.csv"
OUTPUT = PANEL_DIR / "five_model_pipeline_from_75_panel.csv"
REPORT = PANEL_DIR / "five_model_pipeline_from_75_panel_report.md"
SLIDE_REFERENCE = ROOT / "slide_recreation_sources" / "panel_data" / "natural_growth_rate_model_result_table.csv"

REGION = "TOWN_ID"
YEAR = "year"
TARGET = "population_growth_rate_natural"

ROLLING_SPLITS = [
    (set(range(2016, 2020)), 2020),
    (set(range(2016, 2021)), 2021),
    (set(range(2016, 2022)), 2022),
]
TEST_SPLIT = (set(range(2016, 2023)), 2023)

POPULATION_VARS = [
    "population_growth_rate_natural",
    "population_growth_rate_social",
    "population_fluctuations__natural_increase",
    "population_fluctuations__social_increase",
    "population_social_balance_rate",
    "population_log_in_out_migration_ratio",
]

COUNTY_YEAR_IMPUTE_COLS = [
    "housing_price_mean",
    "log_invoice_amount",
    "log_invoice_count",
    "log_transaction_value",
]

EXPANDED_CORE = [
    "income",
    "industry",
    "education_level",
    "medical",
    "social_welfare",
    "consumption",
    "housing",
    "elementary",
    "junior_high",
    "high_school",
    "colleges",
]


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    sst = np.square(y_true - y_true.mean()).sum()
    sse = np.square(y_true - y_pred).sum()
    return float(1 - sse / sst) if sst else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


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


def region_fe_prediction(df: pd.DataFrame, train_years: set[int]) -> pd.Series:
    train = df[df[YEAR].isin(train_years)].copy()
    region_means = train.groupby(REGION)[TARGET].mean()
    global_mean = train[TARGET].mean()
    return df[REGION].map(region_means).fillna(global_mean)


def region_specific_trend_prediction(df: pd.DataFrame, train_years: set[int]) -> pd.Series:
    train = df[df[YEAR].isin(train_years)].copy()
    train_year_mean = train[YEAR].mean()
    centered = df[YEAR] - train_year_mean
    train_centered = train[YEAR] - train_year_mean

    intercepts: dict[str, float] = {}
    slopes: dict[str, float] = {}
    global_y_mean = train[TARGET].mean()

    for region_id, group in train.groupby(REGION):
        group_centered = train_centered.loc[group.index].astype(float)
        y = group[TARGET].astype(float)
        intercept = float(y.mean())
        denominator = float((group_centered**2).sum())
        slope = float((group_centered * (y - intercept)).sum() / denominator) if denominator else 0.0
        intercepts[region_id] = intercept
        slopes[region_id] = slope

    pred_intercept = df[REGION].map(intercepts).fillna(global_y_mean).astype(float)
    pred_slope = df[REGION].map(slopes).fillna(0.0).astype(float)
    return pred_intercept + pred_slope * centered.astype(float)


def evaluate_baseline(data: pd.DataFrame, model_type: str) -> tuple[float, float, float, float]:
    val_r2s = []
    for train_years, val_year in ROLLING_SPLITS:
        if model_type == "region_fe_only":
            pred = region_fe_prediction(data, train_years)
        else:
            pred = region_specific_trend_prediction(data, train_years)
        val_mask = data[YEAR] == val_year
        val_r2s.append(r2(data.loc[val_mask, TARGET].to_numpy(), pred.loc[val_mask].to_numpy()))
    avg_val_r2 = float(np.mean(val_r2s))

    train_years, test_year = TEST_SPLIT
    if model_type == "region_fe_only":
        pred = region_fe_prediction(data, train_years)
    else:
        pred = region_specific_trend_prediction(data, train_years)
    test_mask = data[YEAR] == test_year
    y_test = data.loc[test_mask, TARGET].to_numpy()
    pred_test = pred.loc[test_mask].to_numpy()
    return avg_val_r2, r2(y_test, pred_test), rmse(y_test, pred_test), mae(y_test, pred_test)


def evaluate_tree_model(
    data: pd.DataFrame,
    features: list[str],
    estimator: object,
) -> tuple[float, float, float, float]:
    val_r2s = []
    for train_years, val_year in ROLLING_SPLITS:
        train_mask = data[YEAR].isin(train_years)
        val_mask = data[YEAR] == val_year
        model = clone(estimator)
        model.fit(data.loc[train_mask, features], data.loc[train_mask, TARGET])
        pred = model.predict(data.loc[val_mask, features])
        val_r2s.append(r2(data.loc[val_mask, TARGET].to_numpy(), pred))
    avg_val_r2 = float(np.mean(val_r2s))

    train_years, test_year = TEST_SPLIT
    train_mask = data[YEAR].isin(train_years)
    test_mask = data[YEAR] == test_year
    model = clone(estimator)
    model.fit(data.loc[train_mask, features], data.loc[train_mask, TARGET])
    pred = model.predict(data.loc[test_mask, features])
    y_test = data.loc[test_mask, TARGET].to_numpy()
    return avg_val_r2, r2(y_test, pred), rmse(y_test, pred), mae(y_test, pred)


def county_year_impute(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in COUNTY_YEAR_IMPUTE_COLS:
        out[col] = out.groupby(["COUNTY_ID", YEAR])[col].transform(lambda group: group.fillna(group.median()))
    return out


def global_train_median_fill(df: pd.DataFrame, predictor_columns: list[str]) -> pd.DataFrame:
    train_mask = df[YEAR].isin(TEST_SPLIT[0])
    global_medians = df.loc[train_mask, predictor_columns].median()
    out = df.copy()
    for col in predictor_columns:
        out[col] = out[col].fillna(global_medians[col])
    return out


def load_and_prepare() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    df = pd.read_csv(SOURCE, dtype={"COUNTY_ID": str, REGION: str})
    drop_cols = ["COUNTY_ID", "COUNTY", "TOWN", "roc_year"]
    predictor_columns = [col for col in df.columns if col not in (drop_cols + POPULATION_VARS + [REGION, YEAR])]
    blocks = feature_blocks(predictor_columns)
    features = sum([blocks[block] for block in EXPANDED_CORE], [])

    imputed_df = county_year_impute(df)
    imputed_clean_df = global_train_median_fill(imputed_df, predictor_columns)
    return df, imputed_clean_df, features


def run_models() -> pd.DataFrame:
    global TARGET
    unimputed_df, imputed_clean_df, features = load_and_prepare()

    rf_est = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestRegressor(
            n_estimators=400,
            max_depth=4,
            min_samples_leaf=25,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
    )
    gbdt_est = HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=42,
    )

    rows = []
    for target_col, target_name in [
        ("population_growth_rate_natural", "natural_growth"),
        ("population_growth_rate_social", "social_growth_rate"),
    ]:
        TARGET = target_col
        print(f"Running models for target: {TARGET} ({target_name})...")
        for model, strategy, values in [
            ("Region-specific-trend", "Baseline OLS", evaluate_baseline(unimputed_df, "region_specific_trend")),
            ("Region FE only", "Baseline OLS", evaluate_baseline(unimputed_df, "region_fe_only")),
            ("Random Forest", "County-Year Imputed", evaluate_tree_model(imputed_clean_df, features, rf_est)),
            ("GBDT (HistGBDT)", "Original (Unimputed)", evaluate_tree_model(unimputed_df, features, gbdt_est)),
            ("GBDT (HistGBDT)", "County-Year Imputed", evaluate_tree_model(imputed_clean_df, features, gbdt_est)),
        ]:
            avg_val_r2, test_r2_2023, rmse_2023, mae_2023 = values
            rows.append(
                {
                    "target": target_name,
                    "model": model,
                    "strategy": strategy,
                    "avg_val_r2": avg_val_r2,
                    "test_r2_2023": test_r2_2023,
                    "rmse_2023": rmse_2023,
                    "mae_2023": mae_2023,
                }
            )
    return pd.DataFrame(rows)


def make_report(results: pd.DataFrame) -> str:
    def markdown_table(df: pd.DataFrame) -> list[str]:
        text_df = df.copy()
        for col in text_df.columns:
            if pd.api.types.is_float_dtype(text_df[col]):
                text_df[col] = text_df[col].map(lambda value: f"{value:.12g}")
            else:
                text_df[col] = text_df[col].astype(str)
        lines = ["| " + " | ".join(text_df.columns) + " |"]
        lines.append("| " + " | ".join(["---"] * len(text_df.columns)) + " |")
        for _, row in text_df.iterrows():
            lines.append("| " + " | ".join(str(row[col]) for col in text_df.columns) + " |")
        return lines

    lines = ["# Five-Model Pipeline From 75-Variable Panel", ""]
    lines.append(f"Source: `{SOURCE}`")
    lines.append(f"Output: `{OUTPUT}`")
    lines.append("")
    lines.append("## Exact Model Settings")
    lines.append("- Rolling validation splits: train `2016-2019` validate `2020`; train `2016-2020` validate `2021`; train `2016-2021` validate `2022`.")
    lines.append("- Final test split: train `2016-2022`, test `2023`.")
    lines.append("- Random Forest: `n_estimators=400`, `max_depth=4`, `min_samples_leaf=25`, `max_features='sqrt'`, `random_state=42`, `n_jobs=-1`.")
    lines.append("- RF pipeline: `SimpleImputer(strategy='median', add_indicator=True)` followed by `RandomForestRegressor`.")
    lines.append("- HistGBDT: `max_iter=100`, `learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=30`, `l2_regularization=1.0`, `random_state=42`.")
    lines.append("- County-year imputation is applied only to `housing_price_mean`, `log_invoice_amount`, `log_invoice_count`, and `log_transaction_value`.")
    lines.append("- Remaining imputed-panel predictor NaNs are filled with global medians computed from 2016-2022 training rows.")
    lines.append("")
    lines.append("## Results")
    lines.extend(markdown_table(results))

    if SLIDE_REFERENCE.exists():
        ref = pd.read_csv(SLIDE_REFERENCE)
        merged = results.merge(ref, on=["target", "model", "strategy"], suffixes=("_new", "_slide"))
        lines.append("")
        lines.append("## Slide Reference Comparison")
        lines.append(f"Reference: `{SLIDE_REFERENCE}`")
        for metric in ["avg_val_r2", "test_r2_2023"]:
            diff = (merged[f"{metric}_new"] - merged[f"{metric}_slide"]).abs()
            lines.append(f"- `{metric}` max abs diff: `{float(diff.max(skipna=True))}`")
            bad = merged.loc[diff > 1e-10, ["model", "strategy", f"{metric}_new", f"{metric}_slide"]]
            if not bad.empty:
                lines.extend(markdown_table(bad))
    return "\n".join(lines) + "\n"


def main() -> None:
    results = run_models()
    results.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    REPORT.write_text(make_report(results), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {REPORT}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
