from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_data"
OUT_DIR = ROOT / "panel_data"
OUT = OUT_DIR / "panel_region_year_2016_2023_75_variables_from_raw.csv"
REPORT = OUT_DIR / "panel_region_year_2016_2023_75_variables_from_raw_report.md"
SLIDE_BUG_FREE = ROOT / "slide_recreation_sources" / "panel_data" / "panel_region_year_2016_2023_reduced_features_with_population_growth_rates.csv"

YEARS = range(2016, 2024)
ROC_YEARS = range(105, 113)
KEYS = ["COUNTY_ID", "COUNTY", "TOWN_ID", "TOWN", "roc_year", "year"]


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    last_error: Exception | None = None
    for enc in ["utf-8-sig", "big5", "cp950"]:
        try:
            df = pd.read_csv(path, encoding=enc, **kwargs)
            df.columns = [str(col).lstrip("\ufeff").strip() for col in df.columns]
            return df
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not read {path}: {last_error}")


def normalize_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["COUNTY_ID", "TOWN_ID"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out = out[out[col].notna()].copy()
            out[col] = out[col].astype("int64").astype(str)
    for col in ["COUNTY", "TOWN"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.replace("\u3000", "", regex=False).str.strip()
    return out


def numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def add_year(df: pd.DataFrame, roc_year: int) -> pd.DataFrame:
    out = df.copy()
    out["roc_year"] = roc_year
    out["year"] = roc_year + 1911
    return out


def load_population_base() -> pd.DataFrame:
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "population" / str(roc) / f"population_{roc}.csv"))
        df = numeric(df, ["P_CNT"])
        df = add_year(df, roc)
        pieces.append(df[KEYS + ["P_CNT"]].rename(columns={"P_CNT": "population_counts__population"}))
    return pd.concat(pieces, ignore_index=True)


def load_population_fluctuations() -> pd.DataFrame:
    mapping = {
        "NATURE_INC_CNT": "population_fluctuations__natural_increase",
        "SOCIAL_INC_CNT": "population_fluctuations__social_increase",
        "INC_CNT": "population_fluctuations__total_increase",
        "ENTRY_P_CNT": "population_fluctuations__in_migration",
        "EXIT_P_CNT": "population_fluctuations__out_migration",
    }
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "population" / str(roc) / f"population fluctuations_{roc}.csv"))
        df = numeric(df, list(mapping))
        df = add_year(df, roc)
        pieces.append(df[["TOWN_ID", "year"] + list(mapping)].rename(columns=mapping))
    return pd.concat(pieces, ignore_index=True)


def add_population_targets(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    beginning_population = out["population_counts__population"] - out["population_fluctuations__total_increase"]
    out["population_growth_rate_natural"] = out["population_fluctuations__natural_increase"] / beginning_population
    out["population_growth_rate_social"] = out["population_fluctuations__social_increase"] / beginning_population
    out["population_log_in_out_migration_ratio"] = (
        np.log1p(out["population_fluctuations__in_migration"])
        - np.log1p(out["population_fluctuations__out_migration"])
    )
    return out


def load_education_level() -> pd.DataFrame:
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "education" / str(roc) / f"education level_{roc}.csv"))
        cols = [
            "E1314_CNT",
            "E1112_CNT",
            "E2122_CNT",
            "E3_4_5_CNT",
            "E6_7_CNT",
            "E8_9_CNT",
            "E1_2_CNT",
            "E03_CNT",
            "E04_CNT",
        ]
        df = numeric(df, cols)
        df = add_year(df, roc)
        out = df[["TOWN_ID", "year"]].copy()
        out["education_level__higher_education_count"] = df[["E1314_CNT", "E1112_CNT", "E2122_CNT", "E3_4_5_CNT"]].sum(axis=1)
        out["education_level__secondary_education_count"] = df[["E6_7_CNT", "E8_9_CNT"]].sum(axis=1)
        out["education_level__basic_or_lower_education_count"] = df[["E1_2_CNT", "E03_CNT", "E04_CNT"]].sum(axis=1)
        pieces.append(out)
    return pd.concat(pieces, ignore_index=True)


SCHOOL_COMMON = {
    "SCH_CNT": "school_count",
    "T_CNT": "teacher_count",
    "S_CNT": "staff_count",
    "STU_CNT": "student_count",
    "G_STU_CNT": "graduate_count",
    "NA_STU_CNT": "indigenous_student_count",
    "SL_AREA": "school_land_area",
    "SB_AREA": "school_building_area",
    "AU_CNT": "auditorium_count",
    "AU_AREA": "auditorium_area",
    "CR_CNT": "classroom_count",
    "CR_AREA": "classroom_area",
}


def load_school_block(raw_name: str, prefix: str, include_class: bool) -> pd.DataFrame:
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "education" / str(roc) / f"{raw_name}_{roc}.csv"))
        mapping = dict(SCHOOL_COMMON)
        if include_class:
            mapping = {"C_CNT": "class_count", **mapping}
        df = numeric(df, list(mapping))
        df = add_year(df, roc)
        renamed = {raw: f"{prefix}__{name}" for raw, name in mapping.items()}
        pieces.append(df[["TOWN_ID", "year"] + list(mapping)].rename(columns=renamed))
    return pd.concat(pieces, ignore_index=True)


def load_industry() -> pd.DataFrame:
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "industry" / f"industry_{roc}.csv"))
        cols = [c for c in df.columns if c.startswith("C1_")] + ["C_CNT"]
        df = numeric(df, cols)
        df = add_year(df, roc)
        out = df[["TOWN_ID", "year"]].copy()
        out["industry__total_business_count"] = df["C_CNT"]
        out["industry__primary_business_count"] = df["C1_A_CNT"]
        out["industry__industrial_business_count"] = df[["C1_B_CNT", "C1_C_CNT", "C1_D_CNT", "C1_E_CNT", "C1_F_CNT"]].sum(axis=1)
        out["industry__commerce_private_services_business_count"] = df[
            ["C1_G_CNT", "C1_H_CNT", "C1_I_CNT", "C1_J_CNT", "C1_K_CNT", "C1_L_CNT", "C1_M_CNT", "C1_N_CNT", "C1_R_CNT", "C1_S_CNT"]
        ].sum(axis=1)
        out["industry__public_social_services_business_count"] = df[["C1_O_CNT", "C1_P_CNT", "C1_Q_CNT"]].sum(axis=1)
        pieces.append(out)
    return pd.concat(pieces, ignore_index=True)


def load_medical() -> pd.DataFrame:
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "medical facilities" / f"medical facilities_{roc}.csv"))
        df = numeric(df, ["H_CNT", "H_BED", "H_SRVP", "H_SRVB"])
        df = add_year(df, roc)
        pieces.append(
            df[["TOWN_ID", "year", "H_CNT", "H_BED", "H_SRVP", "H_SRVB"]].rename(
                columns={
                    "H_CNT": "medical_facilities__facility_count",
                    "H_BED": "medical_facilities__bed_count",
                    "H_SRVP": "medical_facilities__people_per_facility",
                    "H_SRVB": "medical_facilities__beds_per_1000_people",
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def load_social_welfare() -> pd.DataFrame:
    pieces = []
    for roc in ROC_YEARS:
        df = normalize_ids(read_csv(RAW / "social welfare institutions" / f"social welfare_{roc}.csv"))
        df = numeric(df, ["ECARE_CNT"])
        df = add_year(df, roc)
        pieces.append(df[["TOWN_ID", "year", "ECARE_CNT"]].rename(columns={"ECARE_CNT": "social_welfare__community_care_points"}))
    return pd.concat(pieces, ignore_index=True)


def canonical_place_aliases(panel: pd.DataFrame) -> dict[str, str]:
    places = set((panel["COUNTY"] + panel["TOWN"]).astype(str))
    aliases = {place: place for place in places}
    aliases.update({place.replace("臺", "台"): place for place in places})
    for _, row in panel[["COUNTY", "TOWN"]].drop_duplicates().iterrows():
        county = str(row["COUNTY"])
        town = str(row["TOWN"])
        if town.endswith("市"):
            aliases[county + town[:-1] + "鎮"] = county + town
            aliases[(county + town[:-1] + "鎮").replace("臺", "台")] = county + town
    return aliases


def load_housing(panel: pd.DataFrame) -> pd.DataFrame:
    df = read_csv(RAW / "housing price" / "housing_price_2016Q1_2023Q4.csv")
    df["place"] = df["縣市"].astype(str).str.replace("\u3000", "", regex=False).str.strip()
    aliases = canonical_place_aliases(panel)
    df["place"] = df["place"].map(lambda value: aliases.get(value, value))
    rows = []
    for roc in ROC_YEARS:
        qcols = [f"{roc}Q{i}" for i in range(1, 5)]
        sub = df[["place"] + qcols].copy()
        for c in qcols:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub["housing_price_mean"] = sub[qcols].mean(axis=1)
        sub["year"] = roc + 1911
        rows.append(sub[["place", "year", "housing_price_mean"]])
    return pd.concat(rows, ignore_index=True)


def load_income() -> pd.DataFrame:
    rows = []
    for year in YEARS:
        df = read_csv(RAW / "income" / f"income_{year}.csv")
        if year <= 2022:
            town_col = "鄉鎮市區" if "鄉鎮市區" in df.columns else "縣市別"
            df = df[df["村里"].astype(str).str.strip().eq("合計")].copy()
            df["place"] = df[town_col].astype(str).str.replace("\u3000", "", regex=False).str.strip()
            tax = pd.to_numeric(df["納稅單位(戶)"], errors="coerce")
            income = pd.to_numeric(df["綜合所得總額"], errors="coerce")
        else:
            df = normalize_ids(df)
            df["place"] = df["COUNTY"] + df["TOWN"]
            tax = pd.to_numeric(df["FLD01"], errors="coerce")
            income = pd.to_numeric(df["FLD02"], errors="coerce")
        rows.append(
            pd.DataFrame(
                {
                    "place": df["place"],
                    "year": year,
                    "log_total_income": np.log1p(income),
                    "log_tax_units": np.log1p(tax),
                    "log_income_per_unit": np.log1p(income / tax),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def load_consumption() -> pd.DataFrame:
    rows = []
    for path in [
        RAW / "consumption" / "consumption_2016-01_2019-12.csv",
        RAW / "consumption" / "consumption_2020-01_2023-12.csv",
    ]:
        df = read_csv(path)
        df["year"] = pd.to_numeric(df["發票年月"], errors="coerce") // 100
        df["place"] = (
            df["縣市名稱"].astype(str).str.replace("\u3000", "", regex=False).str.strip()
            + df["鄉鎮市區名稱"].astype(str).str.replace("\u3000", "", regex=False).str.strip()
        )
        df["amount"] = pd.to_numeric(df["平均開立金額"], errors="coerce")
        df["count"] = pd.to_numeric(df["平均開立張數"], errors="coerce")
        rows.append(df[["place", "year", "amount", "count"]])
    grouped = pd.concat(rows, ignore_index=True).groupby(["place", "year"], as_index=False).agg(
        amount=("amount", "sum"),
        count=("count", "sum"),
    )
    grouped["log_invoice_amount"] = np.log1p(grouped["amount"])
    grouped["log_invoice_count"] = np.log1p(grouped["count"])
    grouped["log_transaction_value"] = np.log1p(grouped["amount"] / grouped["count"])
    return grouped[["place", "year", "log_invoice_amount", "log_invoice_count", "log_transaction_value"]]


ELEMENTARY_SUFFIXES = [
    "class_count",
    "school_count",
    "teacher_count",
    "staff_count",
    "student_count",
    "graduate_count",
    "indigenous_student_count",
    "school_land_area",
    "school_building_area",
    "auditorium_count",
    "auditorium_area",
    "classroom_count",
    "classroom_area",
]
SCHOOL_SUFFIXES_WITHOUT_CLASS = [suffix for suffix in ELEMENTARY_SUFFIXES if suffix != "class_count"]

VARIABLES_75 = [
    "population_growth_rate_natural",
    "population_growth_rate_social",
    "population_fluctuations__natural_increase",
    "population_fluctuations__social_increase",
    "population_log_in_out_migration_ratio",
    "log_total_income",
    "log_tax_units",
    "log_income_per_unit",
    "log_invoice_amount",
    "log_invoice_count",
    "log_transaction_value",
    "housing_price_mean",
    "industry__total_business_count",
    "industry__primary_business_count",
    "industry__industrial_business_count",
    "industry__commerce_private_services_business_count",
    "industry__public_social_services_business_count",
    "medical_facilities__facility_count",
    "medical_facilities__bed_count",
    "medical_facilities__people_per_facility",
    "medical_facilities__beds_per_1000_people",
    "social_welfare__community_care_points",
    "education_level__higher_education_count",
    "education_level__secondary_education_count",
    "education_level__basic_or_lower_education_count",
]
for prefix, suffixes in [
    ("education_elementary_school__", ELEMENTARY_SUFFIXES),
    ("education_junior_high_school__", ELEMENTARY_SUFFIXES),
    ("education_high_school__", SCHOOL_SUFFIXES_WITHOUT_CLASS),
    ("education_colleges__", SCHOOL_SUFFIXES_WITHOUT_CLASS),
]:
    VARIABLES_75.extend([prefix + suffix for suffix in suffixes])


def extract_panel() -> pd.DataFrame:
    panel = load_population_base()
    panel = panel.merge(load_population_fluctuations(), on=["TOWN_ID", "year"], how="left")
    panel = add_population_targets(panel)

    blocks = [
        load_education_level(),
        load_school_block("elementary school", "education_elementary_school", True),
        load_school_block("junior high school", "education_junior_high_school", True),
        load_school_block("high school", "education_high_school", False),
        load_school_block("colleges", "education_colleges", False),
        load_industry(),
        load_medical(),
        load_social_welfare(),
    ]
    for block in blocks:
        panel = panel.merge(block, on=["TOWN_ID", "year"], how="left")

    panel["place"] = panel["COUNTY"].astype(str) + panel["TOWN"].astype(str)
    for block in [load_housing(panel), load_income(), load_consumption()]:
        panel = panel.merge(block, on=["place", "year"], how="left")
    panel = panel.drop(columns=["place"])

    return panel[KEYS + VARIABLES_75].sort_values(["TOWN_ID", "year"]).reset_index(drop=True)


def verify_population_formulas(panel: pd.DataFrame) -> list[str]:
    population_check = load_population_base().merge(load_population_fluctuations(), on=["TOWN_ID", "year"], how="left")
    population_check = add_population_targets(population_check)
    population_check = population_check.sort_values(["TOWN_ID", "year"]).reset_index(drop=True)
    panel_check = panel.sort_values(["TOWN_ID", "year"]).reset_index(drop=True)

    lines = ["## Population Formula Verification", ""]
    lines.append("Formulas checked against raw population count and fluctuation columns before the 75-variable subset is exported.")
    lines.append("")
    for col in [
        "population_growth_rate_natural",
        "population_growth_rate_social",
        "population_log_in_out_migration_ratio",
    ]:
        diff = (panel_check[col] - population_check[col]).abs()
        lines.append(f"- `{col}` max absolute formula diff: `{float(diff.max(skipna=True))}`")

    correct_denominator = (
        population_check["population_counts__population"]
        - population_check["population_fluctuations__natural_increase"]
        - population_check["population_fluctuations__social_increase"]
    )
    wrong_denominators = {
        "end_of_year_population": population_check["population_counts__population"],
        "population_minus_natural_only": population_check["population_counts__population"]
        - population_check["population_fluctuations__natural_increase"],
        "population_minus_social_only": population_check["population_counts__population"]
        - population_check["population_fluctuations__social_increase"],
    }
    lines.append("")
    lines.append(f"- Correct denominator is `population - natural_increase - social_increase`; minimum value: `{float(correct_denominator.min())}`")
    for name, denominator in wrong_denominators.items():
        nat_wrong = population_check["population_fluctuations__natural_increase"] / denominator
        soc_wrong = population_check["population_fluctuations__social_increase"] / denominator
        nat_diff = (panel_check["population_growth_rate_natural"] - nat_wrong).abs().max(skipna=True)
        soc_diff = (panel_check["population_growth_rate_social"] - soc_wrong).abs().max(skipna=True)
        lines.append(f"- Against wrong denominator `{name}`: natural max diff `{float(nat_diff)}`, social max diff `{float(soc_diff)}`")
    return lines


def verify_against_slide_bug_free(panel: pd.DataFrame) -> list[str]:
    lines = ["## Slide Bug-Free Panel Comparison", ""]
    if not SLIDE_BUG_FREE.exists():
        lines.append(f"- Skipped; file not found: `{SLIDE_BUG_FREE}`")
        return lines

    slide = pd.read_csv(SLIDE_BUG_FREE, dtype={"COUNTY_ID": str, "TOWN_ID": str})
    slide = slide.sort_values(["TOWN_ID", "year"]).reset_index(drop=True)
    current = panel.copy()
    current["COUNTY_ID"] = current["COUNTY_ID"].astype(str)
    current["TOWN_ID"] = current["TOWN_ID"].astype(str)
    current = current.sort_values(["TOWN_ID", "year"]).reset_index(drop=True)

    key_match = current[KEYS].astype(str).equals(slide[KEYS].astype(str))
    common = [col for col in VARIABLES_75 if col in slide.columns]
    lines.append(f"- Reference: `{SLIDE_BUG_FREE}`")
    lines.append(f"- Key rows match: `{key_match}`")
    lines.append(f"- Compared variables present in slide panel: `{len(common)}`")

    mismatches_1e10 = []
    mismatches_1e5 = []
    for col in common:
        a = pd.to_numeric(current[col], errors="coerce")
        b = pd.to_numeric(slide[col], errors="coerce")
        diff = (a - b).abs()
        bad_1e10 = int((diff > 1e-10).sum())
        bad_1e5 = int((diff > 1e-5).sum())
        maxdiff = float(diff.max(skipna=True)) if diff.notna().any() else float("nan")
        if bad_1e10:
            mismatches_1e10.append((col, bad_1e10, maxdiff))
        if bad_1e5:
            mismatches_1e5.append((col, bad_1e5, maxdiff))

    if mismatches_1e10:
        lines.append("- Variables differing from slide panel above `1e-10`:")
        for col, count, maxdiff in mismatches_1e10:
            lines.append(f"  - `{col}`: {count} rows, max abs diff `{maxdiff}`")
    else:
        lines.append("- No variable differs from slide panel above `1e-10`.")

    if mismatches_1e5:
        lines.append("- Variables differing from slide panel above `1e-5`:")
        for col, count, maxdiff in mismatches_1e5:
            lines.append(f"  - `{col}`: {count} rows, max abs diff `{maxdiff}`")
    else:
        lines.append("- No variable differs from slide panel above `1e-5`.")

    if "log_total_income" in slide.columns:
        income_diff = pd.to_numeric(slide["log_total_income"], errors="coerce") - pd.to_numeric(current["log_total_income"], errors="coerce")
        lines.append(
            "- `log_total_income` slide-minus-extracted mean/std/max_abs: "
            f"`{float(income_diff.mean())}`, `{float(income_diff.std())}`, `{float(income_diff.abs().max())}`; "
            f"`ln(2)` is `{float(np.log(2))}`."
        )
    return lines


def make_report(panel: pd.DataFrame) -> str:
    lines = ["# 75-Variable Panel Extraction Report", ""]
    lines.append(f"Output: `{OUT}`")
    lines.append(f"Shape: `{panel.shape}`")
    lines.append(f"ID/time columns: `{len(KEYS)}`")
    lines.append(f"Extracted variables: `{len(VARIABLES_75)}`")
    lines.append(f"Expected total columns: `{len(KEYS) + len(VARIABLES_75)}`")
    lines.append(f"Column count matches expectation: `{panel.shape[1] == len(KEYS) + len(VARIABLES_75)}`")
    lines.append(f"Duplicate township-year keys: `{int(panel.duplicated(['TOWN_ID', 'year']).sum())}`")
    lines.append("")
    lines.append("## Variables")
    for col in VARIABLES_75:
        lines.append(f"- `{col}`: {int(panel[col].notna().sum())} non-null")
    lines.append("")
    lines.extend(verify_population_formulas(panel))
    lines.append("")
    lines.extend(verify_against_slide_bug_free(panel))
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = extract_panel()
    panel.to_csv(OUT, index=False, encoding="utf-8-sig")
    REPORT.write_text(make_report(panel), encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
