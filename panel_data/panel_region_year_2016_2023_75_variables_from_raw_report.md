# 75-Variable Panel Extraction Report

Output: `/Users/tim/Documents/BDML Project/panel_data/panel_region_year_2016_2023_75_variables_from_raw.csv`
Shape: `(2944, 81)`
ID/time columns: `6`
Extracted variables: `75`
Expected total columns: `81`
Column count matches expectation: `True`
Duplicate township-year keys: `0`

## Variables
- `population_growth_rate_natural`: 2944 non-null
- `population_growth_rate_social`: 2944 non-null
- `population_fluctuations__natural_increase`: 2944 non-null
- `population_fluctuations__social_increase`: 2944 non-null
- `population_log_in_out_migration_ratio`: 2944 non-null
- `log_total_income`: 2944 non-null
- `log_tax_units`: 2944 non-null
- `log_income_per_unit`: 2944 non-null
- `log_invoice_amount`: 2092 non-null
- `log_invoice_count`: 2092 non-null
- `log_transaction_value`: 2092 non-null
- `housing_price_mean`: 1439 non-null
- `industry__total_business_count`: 2944 non-null
- `industry__primary_business_count`: 2944 non-null
- `industry__industrial_business_count`: 2944 non-null
- `industry__commerce_private_services_business_count`: 2944 non-null
- `industry__public_social_services_business_count`: 2944 non-null
- `medical_facilities__facility_count`: 2944 non-null
- `medical_facilities__bed_count`: 2944 non-null
- `medical_facilities__people_per_facility`: 2938 non-null
- `medical_facilities__beds_per_1000_people`: 2944 non-null
- `social_welfare__community_care_points`: 2944 non-null
- `education_level__higher_education_count`: 2944 non-null
- `education_level__secondary_education_count`: 2944 non-null
- `education_level__basic_or_lower_education_count`: 2944 non-null
- `education_elementary_school__class_count`: 2936 non-null
- `education_elementary_school__school_count`: 2936 non-null
- `education_elementary_school__teacher_count`: 2936 non-null
- `education_elementary_school__staff_count`: 2936 non-null
- `education_elementary_school__student_count`: 2936 non-null
- `education_elementary_school__graduate_count`: 2936 non-null
- `education_elementary_school__indigenous_student_count`: 2936 non-null
- `education_elementary_school__school_land_area`: 2936 non-null
- `education_elementary_school__school_building_area`: 2936 non-null
- `education_elementary_school__auditorium_count`: 2936 non-null
- `education_elementary_school__auditorium_area`: 2936 non-null
- `education_elementary_school__classroom_count`: 2936 non-null
- `education_elementary_school__classroom_area`: 2936 non-null
- `education_junior_high_school__class_count`: 2856 non-null
- `education_junior_high_school__school_count`: 2856 non-null
- `education_junior_high_school__teacher_count`: 2856 non-null
- `education_junior_high_school__staff_count`: 2856 non-null
- `education_junior_high_school__student_count`: 2856 non-null
- `education_junior_high_school__graduate_count`: 2856 non-null
- `education_junior_high_school__indigenous_student_count`: 2856 non-null
- `education_junior_high_school__school_land_area`: 2856 non-null
- `education_junior_high_school__school_building_area`: 2856 non-null
- `education_junior_high_school__auditorium_count`: 2856 non-null
- `education_junior_high_school__auditorium_area`: 2856 non-null
- `education_junior_high_school__classroom_count`: 2856 non-null
- `education_junior_high_school__classroom_area`: 2856 non-null
- `education_high_school__school_count`: 1633 non-null
- `education_high_school__teacher_count`: 1633 non-null
- `education_high_school__staff_count`: 1633 non-null
- `education_high_school__student_count`: 1633 non-null
- `education_high_school__graduate_count`: 1633 non-null
- `education_high_school__indigenous_student_count`: 1633 non-null
- `education_high_school__school_land_area`: 1633 non-null
- `education_high_school__school_building_area`: 1633 non-null
- `education_high_school__auditorium_count`: 1633 non-null
- `education_high_school__auditorium_area`: 1633 non-null
- `education_high_school__classroom_count`: 1633 non-null
- `education_high_school__classroom_area`: 1633 non-null
- `education_colleges__school_count`: 747 non-null
- `education_colleges__teacher_count`: 747 non-null
- `education_colleges__staff_count`: 747 non-null
- `education_colleges__student_count`: 747 non-null
- `education_colleges__graduate_count`: 747 non-null
- `education_colleges__indigenous_student_count`: 747 non-null
- `education_colleges__school_land_area`: 747 non-null
- `education_colleges__school_building_area`: 747 non-null
- `education_colleges__auditorium_count`: 747 non-null
- `education_colleges__auditorium_area`: 747 non-null
- `education_colleges__classroom_count`: 747 non-null
- `education_colleges__classroom_area`: 747 non-null

## Population Formula Verification

Formulas checked against raw population count and fluctuation columns before the 75-variable subset is exported.

- `population_growth_rate_natural` max absolute formula diff: `0.0`
- `population_growth_rate_social` max absolute formula diff: `0.0`
- `population_log_in_out_migration_ratio` max absolute formula diff: `0.0`

- Correct denominator is `population - natural_increase - social_increase`; minimum value: `663.0`
- Against wrong denominator `end_of_year_population`: natural max diff `0.001169290440337669`, social max diff `0.010879886008917455`
- Against wrong denominator `population_minus_natural_only`: natural max diff `0.0013595491922402565`, social max diff `0.010332053494386345`
- Against wrong denominator `population_minus_social_only`: natural max diff `0.0005926295907560733`, social max diff `0.001517328702389062`

## Slide Bug-Free Panel Comparison

- Skipped; file not found: `/Users/tim/Documents/BDML Project/slide_recreation_sources/panel_data/panel_region_year_2016_2023_reduced_features_with_population_growth_rates.csv`
