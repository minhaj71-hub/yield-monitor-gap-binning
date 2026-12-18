"""
MASTER COMBINED RESULTS ANALYSIS
================================

Purpose
-------
Combine the final physical-block results from all fields and all four
yield-monitor processing methods into one analysis-ready dataset.

Expected directory structure
----------------------------
RESULTS_ROOT/
│
├── Field B 2024/
│   ├── post-processed/
│   ├── raw_no_binning/
│   ├── raw_binned/
│
├── Field A 2023/
│   └── same three result folders
│
├── Field A 2024/
│   └── same three result folders
│
└── Field A 2025/
    └── same three result folders

The script creates:

RESULTS_ROOT/
└── Combined Analysis/
    ├── 00_input_inventory.csv
    ├── 01_master_physical_block_dataset.csv
    ├── 02_analysis_sample_audit.csv
    ├── 03_overall_metrics_by_field_and_method.csv
    ├── 04_pooled_metrics_by_method.csv
    ├── 05_metrics_by_method_and_speed.csv
    ├── 06_metrics_by_field_method_and_speed.csv
    ├── 07_metrics_by_method_and_gap.csv
    ├── 08_metrics_by_field_method_and_gap.csv
    ├── 09_metrics_by_method_speed_and_gap.csv
    ├── 10_block_error_descriptive_summary.csv
    ├── 11_paired_block_errors_wide.csv
    ├── 12_improvement_vs_raw_no_reassignment.csv
    ├── 13_processing_diagnostic_summary.csv
    ├── 14_gap_mapping_used.csv
    └── README_combined_analysis.txt

No inferential statistical test is performed here yet.

This script is intended to create the clean combined dataset needed before
deciding on repeated-measures / mixed-effects / other formal statistical tests.
"""

import os
import numpy as np
import pandas as pd


# =============================================================================
# USER SETTINGS
# =============================================================================

# -------------------------------------------------------------------------
# CHANGE ONLY THIS PATH.
#
# It should point to the folder containing:
#   Field B 2024
#   Field A 2023
#   Field A 2024
#   Field A 2025
# -------------------------------------------------------------------------

RESULTS_ROOT = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# FIELD DEFINITIONS
# =============================================================================

FIELDS = [
    "Field B 2024",
    "Field B 2025",
    "Field A 2023",
    "Field A 2025",
]


# =============================================================================
# PROCESSING METHODS
# =============================================================================

# Folder name -> clean analysis label

METHODS = {
    "post-processed":
        "Clean Yield Data",

    "raw_no_binning":
        "Raw - No Reassignment",

    "raw_binned":
        "Raw - Reassigned",
}


# Numerical order is useful later for tables and plotting.

METHOD_ORDER = {
    "Clean Yield Data": 1,
    "Raw - No Reassignment": 2,
    "Raw - Reassigned": 3
}


# =============================================================================
# GAP STRUCTURE
# =============================================================================
#
# IMPORTANT INTERPRETATION
# ------------------------
#
# A physical block is associated with the gap immediately BEFORE it.
#
# Block 1:
#     no preceding experimental gap
#
# Block 2:
#     first gap
#
# Block 3:
#     second gap
#
# Block 4:
#     third gap
#
# Therefore, Block 1 is excluded from analyses specifically asking:
# "What is the effect of gap length?"
#
# Field B uses 25, 40 and 80 ft.
#
# Field A 2024 and 2025 use 20, 40 and 80 ft.
#
# Field A 2023 has three physical blocks, therefore two preceding gaps.
#
# If any field layout is later determined to differ, EDIT ONLY THIS
# dictionary.
# =============================================================================

FIELD_GAP_BEFORE_BLOCK_FT = {

    "Field B 2024": {
        1: np.nan,
        2: 20.0, #originally 25m
        3: 40.0,
        4: 80.0,
    },
    
    "Field B 2025": {
        1: np.nan,
        2: 20.0, #originally 25m
        3: 40.0,
        4: 80.0,
    },

    "Field A 2023": {
        1: np.nan,
        2: 40.0,
        3: 80.0,
    },

    "Field A 2025": {
        1: np.nan,
        2: 20.0,
        3: 40.0,
        4: 80.0,
    },
}


# =============================================================================
# REQUIRED SOURCE FILE
# =============================================================================
#
# plot_combine_vs_yield_monitor_comparison.csv is used as the primary
# source because it consistently contains the complete validation information
# across the current fields, including Field B 2025.
#
# It contains:
#
#   Row
#   Physical_Block
#   Target_Speed_mph
#   plot-combine yield
#   yield-monitor yield
#   signed error
#   absolute error
#   percentage error
#   actual speed
#   reassigned points
#   transition-corrected points
#   grain flow
#   moisture where available
#
# Column availability varies slightly by field and method.
# =============================================================================

# Primary source:
# This comparison file consistently contains the plot-combine and
# yield-monitor physical-block yields needed for the combined analysis.
MAIN_SOURCE_FILE = "plot_combine_vs_yield_monitor_comparison.csv"

# Optional fallback:
# Older field-processing scripts sometimes stored the same complete
# validation columns in physical_block_diagnostic_summary.csv.
FALLBACK_SOURCE_FILE = "physical_block_diagnostic_summary.csv"

OVERALL_SOURCE_FILE = "overall_validation_metrics.csv"


# =============================================================================
# OUTPUT DIRECTORY
# =============================================================================

OUTPUT_DIR = os.path.join(
    RESULTS_ROOT,
    "Combined Analysis"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def clean_columns(df):
    """Remove unwanted leading/trailing spaces from column labels."""

    out = df.copy()

    out.columns = (
        out.columns
        .astype(str)
        .str.strip()
    )

    return out


def safe_numeric(series):
    """Convert a pandas Series to numeric without raising errors."""

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def calculate_validation_metrics(reference, prediction):
    """
    Calculate validation metrics.

    reference:
        plot-combine physical-block yield

    prediction:
        yield-monitor physical-block yield
    """

    reference = pd.to_numeric(
        pd.Series(reference),
        errors="coerce"
    ).to_numpy(dtype=float)

    prediction = pd.to_numeric(
        pd.Series(prediction),
        errors="coerce"
    ).to_numpy(dtype=float)

    valid = (
        np.isfinite(reference)
        & np.isfinite(prediction)
    )

    reference = reference[valid]
    prediction = prediction[valid]

    n = len(reference)

    if n == 0:

        return {
            "N": 0,
            "RMSE_bu_ac": np.nan,
            "MAE_bu_ac": np.nan,
            "Bias_bu_ac": np.nan,
            "MAPE_percent": np.nan,
            "Median_Absolute_Error_bu_ac": np.nan,
            "Mean_Absolute_Percent_Error": np.nan,
            "R2": np.nan,
            "Regression_Slope": np.nan,
            "Regression_Intercept": np.nan,
        }

    error = prediction - reference

    absolute_error = np.abs(error)

    rmse = float(
        np.sqrt(
            np.mean(error ** 2)
        )
    )

    mae = float(
        np.mean(absolute_error)
    )

    bias = float(
        np.mean(error)
    )

    median_ae = float(
        np.median(absolute_error)
    )

    nonzero = (
        reference != 0
    )

    if nonzero.any():

        ape = (
            np.abs(
                error[nonzero]
                / reference[nonzero]
            )
            * 100.0
        )

        mape = float(
            np.mean(ape)
        )

    else:

        mape = np.nan

    if (
        n >= 2
        and np.std(reference) > 0
        and np.std(prediction) > 0
    ):

        correlation = np.corrcoef(
            reference,
            prediction
        )[0, 1]

        r2 = float(
            correlation ** 2
        )

        slope, intercept = np.polyfit(
            reference,
            prediction,
            1
        )

        slope = float(slope)
        intercept = float(intercept)

    else:

        r2 = np.nan
        slope = np.nan
        intercept = np.nan

    return {
        "N": int(n),
        "RMSE_bu_ac": rmse,
        "MAE_bu_ac": mae,
        "Bias_bu_ac": bias,
        "MAPE_percent": mape,
        "Median_Absolute_Error_bu_ac": median_ae,
        "Mean_Absolute_Percent_Error": mape,
        "R2": r2,
        "Regression_Slope": slope,
        "Regression_Intercept": intercept,
    }


def calculate_group_metrics(
    dataframe,
    group_columns
):
    """
    Calculate validation metrics for one or more grouping variables.
    """

    rows = []

    if isinstance(
        group_columns,
        str
    ):
        group_columns = [
            group_columns
        ]

    grouped = dataframe.groupby(
        group_columns,
        dropna=False,
        sort=True
    )

    for group_values, group in grouped:

        if not isinstance(
            group_values,
            tuple
        ):
            group_values = (
                group_values,
            )

        metrics = (
            calculate_validation_metrics(
                group[
                    "Plot_Combine_Yield_bu_ac"
                ],
                group[
                    "Yield_Monitor_Yield_bu_ac"
                ]
            )
        )

        row = {}

        for column, value in zip(
            group_columns,
            group_values
        ):
            row[column] = value

        row.update(metrics)

        # Additional error-distribution information

        error = pd.to_numeric(
            group[
                "Difference_YM_minus_Plot_bu_ac"
            ],
            errors="coerce"
        )

        absolute_error = pd.to_numeric(
            group[
                "Absolute_Error_bu_ac"
            ],
            errors="coerce"
        )

        absolute_percent_error = pd.to_numeric(
            group[
                "Absolute_Percent_Error"
            ],
            errors="coerce"
        )

        row[
            "Error_SD_bu_ac"
        ] = error.std()

        row[
            "Absolute_Error_SD_bu_ac"
        ] = absolute_error.std()

        row[
            "Median_Absolute_Error_bu_ac"
        ] = absolute_error.median()

        row[
            "Q25_Absolute_Error_bu_ac"
        ] = absolute_error.quantile(
            0.25
        )

        row[
            "Q75_Absolute_Error_bu_ac"
        ] = absolute_error.quantile(
            0.75
        )

        row[
            "Mean_Absolute_Percent_Error"
        ] = absolute_percent_error.mean()

        row[
            "Median_Absolute_Percent_Error"
        ] = absolute_percent_error.median()

        rows.append(row)

    return pd.DataFrame(rows)


def add_gap_information(df):
    """
    Add preceding-gap length to each physical block.

    Physical Block 1 has no preceding experimental gap.
    """

    out = df.copy()

    gap_values = []

    for _, row in out.iterrows():

        field = row["Field"]

        physical_block = int(
            row["Physical_Block"]
        )

        field_map = (
            FIELD_GAP_BEFORE_BLOCK_FT.get(
                field,
                {}
            )
        )

        gap = field_map.get(
            physical_block,
            np.nan
        )

        gap_values.append(
            gap
        )

    out[
        "Preceding_Gap_ft"
    ] = gap_values

    out[
        "Has_Preceding_Experimental_Gap"
    ] = (
        out[
            "Preceding_Gap_ft"
        ].notna()
    )

    out[
        "Gap_Label"
    ] = np.where(
        out[
            "Preceding_Gap_ft"
        ].notna(),
        out[
            "Preceding_Gap_ft"
        ].map(
            lambda x:
                f"{x:g} ft"
                if pd.notna(x)
                else "No preceding gap"
        ),
        "No preceding gap"
    )

    return out


# =============================================================================
# STEP 1 — INVENTORY AND IMPORT
# =============================================================================

inventory_rows = []
master_tables = []
overall_tables = []

print(
    "\n============================================================"
)
print(
    "READING ALL FIELD × PROCESSING-METHOD RESULTS"
)
print(
    "============================================================"
)

for field in FIELDS:

    for folder_name, method_name in METHODS.items():

        method_dir = os.path.join(
            RESULTS_ROOT,
            field,
            folder_name
        )

        primary_main_file = os.path.join(
            method_dir,
            MAIN_SOURCE_FILE
        )

        fallback_main_file = os.path.join(
            method_dir,
            FALLBACK_SOURCE_FILE
        )

        overall_file = os.path.join(
            method_dir,
            OVERALL_SOURCE_FILE
        )

        primary_exists = os.path.exists(
            primary_main_file
        )

        fallback_exists = os.path.exists(
            fallback_main_file
        )

        # Prefer the comparison file because it is the most consistent
        # complete validation table across all current fields, including
        # Field B 2025.
        if primary_exists:
            main_file = primary_main_file
            source_file_used = MAIN_SOURCE_FILE

        elif fallback_exists:
            main_file = fallback_main_file
            source_file_used = FALLBACK_SOURCE_FILE

        else:
            main_file = primary_main_file
            source_file_used = None

        main_exists = (
            primary_exists
            or fallback_exists
        )

        overall_exists = os.path.exists(
            overall_file
        )

        inventory_record = {
            "Field": field,
            "Method": method_name,
            "Method_Folder": folder_name,
            "Primary_Main_File": primary_main_file,
            "Primary_Main_File_Exists": primary_exists,
            "Fallback_Main_File": fallback_main_file,
            "Fallback_Main_File_Exists": fallback_exists,
            "Source_File_Used": source_file_used,
            "Main_File": main_file,
            "Main_File_Exists": main_exists,
            "Overall_File_Exists": overall_exists,
        }

        if main_exists:

            df = pd.read_csv(
                main_file
            )

            df = clean_columns(df)

            # -------------------------------------------------------------
            # STANDARDIZE ALTERNATIVE DIAGNOSTIC COLUMN NAMES
            # -------------------------------------------------------------
            #
            # Different field-processing scripts used slightly different
            # labels for a few diagnostics.  Create standard aliases here
            # without changing the original source columns.
            # -------------------------------------------------------------

            if (
                "Number_of_Reassigned_Gap_Points"
                not in df.columns
                and "Number_of_Reassigned_Points"
                in df.columns
            ):
                df[
                    "Number_of_Reassigned_Gap_Points"
                ] = df[
                    "Number_of_Reassigned_Points"
                ]

            if (
                "Total_Grain_bushels_Final"
                not in df.columns
                and "Total_Grain_bushels"
                in df.columns
            ):
                df[
                    "Total_Grain_bushels_Final"
                ] = df[
                    "Total_Grain_bushels"
                ]

            inventory_record[
                "Main_File_Rows"
            ] = len(df)

            inventory_record[
                "Main_File_Columns"
            ] = len(df.columns)

            # -------------------------------------------------------------
            # REQUIRED COLUMNS
            # -------------------------------------------------------------

            required = [
                "Row",
                "Physical_Block",
                "Plot_Combine_Physical_Block_Yield_bu_ac",
                "Yield_Monitor_Physical_Block_Yield_bu_ac",
            ]

            missing = [
                column
                for column in required
                if column not in df.columns
            ]

            if missing:

                inventory_record[
                    "Status"
                ] = (
                    "Missing required columns: "
                    + ", ".join(missing)
                )

                inventory_rows.append(
                    inventory_record
                )

                print(
                    f"WARNING: {field} | {method_name}"
                )

                print(
                    f"Source file used: {source_file_used}"
                )

                print(
                    f"Missing columns: {missing}"
                )

                print(
                    f"Available columns: {list(df.columns)}"
                )

                continue

            # -------------------------------------------------------------
            # STANDARDIZE COLUMN NAMES
            # -------------------------------------------------------------

            rename_map = {

                "Plot_Combine_Physical_Block_Yield_bu_ac":
                    "Plot_Combine_Yield_bu_ac",

                "Yield_Monitor_Physical_Block_Yield_bu_ac":
                    "Yield_Monitor_Yield_bu_ac",
            }

            df = df.rename(
                columns=rename_map
            )

            # -------------------------------------------------------------
            # STANDARD IDENTIFIERS
            # -------------------------------------------------------------

            df.insert(
                0,
                "Field",
                field
            )

            df.insert(
                1,
                "Method",
                method_name
            )

            df.insert(
                2,
                "Method_Order",
                METHOD_ORDER[
                    method_name
                ]
            )

            # -------------------------------------------------------------
            # NUMERIC CONVERSION
            # -------------------------------------------------------------

            numeric_candidates = [
                "Row",
                "Physical_Block",
                "Target_Speed_mph",
                "Physical_Block_Length_ft",

                "Plot_Combine_Yield_bu_ac",
                "Yield_Monitor_Yield_bu_ac",

                "Difference_YM_minus_Plot_bu_ac",
                "Absolute_Error_bu_ac",
                "Percent_Error",
                "Absolute_Percent_Error",

                "Total_Grain_bushels_Final",
                "Total_Harvested_Area_acres",

                "Number_of_Yield_Points",
                "Number_of_Reassigned_Gap_Points",
                "Reassigned_Point_Percentage",

                "Mean_Logging_Interval",
                "Mean_Travel_Speed_mph",

                "Number_of_Transition_Corrected_Points",
                "Transition_Corrected_Point_Percentage",

                "Mean_Original_Grain_Flow",
                "Mean_Transition_Corrected_Grain_Flow",

                "Mean_Grain_Flow",
                "Minimum_Grain_Flow",
                "Maximum_Grain_Flow",

                "Minimum_Transition_Corrected_Grain_Flow",
                "Maximum_Transition_Corrected_Grain_Flow",

                "Mean_Moisture_percent",
                "Plot_Combine_Block_Moisture_percent",

                "Bushels_per_Yield_Point",
            ]

            for column in numeric_candidates:

                if column in df.columns:

                    df[column] = (
                        safe_numeric(
                            df[column]
                        )
                    )

            # -------------------------------------------------------------
            # RE-CALCULATE ERROR TO GUARANTEE CONSISTENCY
            # -------------------------------------------------------------

            df[
                "Difference_YM_minus_Plot_bu_ac"
            ] = (
                df[
                    "Yield_Monitor_Yield_bu_ac"
                ]
                - df[
                    "Plot_Combine_Yield_bu_ac"
                ]
            )

            df[
                "Absolute_Error_bu_ac"
            ] = (
                df[
                    "Difference_YM_minus_Plot_bu_ac"
                ].abs()
            )

            df[
                "Percent_Error"
            ] = np.where(

                df[
                    "Plot_Combine_Yield_bu_ac"
                ] != 0,

                100.0
                * df[
                    "Difference_YM_minus_Plot_bu_ac"
                ]
                / df[
                    "Plot_Combine_Yield_bu_ac"
                ],

                np.nan
            )

            df[
                "Absolute_Percent_Error"
            ] = (
                df[
                    "Percent_Error"
                ].abs()
            )

            # -------------------------------------------------------------
            # UNIQUE OBSERVATION IDENTIFIERS
            # -------------------------------------------------------------

            df[
                "Field_Row_ID"
            ] = (
                df["Field"].astype(str)
                + " | Row "
                + df["Row"]
                .astype("Int64")
                .astype(str)
            )

            df[
                "Physical_Block_ID"
            ] = (
                df["Field"].astype(str)
                + " | Row "
                + df["Row"]
                .astype("Int64")
                .astype(str)
                + " | Block "
                + df[
                    "Physical_Block"
                ]
                .astype("Int64")
                .astype(str)
            )

            # Method-specific ID

            df[
                "Observation_Method_ID"
            ] = (
                df[
                    "Physical_Block_ID"
                ]
                + " | "
                + df["Method"]
            )

            master_tables.append(
                df
            )

            inventory_record[
                "Status"
            ] = "Loaded"

            print(
                f"Loaded: {field} | {method_name} "
                f"| {len(df)} blocks "
                f"| source: {source_file_used}"
            )

        else:

            inventory_record[
                "Status"
            ] = "Main file missing"

            print(
                f"MISSING: {main_file}"
            )

        inventory_rows.append(
            inventory_record
        )

        # -------------------------------------------------------------
        # ORIGINAL OVERALL METRIC FILE
        # -------------------------------------------------------------

        if overall_exists:

            overall = pd.read_csv(
                overall_file
            )

            overall = clean_columns(
                overall
            )

            overall.insert(
                0,
                "Field",
                field
            )

            overall.insert(
                1,
                "Method",
                method_name
            )

            overall.insert(
                2,
                "Method_Order",
                METHOD_ORDER[
                    method_name
                ]
            )

            overall_tables.append(
                overall
            )


# =============================================================================
# SAVE INVENTORY
# =============================================================================

inventory_df = pd.DataFrame(
    inventory_rows
)

inventory_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "00_input_inventory.csv"
    ),
    index=False
)


# =============================================================================
# CHECK WHETHER DATA WERE FOUND
# =============================================================================

if not master_tables:

    raise RuntimeError(
        "\nNo valid physical-block comparison files were loaded.\n"
        "The script first looks for plot_combine_vs_yield_monitor_comparison.csv "
        "and then falls back to physical_block_diagnostic_summary.csv.\n"
        "Check RESULTS_ROOT, folder names, and required columns."
    )


# =============================================================================
# POST-IMPORT COMPLETENESS CHECK
# =============================================================================
#
# Every field should normally contribute one table for each retained method.
# This check prevents a field from being silently omitted.
# =============================================================================

loaded_inventory = inventory_df[
    inventory_df["Status"] == "Loaded"
].copy()

expected_pairs = {
    (field, method_name)
    for field in FIELDS
    for method_name in METHODS.values()
}

loaded_pairs = set(
    zip(
        loaded_inventory["Field"],
        loaded_inventory["Method"]
    )
)

missing_pairs = sorted(
    expected_pairs - loaded_pairs
)

if missing_pairs:

    print(
        "\n============================================================"
    )
    print(
        "WARNING — INCOMPLETE FIELD × METHOD IMPORT"
    )
    print(
        "============================================================"
    )

    for field, method in missing_pairs:
        print(
            f"  Missing: {field} | {method}"
        )

    raise RuntimeError(
        "\nThe combined analysis was stopped because one or more expected "
        "field × method datasets were not loaded. Review "
        "00_input_inventory.csv and the warnings above."
    )

else:

    print(
        "\nAll expected field × method datasets were loaded successfully."
    )


# =============================================================================
# STEP 2 — CREATE MASTER PHYSICAL-BLOCK DATASET
# =============================================================================

master = pd.concat(
    master_tables,
    ignore_index=True,
    sort=False
)

master = add_gap_information(
    master
)

master = master.sort_values(
    [
        "Field",
        "Method_Order",
        "Row",
        "Physical_Block"
    ]
).reset_index(
    drop=True
)

master.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "01_master_physical_block_dataset.csv"
    ),
    index=False
)


# =============================================================================
# STEP 3 — SAMPLE / COMPLETENESS AUDIT
# =============================================================================

sample_audit = (
    master
    .groupby(
        [
            "Field",
            "Method",
            "Method_Order"
        ],
        as_index=False
    )
    .agg(
        Number_of_Rows=(
            "Row",
            "nunique"
        ),
        Number_of_Physical_Blocks=(
            "Physical_Block_ID",
            "nunique"
        ),
        Number_of_Processing_Records=(
            "Observation_Method_ID",
            "count"
        ),
        Number_with_Plot_Combine_Yield=(
            "Plot_Combine_Yield_bu_ac",
            lambda x:
                int(
                    x.notna().sum()
                )
        ),
        Number_with_YM_Yield=(
            "Yield_Monitor_Yield_bu_ac",
            lambda x:
                int(
                    x.notna().sum()
                )
        ),
        Number_with_Target_Speed=(
            "Target_Speed_mph",
            lambda x:
                int(
                    x.notna().sum()
                )
        ),
        Number_with_Actual_Speed=(
            "Mean_Travel_Speed_mph",
            lambda x:
                int(
                    x.notna().sum()
                )
        ),
    )
)

sample_audit = sample_audit.sort_values(
    [
        "Field",
        "Method_Order"
    ]
)

sample_audit.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "02_analysis_sample_audit.csv"
    ),
    index=False
)


# =============================================================================
# STEP 4 — FIELD × METHOD METRICS
# =============================================================================

field_method_metrics = (
    calculate_group_metrics(
        master,
        [
            "Field",
            "Method",
            "Method_Order"
        ]
    )
)

field_method_metrics = (
    field_method_metrics
    .sort_values(
        [
            "Field",
            "Method_Order"
        ]
    )
    .reset_index(
        drop=True
    )
)

field_method_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "03_overall_metrics_by_field_and_method.csv"
    ),
    index=False
)


# =============================================================================
# STEP 5 — POOLED METHOD PERFORMANCE
# =============================================================================
#
# NOTE:
# These are descriptive pooled metrics across all available physical blocks.
#
# They are NOT yet inferential statistical results.
# =============================================================================

pooled_method_metrics = (
    calculate_group_metrics(
        master,
        [
            "Method",
            "Method_Order"
        ]
    )
)

pooled_method_metrics = (
    pooled_method_metrics
    .sort_values(
        "Method_Order"
    )
    .reset_index(
        drop=True
    )
)

pooled_method_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "04_pooled_metrics_by_method.csv"
    ),
    index=False
)


# =============================================================================
# STEP 6 — PROCESSING METHOD × TARGET SPEED
# =============================================================================

method_speed_metrics = (
    calculate_group_metrics(
        master.dropna(
            subset=[
                "Target_Speed_mph"
            ]
        ),
        [
            "Method",
            "Method_Order",
            "Target_Speed_mph"
        ]
    )
)

method_speed_metrics = (
    method_speed_metrics
    .sort_values(
        [
            "Method_Order",
            "Target_Speed_mph"
        ]
    )
    .reset_index(
        drop=True
    )
)

method_speed_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "05_metrics_by_method_and_speed.csv"
    ),
    index=False
)


# =============================================================================
# STEP 7 — FIELD × METHOD × SPEED
# =============================================================================

field_method_speed_metrics = (
    calculate_group_metrics(
        master.dropna(
            subset=[
                "Target_Speed_mph"
            ]
        ),
        [
            "Field",
            "Method",
            "Method_Order",
            "Target_Speed_mph"
        ]
    )
)

field_method_speed_metrics = (
    field_method_speed_metrics
    .sort_values(
        [
            "Field",
            "Method_Order",
            "Target_Speed_mph"
        ]
    )
    .reset_index(
        drop=True
    )
)

field_method_speed_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "06_metrics_by_field_method_and_speed.csv"
    ),
    index=False
)


# =============================================================================
# STEP 8 — METHOD × PRECEDING GAP
# =============================================================================
#
# Block 1 is intentionally excluded because there is no preceding
# experimental gap.
# =============================================================================

gap_data = master[
    master[
        "Has_Preceding_Experimental_Gap"
    ]
].copy()

method_gap_metrics = (
    calculate_group_metrics(
        gap_data,
        [
            "Method",
            "Method_Order",
            "Preceding_Gap_ft"
        ]
    )
)

method_gap_metrics = (
    method_gap_metrics
    .sort_values(
        [
            "Method_Order",
            "Preceding_Gap_ft"
        ]
    )
    .reset_index(
        drop=True
    )
)

method_gap_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "07_metrics_by_method_and_gap.csv"
    ),
    index=False
)


# =============================================================================
# STEP 9 — FIELD × METHOD × GAP
# =============================================================================

field_method_gap_metrics = (
    calculate_group_metrics(
        gap_data,
        [
            "Field",
            "Method",
            "Method_Order",
            "Preceding_Gap_ft"
        ]
    )
)

field_method_gap_metrics = (
    field_method_gap_metrics
    .sort_values(
        [
            "Field",
            "Method_Order",
            "Preceding_Gap_ft"
        ]
    )
    .reset_index(
        drop=True
    )
)

field_method_gap_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "08_metrics_by_field_method_and_gap.csv"
    ),
    index=False
)


# =============================================================================
# STEP 10 — METHOD × SPEED × GAP
# =============================================================================

speed_gap_data = gap_data.dropna(
    subset=[
        "Target_Speed_mph"
    ]
).copy()

method_speed_gap_metrics = (
    calculate_group_metrics(
        speed_gap_data,
        [
            "Method",
            "Method_Order",
            "Target_Speed_mph",
            "Preceding_Gap_ft"
        ]
    )
)

method_speed_gap_metrics = (
    method_speed_gap_metrics
    .sort_values(
        [
            "Method_Order",
            "Target_Speed_mph",
            "Preceding_Gap_ft"
        ]
    )
    .reset_index(
        drop=True
    )
)

method_speed_gap_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "09_metrics_by_method_speed_and_gap.csv"
    ),
    index=False
)


# =============================================================================
# STEP 11 — ERROR DISTRIBUTION DESCRIPTIVE SUMMARY
# =============================================================================

error_descriptive = (
    master
    .groupby(
        [
            "Field",
            "Method",
            "Method_Order"
        ],
        as_index=False
    )
    .agg(

        N=(
            "Absolute_Error_bu_ac",
            "count"
        ),

        Mean_Signed_Error_bu_ac=(
            "Difference_YM_minus_Plot_bu_ac",
            "mean"
        ),

        SD_Signed_Error_bu_ac=(
            "Difference_YM_minus_Plot_bu_ac",
            "std"
        ),

        Mean_Absolute_Error_bu_ac=(
            "Absolute_Error_bu_ac",
            "mean"
        ),

        Median_Absolute_Error_bu_ac=(
            "Absolute_Error_bu_ac",
            "median"
        ),

        Minimum_Absolute_Error_bu_ac=(
            "Absolute_Error_bu_ac",
            "min"
        ),

        Maximum_Absolute_Error_bu_ac=(
            "Absolute_Error_bu_ac",
            "max"
        ),

        Mean_Absolute_Percent_Error=(
            "Absolute_Percent_Error",
            "mean"
        ),

        Median_Absolute_Percent_Error=(
            "Absolute_Percent_Error",
            "median"
        ),
    )
)

error_descriptive = error_descriptive.sort_values(
    [
        "Field",
        "Method_Order"
    ]
)

error_descriptive.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "10_block_error_descriptive_summary.csv"
    ),
    index=False
)


# =============================================================================
# STEP 12 — PAIRED BLOCK ERROR TABLE
# =============================================================================
#
# Very important:
#
# The same Row × Physical Block is processed using all three methods.
#
# This table puts the four method errors next to one another so that future
# statistical analysis can treat processing method as a repeated condition
# rather than incorrectly treating all observations as independent.
# =============================================================================

paired_base_columns = [
    "Field",
    "Row",
    "Physical_Block",
    "Physical_Block_ID",
    "Target_Speed_mph",
    "Mean_Travel_Speed_mph",
    "Preceding_Gap_ft",
    "Plot_Combine_Yield_bu_ac",
]


base = (
    master[
        paired_base_columns
    ]
    .drop_duplicates(
        subset=[
            "Physical_Block_ID"
        ]
    )
    .copy()
)


error_wide = (
    master
    .pivot_table(
        index=[
            "Physical_Block_ID"
        ],
        columns="Method",
        values=[
            "Yield_Monitor_Yield_bu_ac",
            "Difference_YM_minus_Plot_bu_ac",
            "Absolute_Error_bu_ac",
            "Absolute_Percent_Error"
        ],
        aggfunc="first"
    )
)


# Flatten MultiIndex columns

error_wide.columns = [
    f"{metric}__{method}"
    for metric, method
    in error_wide.columns
]

error_wide = (
    error_wide
    .reset_index()
)

paired = base.merge(
    error_wide,
    on="Physical_Block_ID",
    how="left"
)

paired = paired.sort_values(
    [
        "Field",
        "Row",
        "Physical_Block"
    ]
).reset_index(
    drop=True
)

paired.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "11_paired_block_errors_wide.csv"
    ),
    index=False
)


# =============================================================================
# STEP 13 — IMPROVEMENT RELATIVE TO RAW DATA WITH NO REASSIGNMENT
# =============================================================================
#
# Baseline:
#     Raw - No Reassignment
#
# Positive "Absolute_Error_Reduction" means that the method improved
# agreement with the plot combine.
# =============================================================================

baseline_method = (
    "Raw - No Reassignment"
)

baseline_error_column = (
    "Absolute_Error_bu_ac__"
    + baseline_method
)

baseline_ape_column = (
    "Absolute_Percent_Error__"
    + baseline_method
)

improvement_rows = []

if baseline_error_column in paired.columns:

    for method in [
        "Clean Yield Data",
        "Raw - Reassigned",
    ]:

        method_error_column = (
            "Absolute_Error_bu_ac__"
            + method
        )

        method_ape_column = (
            "Absolute_Percent_Error__"
            + method
        )

        if method_error_column not in paired.columns:
            continue

        temp = paired[
            [
                "Field",
                "Row",
                "Physical_Block",
                "Physical_Block_ID",
                "Target_Speed_mph",
                "Preceding_Gap_ft",
                baseline_error_column,
                method_error_column
            ]
        ].copy()

        temp[
            "Comparison_Method"
        ] = method

        temp[
            "Baseline_Method"
        ] = baseline_method

        temp[
            "Baseline_Absolute_Error_bu_ac"
        ] = temp[
            baseline_error_column
        ]

        temp[
            "Method_Absolute_Error_bu_ac"
        ] = temp[
            method_error_column
        ]

        temp[
            "Absolute_Error_Reduction_bu_ac"
        ] = (
            temp[
                "Baseline_Absolute_Error_bu_ac"
            ]
            - temp[
                "Method_Absolute_Error_bu_ac"
            ]
        )

        temp[
            "Absolute_Error_Reduction_Percent"
        ] = np.where(

            temp[
                "Baseline_Absolute_Error_bu_ac"
            ] > 0,

            100.0
            * temp[
                "Absolute_Error_Reduction_bu_ac"
            ]
            / temp[
                "Baseline_Absolute_Error_bu_ac"
            ],

            np.nan
        )

        temp[
            "Improved_vs_Baseline"
        ] = (
            temp[
                "Absolute_Error_Reduction_bu_ac"
            ] > 0
        )

        if (
            baseline_ape_column
            in paired.columns
            and method_ape_column
            in paired.columns
        ):

            temp[
                "Baseline_Absolute_Percent_Error"
            ] = paired[
                baseline_ape_column
            ]

            temp[
                "Method_Absolute_Percent_Error"
            ] = paired[
                method_ape_column
            ]

        improvement_rows.append(
            temp
        )


if improvement_rows:

    improvement = pd.concat(
        improvement_rows,
        ignore_index=True
    )

    improvement = improvement[
        [
            "Field",
            "Row",
            "Physical_Block",
            "Physical_Block_ID",
            "Target_Speed_mph",
            "Preceding_Gap_ft",

            "Baseline_Method",
            "Comparison_Method",

            "Baseline_Absolute_Error_bu_ac",
            "Method_Absolute_Error_bu_ac",

            "Absolute_Error_Reduction_bu_ac",
            "Absolute_Error_Reduction_Percent",
            "Improved_vs_Baseline",

        ] + [

            column
            for column in [
                "Baseline_Absolute_Percent_Error",
                "Method_Absolute_Percent_Error"
            ]
            if column
            in improvement.columns

        ]
    ]

else:

    improvement = pd.DataFrame()


improvement.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "12_improvement_vs_raw_no_reassignment.csv"
    ),
    index=False
)


# =============================================================================
# STEP 14 — PROCESSING DIAGNOSTICS
# =============================================================================
#
# These variables can later help explain WHY one method works better.
# =============================================================================

diagnostic_agg = {}


if (
    "Number_of_Yield_Points"
    in master.columns
):

    diagnostic_agg[
        "Mean_Number_of_Yield_Points"
    ] = (
        "Number_of_Yield_Points",
        "mean"
    )


if (
    "Number_of_Reassigned_Gap_Points"
    in master.columns
):

    diagnostic_agg[
        "Mean_Number_of_Reassigned_Gap_Points"
    ] = (
        "Number_of_Reassigned_Gap_Points",
        "mean"
    )


if (
    "Reassigned_Point_Percentage"
    in master.columns
):

    diagnostic_agg[
        "Mean_Reassigned_Point_Percentage"
    ] = (
        "Reassigned_Point_Percentage",
        "mean"
    )


if (
    "Number_of_Transition_Corrected_Points"
    in master.columns
):

    diagnostic_agg[
        "Mean_Number_of_Transition_Corrected_Points"
    ] = (
        "Number_of_Transition_Corrected_Points",
        "mean"
    )


if (
    "Transition_Corrected_Point_Percentage"
    in master.columns
):

    diagnostic_agg[
        "Mean_Transition_Corrected_Point_Percentage"
    ] = (
        "Transition_Corrected_Point_Percentage",
        "mean"
    )


if (
    "Mean_Travel_Speed_mph"
    in master.columns
):

    diagnostic_agg[
        "Mean_Actual_Travel_Speed_mph"
    ] = (
        "Mean_Travel_Speed_mph",
        "mean"
    )


if (
    "Mean_Logging_Interval"
    in master.columns
):

    diagnostic_agg[
        "Mean_Logging_Interval"
    ] = (
        "Mean_Logging_Interval",
        "mean"
    )


if (
    "Mean_Moisture_percent"
    in master.columns
):

    diagnostic_agg[
        "Mean_Moisture_percent"
    ] = (
        "Mean_Moisture_percent",
        "mean"
    )


if diagnostic_agg:

    diagnostic_summary = (
        master
        .groupby(
            [
                "Field",
                "Method",
                "Method_Order"
            ],
            as_index=False
        )
        .agg(
            **diagnostic_agg
        )
    )

    diagnostic_summary = (
        diagnostic_summary
        .sort_values(
            [
                "Field",
                "Method_Order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

else:

    diagnostic_summary = pd.DataFrame()


diagnostic_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "13_processing_diagnostic_summary.csv"
    ),
    index=False
)


# =============================================================================
# STEP 15 — SAVE GAP MAPPING USED
# =============================================================================

gap_mapping_rows = []

for field, block_map in (
    FIELD_GAP_BEFORE_BLOCK_FT.items()
):

    for block, gap in (
        block_map.items()
    ):

        gap_mapping_rows.append({
            "Field": field,
            "Physical_Block": block,
            "Preceding_Gap_ft": gap,
            "Included_in_Gap_Length_Analysis":
                pd.notna(gap)
        })


gap_mapping_df = pd.DataFrame(
    gap_mapping_rows
)

gap_mapping_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "14_gap_mapping_used.csv"
    ),
    index=False
)


# =============================================================================
# STEP 16 — CREATE README
# =============================================================================

readme_text = """
COMBINED ANALYSIS OUTPUT GUIDE
==============================

00_input_inventory.csv
----------------------
Checks whether each expected field × method file was found and loaded.

01_master_physical_block_dataset.csv
------------------------------------
MOST IMPORTANT FILE.

One row represents one:
    Field × Processing Method × Row × Physical Block

Contains yields, errors, speed, gap information and available diagnostics.

02_analysis_sample_audit.csv
----------------------------
Checks sample size and completeness for each field × processing method.

03_overall_metrics_by_field_and_method.csv
------------------------------------------
Main field-level comparison of:
    Clean Yield Data
    Raw - No Reassignment
    Raw - Reassigned
    Transition-Aware

Metrics include:
    RMSE
    MAE
    Bias
    MAPE
    R2
    Regression slope
    Regression intercept
    error-distribution statistics

04_pooled_metrics_by_method.csv
-------------------------------
Descriptive pooled comparison of the three processing methods across all fields.

These are descriptive metrics, not inferential statistical tests.

05_metrics_by_method_and_speed.csv
----------------------------------
Comparison by processing method × target speed.

06_metrics_by_field_method_and_speed.csv
----------------------------------------
Same analysis separated by field.

07_metrics_by_method_and_gap.csv
--------------------------------
Processing-method comparison by preceding experimental gap.

Physical Block 1 is excluded because it has no preceding experimental gap.

08_metrics_by_field_method_and_gap.csv
--------------------------------------
Same gap analysis separated by field.

09_metrics_by_method_speed_and_gap.csv
--------------------------------------
Descriptive interaction table:
    processing method × speed × preceding gap

10_block_error_descriptive_summary.csv
--------------------------------------
Distribution of block-level error for each field × method.

11_paired_block_errors_wide.csv
-------------------------------
VERY IMPORTANT FOR FUTURE STATISTICAL TESTING.

The three processing-method results for the SAME physical block are placed
on the same row. This preserves the repeated/paired nature of the data.

12_improvement_vs_raw_no_reassignment.csv
-----------------------------------------
For each physical block, calculates improvement relative to:
    Raw - No Reassignment

Positive Absolute_Error_Reduction_bu_ac means the alternative method
reduced error.

13_processing_diagnostic_summary.csv
------------------------------------
Summarizes reassigned points, transition-corrected points, speed,
logging interval, moisture where available, and other processing diagnostics.

14_gap_mapping_used.csv
-----------------------
Records exactly how physical blocks were associated with preceding gaps.

IMPORTANT GAP INTERPRETATION
============================

Physical Block 1:
    No preceding experimental gap.

Physical Block 2:
    Associated with first preceding gap.

Physical Block 3:
    Associated with second preceding gap.

Physical Block 4:
    Associated with third preceding gap.

This definition should be reviewed before final inferential analysis.

STATISTICS
==========

No formal ANOVA or mixed model is performed by this script.

The physical-block observations are repeated across processing methods,
and observations are nested within rows and fields.

The appropriate inferential model should therefore be selected only after
reviewing this combined dataset.
"""


with open(
    os.path.join(
        OUTPUT_DIR,
        "README_combined_analysis.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(
        readme_text
    )


# =============================================================================
# PRINT FINAL SUMMARY
# =============================================================================

print(
    "\n============================================================"
)
print(
    "COMBINED ANALYSIS COMPLETE"
)
print(
    "============================================================"
)

print(
    f"\nOutput directory:\n{OUTPUT_DIR}"
)

print(
    "\nTotal physical-block processing records:"
)

print(
    f"{len(master):,}"
)

print(
    "\nUnique experimental physical blocks:"
)

print(
    f"{master['Physical_Block_ID'].nunique():,}"
)

print(
    "\nFields:"
)

for field in sorted(
    master["Field"].unique()
):

    print(
        f"  - {field}"
    )

print(
    "\nProcessing methods:"
)

for method in (
    pooled_method_metrics
    .sort_values(
        "Method_Order"
    )["Method"]
):

    print(
        f"  - {method}"
    )

print(
    "\nTarget speeds detected:"
)

speeds = sorted(
    master[
        "Target_Speed_mph"
    ]
    .dropna()
    .unique()
)

print(
    speeds
)

print(
    "\nPreceding gap lengths detected:"
)

gaps = sorted(
    master[
        "Preceding_Gap_ft"
    ]
    .dropna()
    .unique()
)

print(
    gaps
)

print(
    "\n============================================================"
)
print(
    "POOLED PROCESSING-METHOD METRICS"
)
print(
    "============================================================"
)

print(
    pooled_method_metrics.to_string(
        index=False
    )
)

print(
    "\n============================================================"
)
print(
    "NEXT STEP"
)
print(
    "============================================================"
)

print(
    "Review the Combined Analysis folder and send it with the "
    "original field-result folders."
)

print(
    "The most important files for the next analysis are:"
)

print(
    "  01_master_physical_block_dataset.csv"
)

print(
    "  03_overall_metrics_by_field_and_method.csv"
)

print(
    "  04_pooled_metrics_by_method.csv"
)

print(
    "  05_metrics_by_method_and_speed.csv"
)

print(
    "  07_metrics_by_method_and_gap.csv"
)

print(
    "  09_metrics_by_method_speed_and_gap.csv"
)

print(
    "  11_paired_block_errors_wide.csv"
)

print(
    "  12_improvement_vs_raw_no_reassignment.csv"
)