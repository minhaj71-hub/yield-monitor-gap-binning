"""
Compare plot-combine yield with raw geometric/no-reassignment yield-monitor yield
at the PHYSICAL-BLOCK level for one field.

INPUTS
------
1. Plot-combine Excel file:
       Plot Combine.xlsx

   Required columns:
       Row
       Range
       Bu/ac

2. Yield-monitor physical-block summary:
       physical_block_total_grain_and_yield.csv

   Required columns:
       Row
       Physical_Block
       Estimated_Block_Yield_bu_ac

PLOT-COMBINE AGGREGATION
------------------------
The plot-combine file contains yield for individual ranges. Consecutive ranges
between physical gaps are combined using an area-weighted yield:

    Physical-block yield =
        sum(Range yield * Range area) / sum(Range area)

Because all ranges in one row have the same harvested width, width cancels:

    Physical-block yield =
        sum(Range yield * Range length) / sum(Range length)

For the current layout:

    Physical Block 1 = Ranges 1-3
    Physical Block 2 = Ranges 4-6
    Physical Block 3 = Ranges 7-9

VALIDATION OUTPUTS
------------------
- Plot-combine physical-block yield table
- Merged comparison table
- Overall error metrics
- Row-level error metrics
- Physical-block-level error metrics
- Scatter plot with 1:1 line and regression line
- Plot-by-plot comparison figure
- Error-by-plot figure
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# USER SETTINGS — CHECK THESE FOR EACH FIELD
# =============================================================================

WORKDIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

PLOT_COMBINE_FILE = os.path.join(
    WORKDIR,
    "Plot Combine.csv"
)


YIELD_MONITOR_FILE = os.path.join(
    WORKDIR,
    "Python code",
    "raw_no_binning",
    "Outputs",
    "Block total grain and yield",
    "physical_block_total_grain_and_yield.csv"
)

OUTPUT_DIR = os.path.join(
    WORKDIR,
    "Python code",
    "raw_no_binning",
    "Outputs",
    "Plot combine vs yield monitor"
)

# Individual range lengths, in range order.
RANGE_LENGTHS_FT = [50]*12

# Gaps divide individual ranges into physical blocks.
GAP_AFTER_FT = {
    3: 25,
    6: 40,
    9: 80
}

# Intended combine travel speed for each row
TARGET_SPEED_BY_ROW = {
    1: 2.0,
    2: 4.0,
    3: 3.0,
    4: 4.0,
    5: 3.0,
    6: 4.0,
    7: 2.0,
    8: 3.0,
    9: 4.0,
    10: 2.0,
    11: 2.0
}

# Excel column names. The script strips leading/trailing spaces automatically.
PLOT_ROW_COLUMN = "Row"
PLOT_RANGE_COLUMN = "Range"
PLOT_YIELD_COLUMN = "Bu/ac"

# Yield-monitor columns
YM_ROW_COLUMN = "Row"
YM_BLOCK_COLUMN = "Physical_Block"
YM_YIELD_COLUMN = "Estimated_Block_Yield_bu_ac"

# If the row numbering is reversed between the two datasets, set this True.
# Example with 8 rows: plot-combine Row 1 becomes Row 8, Row 2 becomes Row 7.
REVERSE_PLOT_COMBINE_ROW_ORDER = False

# Only needed if row numbers require a custom remapping.
# Leave empty when both datasets already use the same row IDs.
CUSTOM_ROW_MAP = {
    # Example:
    # 1: 8,
    # 2: 7,
}

SAVE_FIGURES = True
FIGURE_DPI = 300



# =============================================================================
# HELPERS
# =============================================================================

def clean_column_names(df):
    """Strip spaces and normalize column labels."""
    out = df.copy()
    out.columns = out.columns.astype(str).str.strip()
    return out


def assign_physical_block(range_id, gap_after_ranges):
    """Assign a physical block from the individual range number."""
    return 1 + sum(
        int(range_id) > int(gap_range)
        for gap_range in gap_after_ranges
    )


def build_range_layout(range_lengths_ft, gap_after_ft):
    """Create range-to-physical-block mapping and physical-block lengths."""
    range_table = pd.DataFrame({
        "Range": np.arange(1, len(range_lengths_ft) + 1),
        "Range_Length_ft": np.asarray(range_lengths_ft, dtype=float)
    })

    gap_after_ranges = sorted(int(k) for k in gap_after_ft.keys())

    range_table["Physical_Block"] = range_table["Range"].apply(
        lambda value: assign_physical_block(
            value,
            gap_after_ranges
        )
    )

    layout = (
        range_table
        .groupby("Physical_Block", as_index=False)
        .agg(
            First_Range=("Range", "min"),
            Last_Range=("Range", "max"),
            Number_of_Ranges=("Range", "count"),
            Physical_Block_Length_ft=("Range_Length_ft", "sum")
        )
    )

    layout["Ranges_In_Block"] = layout.apply(
        lambda row: (
            f"R{int(row['First_Range'])}"
            if row["First_Range"] == row["Last_Range"]
            else f"R{int(row['First_Range'])}-R{int(row['Last_Range'])}"
        ),
        axis=1
    )

    return range_table, layout


def calculate_metrics(reference, prediction):
    """
    Calculate validation metrics where:
        reference  = plot-combine yield
        prediction = yield-monitor yield
    """
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    valid = np.isfinite(reference) & np.isfinite(prediction)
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
            "R2": np.nan,
            "Regression_Slope": np.nan,
            "Regression_Intercept": np.nan
        }

    error = prediction - reference

    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    bias = float(np.mean(error))

    nonzero = reference != 0
    mape = (
        float(np.mean(np.abs(error[nonzero] / reference[nonzero])) * 100)
        if nonzero.any()
        else np.nan
    )

    if n >= 2 and np.std(reference) > 0 and np.std(prediction) > 0:
        correlation = np.corrcoef(reference, prediction)[0, 1]
        r2 = float(correlation ** 2)
        slope, intercept = np.polyfit(reference, prediction, 1)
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
        "R2": r2,
        "Regression_Slope": slope,
        "Regression_Intercept": intercept
    }


# =============================================================================
# PLOT-COMBINE PREPARATION
# =============================================================================

def prepare_plot_combine(range_table):
    """Convert range-level plot-combine yield to physical-block yield."""
    plot = pd.read_csv(
        PLOT_COMBINE_FILE
    )

    plot = clean_column_names(plot)

    required = [
        PLOT_ROW_COLUMN,
        PLOT_RANGE_COLUMN,
        PLOT_YIELD_COLUMN
    ]

    missing = [column for column in required if column not in plot.columns]

    if missing:
        raise ValueError(
            f"Plot-combine file is missing columns: {missing}\n"
            f"Available columns: {list(plot.columns)}"
        )

    plot = plot.rename(columns={
        PLOT_ROW_COLUMN: "Row",
        PLOT_RANGE_COLUMN: "Range",
        PLOT_YIELD_COLUMN: "Plot_Combine_Range_Yield_bu_ac"
    })

    for column in [
        "Row",
        "Range",
        "Plot_Combine_Range_Yield_bu_ac"
    ]:
        plot[column] = pd.to_numeric(
            plot[column],
            errors="coerce"
        )

    plot = plot.dropna(
        subset=[
            "Row",
            "Range",
            "Plot_Combine_Range_Yield_bu_ac"
        ]
    ).copy()

    plot["Row"] = plot["Row"].astype(int)
    plot["Range"] = plot["Range"].astype(int)

    # Optional row correction
    if CUSTOM_ROW_MAP:
        plot["Row"] = plot["Row"].map(
            lambda value: CUSTOM_ROW_MAP.get(value, value)
        )
    elif REVERSE_PLOT_COMBINE_ROW_ORDER:
        maximum_row = int(plot["Row"].max())
        plot["Row"] = maximum_row + 1 - plot["Row"]

    plot = plot.merge(
        range_table,
        on="Range",
        how="left",
        validate="many_to_one"
    )

    missing_layout = plot["Physical_Block"].isna()

    if missing_layout.any():
        bad_ranges = sorted(
            plot.loc[missing_layout, "Range"].unique().tolist()
        )
        raise ValueError(
            "The plot-combine file contains ranges not represented in "
            f"RANGE_LENGTHS_FT: {bad_ranges}"
        )

    # Range yield × range length is proportional to range bushels because
    # header width is constant and therefore cancels in the final weighted mean.
    plot["Yield_x_Length"] = (
        plot["Plot_Combine_Range_Yield_bu_ac"]
        * plot["Range_Length_ft"]
    )

    # Preserve each range-level record as an output for verification.
    plot_range_output = plot[
        [
            "Row",
            "Range",
            "Physical_Block",
            "Range_Length_ft",
            "Plot_Combine_Range_Yield_bu_ac",
            "Yield_x_Length"
        ]
    ].copy()

    plot_block = (
        plot
        .groupby(["Row", "Physical_Block"], as_index=False)
        .agg(
            Plot_Combine_Number_of_Ranges=("Range", "count"),
            Plot_Combine_Total_Length_ft=("Range_Length_ft", "sum"),
            Plot_Combine_Yield_x_Length_Sum=("Yield_x_Length", "sum"),
            Plot_Combine_Min_Range_Yield_bu_ac=(
                "Plot_Combine_Range_Yield_bu_ac",
                "min"
            ),
            Plot_Combine_Max_Range_Yield_bu_ac=(
                "Plot_Combine_Range_Yield_bu_ac",
                "max"
            ),
            Plot_Combine_Mean_Range_Yield_bu_ac=(
                "Plot_Combine_Range_Yield_bu_ac",
                "mean"
            )
        )
    )

    plot_block["Plot_Combine_Physical_Block_Yield_bu_ac"] = (
        plot_block["Plot_Combine_Yield_x_Length_Sum"]
        / plot_block["Plot_Combine_Total_Length_ft"]
    )

    return plot_range_output, plot_block


# =============================================================================
# YIELD-MONITOR PREPARATION
# =============================================================================

def prepare_yield_monitor():
    """Read the reconstructed physical-block yield-monitor output."""
    ym = pd.read_csv(YIELD_MONITOR_FILE)
    ym = clean_column_names(ym)

    required = [
        YM_ROW_COLUMN,
        YM_BLOCK_COLUMN,
        YM_YIELD_COLUMN
    ]

    missing = [column for column in required if column not in ym.columns]

    if missing:
        raise ValueError(
            f"Yield-monitor file is missing columns: {missing}\n"
            f"Available columns: {list(ym.columns)}"
        )

    ym = ym.rename(columns={
        YM_ROW_COLUMN: "Row",
        YM_BLOCK_COLUMN: "Physical_Block",
        YM_YIELD_COLUMN: "Yield_Monitor_Physical_Block_Yield_bu_ac"
    })

    for column in [
        "Row",
        "Physical_Block",
        "Yield_Monitor_Physical_Block_Yield_bu_ac"
    ]:
        ym[column] = pd.to_numeric(
            ym[column],
            errors="coerce"
        )

    ym = ym.dropna(
        subset=[
            "Row",
            "Physical_Block",
            "Yield_Monitor_Physical_Block_Yield_bu_ac"
        ]
    ).copy()

    ym["Row"] = ym["Row"].astype(int)
    ym["Physical_Block"] = ym["Physical_Block"].astype(int)

    # Keep useful diagnostic columns when they exist.
    optional_columns = [
        "Ranges_In_Block",
        "Known_Block_Length_ft",
        "Known_Block_Area_ft2",
        "Known_Block_Area_acres",
        "Number_of_Yield_Points",
        "Total_Grain_lb",
        "Total_Grain_bushels",
        "Geometric_Block_Point_Count",
        "Excluded_Gap_or_Outside_Point_Count",
        "Reassigned_Point_Count"
    ]

    keep = [
        "Row",
        "Physical_Block",
        "Yield_Monitor_Physical_Block_Yield_bu_ac"
    ] + [
        column for column in optional_columns
        if column in ym.columns
    ]

    return ym[keep].copy()


# =============================================================================
# COMPARISON AND METRICS
# =============================================================================

def create_comparison(plot_block, yield_monitor, physical_layout):
    comparison = plot_block.merge(
        yield_monitor,
        on=["Row", "Physical_Block"],
        how="outer",
        indicator=True
    )

    comparison = comparison.merge(
        physical_layout[
            [
                "Physical_Block",
                "Ranges_In_Block",
                "Physical_Block_Length_ft"
            ]
        ],
        on="Physical_Block",
        how="left",
        suffixes=("", "_Layout")
    )

    # Prefer the layout label if the yield-monitor file did not supply one.
    if "Ranges_In_Block_Layout" in comparison.columns:
        if "Ranges_In_Block" not in comparison.columns:
            comparison["Ranges_In_Block"] = comparison[
                "Ranges_In_Block_Layout"
            ]
        else:
            comparison["Ranges_In_Block"] = comparison[
                "Ranges_In_Block"
            ].fillna(
                comparison["Ranges_In_Block_Layout"]
            )

    comparison["Difference_YM_minus_Plot_bu_ac"] = (
        comparison["Yield_Monitor_Physical_Block_Yield_bu_ac"]
        - comparison["Plot_Combine_Physical_Block_Yield_bu_ac"]
    )

    comparison["Absolute_Error_bu_ac"] = (
        comparison["Difference_YM_minus_Plot_bu_ac"].abs()
    )

    comparison["Percent_Error"] = np.where(
        comparison["Plot_Combine_Physical_Block_Yield_bu_ac"] != 0,
        100
        * comparison["Difference_YM_minus_Plot_bu_ac"]
        / comparison["Plot_Combine_Physical_Block_Yield_bu_ac"],
        np.nan
    )

    comparison["Absolute_Percent_Error"] = (
        comparison["Percent_Error"].abs()
    )

    comparison["Plot_ID"] = (
        "Row "
        + comparison["Row"].astype("Int64").astype(str)
        + " | Block "
        + comparison["Physical_Block"].astype("Int64").astype(str)
    )

    comparison = comparison.sort_values(
        ["Row", "Physical_Block"]
    ).reset_index(drop=True)

    return comparison


def create_group_metrics(comparison, group_column):
    rows = []

    complete = comparison[
        comparison["_merge"] == "both"
    ].copy()

    for group_value, group in complete.groupby(group_column):
        metrics = calculate_metrics(
            group["Plot_Combine_Physical_Block_Yield_bu_ac"],
            group["Yield_Monitor_Physical_Block_Yield_bu_ac"]
        )

        metrics[group_column] = group_value
        rows.append(metrics)

    if not rows:
        return pd.DataFrame()

    columns = [group_column] + [
        "N",
        "RMSE_bu_ac",
        "MAE_bu_ac",
        "Bias_bu_ac",
        "MAPE_percent",
        "R2",
        "Regression_Slope",
        "Regression_Intercept"
    ]

    return pd.DataFrame(rows)[columns]

def create_multi_group_metrics(comparison, group_columns):
    """
    Calculate validation metrics for combinations of grouping variables.

    Example:
        group_columns = ["Target_Speed_mph", "Physical_Block"]
    """
    rows = []

    complete = comparison[
        comparison["_merge"] == "both"
    ].copy()

    for group_values, group in complete.groupby(group_columns):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        metrics = calculate_metrics(
            group["Plot_Combine_Physical_Block_Yield_bu_ac"],
            group["Yield_Monitor_Physical_Block_Yield_bu_ac"]
        )

        for column, value in zip(group_columns, group_values):
            metrics[column] = value

        rows.append(metrics)

    if not rows:
        return pd.DataFrame()

    columns = group_columns + [
        "N",
        "RMSE_bu_ac",
        "MAE_bu_ac",
        "Bias_bu_ac",
        "MAPE_percent",
        "R2",
        "Regression_Slope",
        "Regression_Intercept"
    ]

    return pd.DataFrame(rows)[columns]

# =============================================================================
# FIGURES
# =============================================================================

def save_scatter_plot(comparison, metrics):
    complete = comparison[
        comparison["_merge"] == "both"
    ].dropna(
        subset=[
            "Plot_Combine_Physical_Block_Yield_bu_ac",
            "Yield_Monitor_Physical_Block_Yield_bu_ac"
        ]
    )

    if complete.empty:
        return

    x = complete["Plot_Combine_Physical_Block_Yield_bu_ac"].to_numpy()
    y = complete["Yield_Monitor_Physical_Block_Yield_bu_ac"].to_numpy()

    minimum = float(min(x.min(), y.min()))
    maximum = float(max(x.max(), y.max()))
    padding = max((maximum - minimum) * 0.08, 1.0)
    lower = minimum - padding
    upper = maximum + padding

    fig, ax = plt.subplots(figsize=(7.5, 7))

    ax.scatter(
        x,
        y,
        s=55,
        alpha=0.8
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=1.5,
        label="1:1 line"
    )

    slope = metrics.get("Regression_Slope", np.nan)
    intercept = metrics.get("Regression_Intercept", np.nan)

    if np.isfinite(slope) and np.isfinite(intercept):
        regression_x = np.array([lower, upper])
        regression_y = slope * regression_x + intercept

        ax.plot(
            regression_x,
            regression_y,
            linewidth=1.5,
            label="Regression"
        )

    annotation = (
        f"N = {metrics['N']}\n"
        f"R² = {metrics['R2']:.3f}\n"
        f"RMSE = {metrics['RMSE_bu_ac']:.2f} bu/ac\n"
        f"MAE = {metrics['MAE_bu_ac']:.2f} bu/ac\n"
        f"Bias = {metrics['Bias_bu_ac']:.2f} bu/ac"
    )

    ax.text(
        0.04,
        0.96,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.85
        }
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Plot combine yield (bu/acre)")
    ax.set_ylabel("Yield monitor yield (bu/acre)")
    ax.set_title("Plot Combine vs Yield Monitor — Raw Geometric / No Reassignment")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "plot_combine_vs_yield_monitor_scatter.png"
        ),
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close()


def save_plot_comparison_figure(comparison):
    complete = comparison[
        comparison["_merge"] == "both"
    ].copy()

    if complete.empty:
        return

    complete = complete.sort_values(
        ["Row", "Physical_Block"]
    ).reset_index(drop=True)

    x = np.arange(len(complete))

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        x,
        complete["Plot_Combine_Physical_Block_Yield_bu_ac"],
        marker="o",
        linewidth=1.5,
        label="Plot combine"
    )

    ax.plot(
        x,
        complete["Yield_Monitor_Physical_Block_Yield_bu_ac"],
        marker="s",
        linewidth=1.5,
        label="Yield monitor"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        complete["Plot_ID"],
        rotation=90
    )

    ax.set_xlabel("Experimental plot")
    ax.set_ylabel("Yield (bu/acre)")
    ax.set_title("Physical-Block Yield Comparison — Raw Geometric / No Reassignment")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "physical_block_yield_comparison.png"
        ),
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close()
    
def save_yield_moisture_velocity_figure(
    comparison,
    diagnostic_summary
):
    """
    Create a three-panel physical-block figure:

        A. Plot-combine vs yield-monitor yield
        B. Plot-combine moisture
        C. Actual and target combine travel speed

    All panels use the same Row × Physical Block order.
    """

    complete = comparison[
        comparison["_merge"] == "both"
    ].copy()

    if complete.empty:
        return

    complete = complete.sort_values(
        ["Row", "Physical_Block"]
    ).reset_index(drop=True)

    # ---------------------------------------------------------------------
    # Bring physical-block moisture and travel speed into comparison table
    # ---------------------------------------------------------------------
    diagnostic_plot_data = diagnostic_summary[
        [
            "Row",
            "Physical_Block",
            "Mean_Moisture_percent",
            "Mean_Travel_Speed_mph"
        ]
    ].copy()
    
    complete = complete.merge(
        diagnostic_plot_data,
        on=["Row", "Physical_Block"],
        how="left"
    )
    
    x = np.arange(len(complete))

    # =====================================================================
    # CREATE FIGURE
    # =====================================================================
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(18, 12),
        sharex=True,
        gridspec_kw={
            "height_ratios": [1, 1, 1]
        }
    )

    # =====================================================================
    # PANEL A — YIELD
    # =====================================================================
    ax = axes[0]

    ax.plot(
        x,
        complete["Plot_Combine_Physical_Block_Yield_bu_ac"],
        marker="o",
        linewidth=1.5,
        label="Plot combine"
    )

    ax.plot(
        x,
        complete["Yield_Monitor_Physical_Block_Yield_bu_ac"],
        marker="s",
        linewidth=1.5,
        label="Yield monitor"
    )

    ax.set_ylabel("Yield (bu/acre)")
    ax.set_title("(A) Physical-Block Yield")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # =====================================================================
    # PANEL B — MOISTURE
    # =====================================================================
    ax = axes[1]

    ax.plot(
        x,
        complete["Mean_Moisture_percent"],
        marker="o",
        linewidth=1.5
    )

    ax.set_ylabel("Moisture (%)")
    ax.set_title("(B) Grain Moisture")
    ax.grid(True, alpha=0.3)

    # =====================================================================
    # PANEL C — VELOCITY
    # =====================================================================
    ax = axes[2]

    ax.plot(
        x,
        complete["Mean_Travel_Speed_mph"],
        marker="o",
        linewidth=1.5,
        label="Actual mean speed"
    )

    # Target treatment speed
    ax.plot(
        x,
        complete["Target_Speed_mph"],
        linestyle="--",
        linewidth=1.5,
        label="Target speed"
    )

    ax.set_ylabel("Speed (mph)")
    ax.set_title("(C) Combine Travel Speed")
    ax.set_xlabel("Experimental plot")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # =====================================================================
    # SHARED X AXIS
    # =====================================================================
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(
        complete["Plot_ID"],
        rotation=90
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "physical_block_yield_moisture_velocity.png"
        ),
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close()


def save_error_figure(comparison):
    complete = comparison[
        comparison["_merge"] == "both"
    ].copy()

    if complete.empty:
        return

    complete = complete.sort_values(
        ["Row", "Physical_Block"]
    ).reset_index(drop=True)

    x = np.arange(len(complete))

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.bar(
        x,
        complete["Difference_YM_minus_Plot_bu_ac"]
    )

    ax.axhline(
        0,
        linewidth=1.2
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        complete["Plot_ID"],
        rotation=90
    )

    ax.set_xlabel("Experimental plot")
    ax.set_ylabel("Yield monitor − plot combine (bu/acre)")
    ax.set_title("Physical-Block Yield Error — Raw Geometric / No Reassignment")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "physical_block_yield_error.png"
        ),
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close()


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(PLOT_COMBINE_FILE):
        raise FileNotFoundError(
            f"\nPlot-combine file not found:\n{PLOT_COMBINE_FILE}"
        )

    if not os.path.exists(YIELD_MONITOR_FILE):
        raise FileNotFoundError(
            f"\nYield-monitor file not found:\n{YIELD_MONITOR_FILE}"
        )

    range_table, physical_layout = build_range_layout(
        RANGE_LENGTHS_FT,
        GAP_AFTER_FT
    )
    
    EXPECTED_PHYSICAL_BLOCKS = 4

    if len(physical_layout) != EXPECTED_PHYSICAL_BLOCKS:
        raise ValueError(
            f"Expected {EXPECTED_PHYSICAL_BLOCKS} physical blocks, "
            f"but the layout created {len(physical_layout)}."
        )

    plot_range, plot_block = prepare_plot_combine(
        range_table
    )

    yield_monitor = prepare_yield_monitor()

    comparison = create_comparison(
        plot_block=plot_block,
        yield_monitor=yield_monitor,
        physical_layout=physical_layout
    )
    
    # -------------------------------------------------------------------------
    # ADD INTENDED SPEED TREATMENT
    # -------------------------------------------------------------------------
    
    comparison["Target_Speed_mph"] = comparison["Row"].map(
        TARGET_SPEED_BY_ROW
    )
    
    missing_speed_rows = comparison.loc[
        comparison["Target_Speed_mph"].isna(),
        "Row"
    ].dropna().unique()
    
    if len(missing_speed_rows) > 0:
        print(
            "\nWARNING: No target speed was assigned for row(s): "
            f"{sorted(missing_speed_rows.tolist())}"
        )
        
    # =========================================================================
    # PHYSICAL-BLOCK DIAGNOSTIC SUMMARY
    # =========================================================================
    
    # Point-level output produced by the block grain/yield script
    POINT_LEVEL_GRAIN_FILE = os.path.join(
        WORKDIR,
        "Python code",
        "raw_no_binning",
        "Outputs",
        "Block total grain and yield",
        "point_level_grain_calculation.csv"
    )
    
    if not os.path.exists(POINT_LEVEL_GRAIN_FILE):
        raise FileNotFoundError(
            "\nPoint-level grain calculation file not found:\n"
            f"{POINT_LEVEL_GRAIN_FILE}\n\n"
            "Make sure SAVE_POINT_LEVEL_OUTPUT = True in the block total "
            "grain and yield script, and rerun that script."
        )
    
    point_level = pd.read_csv(POINT_LEVEL_GRAIN_FILE)
    point_level = clean_column_names(point_level)
    
    # -------------------------------------------------------------------------
    # Detect yield-monitor moisture column
    # -------------------------------------------------------------------------
    
    moisture_candidates = [
        "Moisture",
        "raw_Moisture",
        "Moisture (%)"
    ]
    
    moisture_column = next(
        (
            column
            for column in moisture_candidates
            if column in point_level.columns
        ),
        None
    )
    
    if moisture_column is not None:
        point_level["Diagnostic_Moisture_percent"] = pd.to_numeric(
            point_level[moisture_column],
            errors="coerce"
        )
    
        print(
            f"\nYield-monitor moisture column used: {moisture_column}"
        )
    
    else:
        point_level["Diagnostic_Moisture_percent"] = np.nan
    
        print(
            "\nWARNING: No yield-monitor moisture column was found."
        )
    
    # -------------------------------------------------------------------------
    # Check required point-level columns
    # -------------------------------------------------------------------------
    required_point_columns = [
        "Row",
        "Physical_Block",
        "Grain_Flow",
        "Logging_Interval"
    ]
    
    missing_point_columns = [
        column
        for column in required_point_columns
        if column not in point_level.columns
    ]
    
    if missing_point_columns:
        raise ValueError(
            "Point-level grain file is missing required columns: "
            f"{missing_point_columns}\n"
            f"Available columns: {list(point_level.columns)}"
        )
    
    # Point_Grain_bushels should normally already exist.
    # Recalculate it only if it is absent.
    if "Point_Grain_bushels" not in point_level.columns:
        if "Point_Grain_lb" in point_level.columns:
            point_level["Point_Grain_bushels"] = (
                pd.to_numeric(
                    point_level["Point_Grain_lb"],
                    errors="coerce"
                )
                / 60.0
            )
        else:
            point_level["Point_Grain_bushels"] = (
                pd.to_numeric(
                    point_level["Grain_Flow"],
                    errors="coerce"
                )
                * pd.to_numeric(
                    point_level["Logging_Interval"],
                    errors="coerce"
                )
                / 60.0
            )
    
    # -------------------------------------------------------------------------
    # Detect the travel-speed column
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # Detect or calculate travel speed
    # -------------------------------------------------------------------------
    
    speed_candidates = [
        "Speed",
        "Velocity",
        "Travel_Speed",
        "raw_Speed",
        "raw_Velocity"
    ]
    
    speed_column = next(
        (
            column
            for column in speed_candidates
            if column in point_level.columns
        ),
        None
    )
    
    if speed_column is not None:
        point_level["Diagnostic_Travel_Speed_mph"] = pd.to_numeric(
            point_level[speed_column],
            errors="coerce"
        )
    
        print(
            f"\nExisting travel-speed column used: {speed_column}"
        )
    
    elif (
        "Distance" in point_level.columns
        and "Logging_Interval" in point_level.columns
    ):
        distance_ft = pd.to_numeric(
            point_level["Distance"],
            errors="coerce"
        )
    
        interval_s = pd.to_numeric(
            point_level["Logging_Interval"],
            errors="coerce"
        )
    
        # feet/second × 0.681818 = miles/hour
        point_level["Diagnostic_Travel_Speed_mph"] = np.where(
            interval_s > 0,
            (distance_ft / interval_s) * 0.0568181818,
            np.nan
        )
    
        print(
            "\nTravel speed calculated from Distance and Logging_Interval."
        )
        print(
            "Assumption: Distance is in feet and Logging_Interval "
            "is in seconds."
        )
    
    else:
        point_level["Diagnostic_Travel_Speed_mph"] = np.nan
    
        print(
            "\nWARNING: Travel speed could not be found or calculated."
        )
    
    speed_column = "Diagnostic_Travel_Speed_mph"
    
    # -------------------------------------------------------------------------
    # Convert diagnostic columns to numeric
    # -------------------------------------------------------------------------
    numeric_point_columns = [
        "Row",
        "Physical_Block",
        "Point_Grain_bushels",
        "Grain_Flow",
        "Logging_Interval",
        speed_column,
        "Diagnostic_Moisture_percent"
    ]
    
    for column in numeric_point_columns:
        point_level[column] = pd.to_numeric(
            point_level[column],
            errors="coerce"
        )
    
    point_level = point_level.dropna(
        subset=[
            "Row",
            "Physical_Block",
            "Point_Grain_bushels",
            "Grain_Flow",
            "Logging_Interval"
        ]
    ).copy()
    
    point_level["Row"] = point_level["Row"].astype(int)
    point_level["Physical_Block"] = (
        point_level["Physical_Block"].astype(int)
    )
    
    # -------------------------------------------------------------------------
    # No-reassignment verification
    # -------------------------------------------------------------------------
    if "Was_Reassigned" in point_level.columns:
        point_level["Was_Reassigned"] = (
            point_level["Was_Reassigned"]
            .fillna(False)
            .astype(bool)
        )
    else:
        point_level["Was_Reassigned"] = False

    if point_level["Was_Reassigned"].any():
        raise ValueError(
            "No-reassignment dataset contains point(s) flagged as reassigned. "
            "Check the upstream scripts before continuing."
        )
    
    # -------------------------------------------------------------------------
    # Summarize point-level diagnostics by Row × Physical Block
    # -------------------------------------------------------------------------
    point_diagnostic = (
        point_level
        .groupby(
            ["Row", "Physical_Block"],
            as_index=False
        )
        .agg(
            Diagnostic_Total_Grain_bushels=(
                "Point_Grain_bushels",
                "sum"
            ),
            Number_of_Yield_Points=(
                "Point_Grain_bushels",
                "count"
            ),
            Number_of_Reassigned_Points=(
                "Was_Reassigned",
                "sum"
            ),
            Mean_Logging_Interval=(
                "Logging_Interval",
                "mean"
            ),
            Mean_Travel_Speed_mph=(
                speed_column,
                "mean"
            ),
            Mean_Grain_Flow=(
                "Grain_Flow",
                "mean"
            ),
            Minimum_Grain_Flow=(
                "Grain_Flow",
                "min"
            ),
            Maximum_Grain_Flow=(
                "Grain_Flow",
                "max"
            ),
            Mean_Moisture_percent=(
                "Diagnostic_Moisture_percent",
                "mean"
            )
        )
    )
    
    point_diagnostic["Number_of_Reassigned_Points"] = (
        point_diagnostic["Number_of_Reassigned_Points"]
        .astype(int)
    )
    
    # -------------------------------------------------------------------------
    # Merge diagnostics with the existing comparison table
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # Avoid duplicate diagnostic columns before merging
    # -------------------------------------------------------------------------
    
    duplicate_columns = [
        "Number_of_Yield_Points",
        "Total_Grain_bushels"
    ]
    
    comparison_for_diagnostic = comparison.drop(
        columns=[
            column
            for column in duplicate_columns
            if column in comparison.columns
        ],
        errors="ignore"
    ).copy()
    
    diagnostic_summary = comparison_for_diagnostic.merge(
        point_diagnostic,
        on=["Row", "Physical_Block"],
        how="left"
    )
    
    # Add the original block-level total grain back under a clear name
    if "Total_Grain_bushels" in comparison.columns:
        block_total_grain = comparison[
            [
                "Row",
                "Physical_Block",
                "Total_Grain_bushels"
            ]
        ].copy()
    
        block_total_grain = block_total_grain.rename(
            columns={
                "Total_Grain_bushels":
                    "Block_Summary_Total_Grain_bushels"
            }
        )
    
        diagnostic_summary = diagnostic_summary.merge(
            block_total_grain,
            on=["Row", "Physical_Block"],
            how="left"
        )
    
    # Use the known physical block area from the yield-monitor calculation.
    if "Known_Block_Area_acres" in diagnostic_summary.columns:
        diagnostic_summary["Total_Harvested_Area_acres"] = (
            diagnostic_summary["Known_Block_Area_acres"]
        )
    else:
        diagnostic_summary["Total_Harvested_Area_acres"] = np.nan
    
        print(
            "\nWARNING: Known_Block_Area_acres was not found in the "
            "yield-monitor summary."
        )
    
    # Prefer the total grain already reported in the block-level file.
    # Use the recalculated diagnostic total as a fallback.
    if "Block_Summary_Total_Grain_bushels" in diagnostic_summary.columns:
        diagnostic_summary["Total_Grain_bushels_Final"] = (
            diagnostic_summary[
                "Block_Summary_Total_Grain_bushels"
            ].fillna(
                diagnostic_summary[
                    "Diagnostic_Total_Grain_bushels"
                ]
            )
        )
    else:
        diagnostic_summary["Total_Grain_bushels_Final"] = (
            diagnostic_summary[
                "Diagnostic_Total_Grain_bushels"
            ]
        )
    
    # -------------------------------------------------------------------------
    # Additional diagnostic variables
    # -------------------------------------------------------------------------
    diagnostic_summary["Bushels_per_Yield_Point"] = (
        diagnostic_summary["Total_Grain_bushels_Final"]
        / diagnostic_summary["Number_of_Yield_Points"]
    )
    
    diagnostic_summary["Reassigned_Point_Percentage"] = np.where(
        diagnostic_summary["Number_of_Yield_Points"] > 0,
        100
        * diagnostic_summary["Number_of_Reassigned_Points"]
        / diagnostic_summary["Number_of_Yield_Points"],
        np.nan
    )
    
    diagnostic_summary["Absolute_Percent_Error"] = (
        diagnostic_summary["Percent_Error"].abs()
    )
    
    # -------------------------------------------------------------------------
    # Select and order final diagnostic columns
    # -------------------------------------------------------------------------
    requested_diagnostic_columns = [
        "Row",
        "Physical_Block",
        "Target_Speed_mph",
        "Ranges_In_Block",
        "Physical_Block_Length_ft",
    
        "Plot_Combine_Physical_Block_Yield_bu_ac",
        "Yield_Monitor_Physical_Block_Yield_bu_ac",
    
        "Difference_YM_minus_Plot_bu_ac",
        "Absolute_Error_bu_ac",
        "Percent_Error",
        "Absolute_Percent_Error",
    
        "Total_Grain_bushels_Final",
        "Total_Harvested_Area_acres",
    
        "Number_of_Yield_Points",
        "Number_of_Reassigned_Points",
        "Reassigned_Point_Percentage",
    
        "Mean_Logging_Interval",
        "Mean_Travel_Speed_mph",
        "Mean_Grain_Flow",
        "Minimum_Grain_Flow",
        "Maximum_Grain_Flow",
    
        "Bushels_per_Yield_Point",
        "Mean_Moisture_percent"
    ]
    
    available_diagnostic_columns = [
        column
        for column in requested_diagnostic_columns
        if column in diagnostic_summary.columns
    ]
    
    diagnostic_summary = diagnostic_summary[
        available_diagnostic_columns
    ].copy()
    
    diagnostic_summary = diagnostic_summary.sort_values(
        ["Row", "Physical_Block"]
    ).reset_index(drop=True)
    
    # -------------------------------------------------------------------------
    # Round values for easier review
    # -------------------------------------------------------------------------
    rounding_rules = {
        "Physical_Block_Length_ft": 2,
    
        "Plot_Combine_Physical_Block_Yield_bu_ac": 3,
        "Yield_Monitor_Physical_Block_Yield_bu_ac": 3,
    
        "Difference_YM_minus_Plot_bu_ac": 3,
        "Absolute_Error_bu_ac": 3,
        "Percent_Error": 3,
        "Absolute_Percent_Error": 3,
    
        "Total_Grain_bushels_Final": 5,
        "Total_Harvested_Area_acres": 6,
    
        "Reassigned_Point_Percentage": 3,
    
        "Mean_Logging_Interval": 4,
        "Mean_Travel_Speed_mph": 4,
        "Target_Speed_mph": 1,
        "Mean_Grain_Flow": 4,
        "Minimum_Grain_Flow": 4,
        "Maximum_Grain_Flow": 4,
    
        "Bushels_per_Yield_Point": 6,
        "Mean_Moisture_percent": 3
    }
    
    diagnostic_summary = diagnostic_summary.round(
        {
            column: decimals
            for column, decimals in rounding_rules.items()
            if column in diagnostic_summary.columns
        }
    )
    
    # -------------------------------------------------------------------------
    # Save diagnostic output
    # -------------------------------------------------------------------------
    diagnostic_output_file = os.path.join(
        OUTPUT_DIR,
        "physical_block_diagnostic_summary.csv"
    )
    
    diagnostic_summary.to_csv(
        diagnostic_output_file,
        index=False
    )
    
    print("\n============================================================")
    print("PHYSICAL-BLOCK DIAGNOSTIC SUMMARY")
    print("============================================================")
    print(diagnostic_summary.to_string(index=False))
    
    print(f"\nSaved diagnostic summary:\n{diagnostic_output_file}")

    complete = comparison[
        comparison["_merge"] == "both"
    ].copy()

    overall_metrics = calculate_metrics(
        complete["Plot_Combine_Physical_Block_Yield_bu_ac"],
        complete["Yield_Monitor_Physical_Block_Yield_bu_ac"]
    )

    overall_metrics_df = pd.DataFrame(
        [overall_metrics]
    )

    row_metrics = create_group_metrics(
        comparison,
        "Row"
    )

    block_metrics = create_group_metrics(
        comparison,
        "Physical_Block"
    )
    
    # -------------------------------------------------------------------------
    # VALIDATION METRICS BY TARGET SPEED
    # -------------------------------------------------------------------------
    
    speed_metrics = create_group_metrics(
        comparison,
        "Target_Speed_mph"
    )
    
    # -------------------------------------------------------------------------
    # VALIDATION METRICS BY TARGET SPEED × PHYSICAL BLOCK
    # -------------------------------------------------------------------------
    
    speed_block_metrics = create_multi_group_metrics(
        comparison,
        [
            "Target_Speed_mph",
            "Physical_Block"
        ]
    )

    # -------------------------------------------------------------------------
    # MATCHING DIAGNOSTICS
    # -------------------------------------------------------------------------
    unmatched_plot = comparison[
        comparison["_merge"] == "left_only"
    ][
        [
            "Row",
            "Physical_Block",
            "Plot_Combine_Physical_Block_Yield_bu_ac"
        ]
    ].copy()

    unmatched_yield_monitor = comparison[
        comparison["_merge"] == "right_only"
    ][
        [
            "Row",
            "Physical_Block",
            "Yield_Monitor_Physical_Block_Yield_bu_ac"
        ]
    ].copy()

    # -------------------------------------------------------------------------
    # SAVE TABLES
    # -------------------------------------------------------------------------
    range_table.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "range_to_physical_block_mapping.csv"
        ),
        index=False
    )

    physical_layout.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "physical_block_layout.csv"
        ),
        index=False
    )

    plot_range.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "plot_combine_range_level_prepared.csv"
        ),
        index=False
    )

    plot_block.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "plot_combine_physical_block_yield.csv"
        ),
        index=False
    )

    comparison.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "plot_combine_vs_yield_monitor_comparison.csv"
        ),
        index=False
    )

    overall_metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "overall_validation_metrics.csv"
        ),
        index=False
    )

    row_metrics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "validation_metrics_by_row.csv"
        ),
        index=False
    )

    block_metrics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "validation_metrics_by_physical_block.csv"
        ),
        index=False
    )
    
    speed_metrics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "validation_metrics_by_target_speed.csv"
        ),
        index=False
    )
    
    speed_block_metrics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "validation_metrics_by_target_speed_and_physical_block.csv"
        ),
        index=False
    )

    unmatched_plot.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "unmatched_plot_combine_blocks.csv"
        ),
        index=False
    )

    unmatched_yield_monitor.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "unmatched_yield_monitor_blocks.csv"
        ),
        index=False
    )

    # -------------------------------------------------------------------------
    # SAVE FIGURES
    # -------------------------------------------------------------------------
    if SAVE_FIGURES:
        save_scatter_plot(
            comparison,
            overall_metrics
        )

        save_plot_comparison_figure(
            comparison
        )
        
        save_yield_moisture_velocity_figure(
            comparison,
            diagnostic_summary
        )

        save_error_figure(
            comparison
        )

    # -------------------------------------------------------------------------
    # PRINT SUMMARY
    # -------------------------------------------------------------------------
    print("\n============================================================")
    print("PHYSICAL BLOCK LAYOUT")
    print("============================================================")
    print(physical_layout.to_string(index=False))

    print("\n============================================================")
    print("MATCHING SUMMARY")
    print("============================================================")
    print(f"Plot-combine physical blocks: {len(plot_block)}")
    print(f"Yield-monitor physical blocks: {len(yield_monitor)}")
    print(f"Matched physical blocks: {len(complete)}")
    print(f"Unmatched plot-combine blocks: {len(unmatched_plot)}")
    print(f"Unmatched yield-monitor blocks: {len(unmatched_yield_monitor)}")

    print("\n============================================================")
    print("OVERALL VALIDATION METRICS")
    print("============================================================")
    print(overall_metrics_df.to_string(index=False))
    
    print("\n============================================================")
    print("VALIDATION METRICS BY TARGET SPEED")
    print("============================================================")
    print(speed_metrics.to_string(index=False))
    
    print("\n============================================================")
    print("VALIDATION METRICS BY TARGET SPEED AND PHYSICAL BLOCK")
    print("============================================================")
    print(speed_block_metrics.to_string(index=False))

    print("\n============================================================")
    print("COMPARISON PREVIEW")
    print("============================================================")
    preview_columns = [
        "Row",
        "Physical_Block",
        "Target_Speed_mph",
        "Ranges_In_Block",
        "Plot_Combine_Physical_Block_Yield_bu_ac",
        "Yield_Monitor_Physical_Block_Yield_bu_ac",
        "Difference_YM_minus_Plot_bu_ac",
        "Absolute_Error_bu_ac",
        "Percent_Error"
    ]

    available_preview = [
        column for column in preview_columns
        if column in comparison.columns
    ]

    print(
        comparison[available_preview]
        .head(30)
        .to_string(index=False)
    )

    print(f"\nOutputs saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
