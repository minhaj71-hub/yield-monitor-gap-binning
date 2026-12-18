"""
GAP LENGTH × COMBINE SPEED INTERACTION FIGURE
=============================================

Purpose
-------
Create a manuscript-quality figure showing mean absolute yield error
across non-harvested gap lengths at the three target combine speeds.

Input
-----
Combined Analysis/
    01_master_physical_block_dataset.csv

Output
------
PNG (500 dpi)
SVG

Notes
-----
- Only the three retained processing methods are included.
- Transition-Aware results are excluded.
- Sub-fields without a preceding non-harvested gap are excluded.
- Absolute error is first averaged across the three processing methods
  within each unique sub-field.
- Points represent mean absolute error across unique sub-fields.
- Error bars represent ±1 standard error.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# USER SETTINGS
# =============================================================================

COMBINED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Combined Analysis")

INPUT_FILE = os.path.join(
    COMBINED_DIR,
    "01_master_physical_block_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    COMBINED_DIR,
    "Figures"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# FIGURE SETTINGS
# =============================================================================

FIGURE_WIDTH_IN = 4.0
FIGURE_HEIGHT_IN = 2.8

PNG_DPI = 500

AXIS_LABEL_SIZE = 8
TICK_LABEL_SIZE = 6
LEGEND_SIZE = 6

MARKER_SIZE = 4
LINE_WIDTH = 0.9
ERRORBAR_LINE_WIDTH = 0.8
ERRORBAR_CAPSIZE = 2

SPINE_WIDTH = 0.8
TICK_WIDTH = 0.8
TICK_LENGTH = 3


# =============================================================================
# METHODS TO INCLUDE
# =============================================================================

METHODS = [
    "Clean Yield Data",
    "Raw - No Reassignment",
    "Raw - Reassigned",
]


# =============================================================================
# GAP SETTINGS
# =============================================================================

GAP_COLUMN = "Preceding_Gap_ft"

GAP_ORDER = [
    20.0,
    40.0,
    80.0,
]


# =============================================================================
# SPEED SETTINGS
# =============================================================================

SPEED_COLUMN = "Target_Speed_mph"

SPEED_ORDER = [
    2.0,
    3.0,
    4.0,
]


SPEED_LABELS = {
    2.0: "2 mph",
    3.0: "3 mph",
    4.0: "4 mph",
}


SPEED_MARKERS = {
    2.0: "o",
    3.0: "s",
    4.0: "^",
}


# =============================================================================
# READ DATA
# =============================================================================

df = pd.read_csv(
    INPUT_FILE
)

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


# =============================================================================
# CHECK REQUIRED COLUMNS
# =============================================================================

REQUIRED_COLUMNS = [
    "Field",
    "Row",
    "Physical_Block",
    "Method",
    "Absolute_Error_bu_ac",
    GAP_COLUMN,
    SPEED_COLUMN,
]


missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "\nMissing required columns:\n"
        + "\n".join(
            missing_columns
        )
    )


print(
    "\nGap column used:",
    GAP_COLUMN
)

print(
    "Speed column used:",
    SPEED_COLUMN
)


# =============================================================================
# KEEP ONLY THE THREE FINAL PROCESSING METHODS
# =============================================================================

df = df[
    df["Method"].isin(
        METHODS
    )
].copy()


# =============================================================================
# CONVERT VARIABLES TO NUMERIC
# =============================================================================

df["Absolute_Error_bu_ac"] = pd.to_numeric(
    df["Absolute_Error_bu_ac"],
    errors="coerce"
)

df[GAP_COLUMN] = pd.to_numeric(
    df[GAP_COLUMN],
    errors="coerce"
)

df[SPEED_COLUMN] = pd.to_numeric(
    df[SPEED_COLUMN],
    errors="coerce"
)


# =============================================================================
# REMOVE MISSING VALUES
# =============================================================================

df = df.dropna(
    subset=[
        "Field",
        "Row",
        "Physical_Block",
        "Method",
        GAP_COLUMN,
        SPEED_COLUMN,
        "Absolute_Error_bu_ac",
    ]
)


# =============================================================================
# KEEP ONLY EXPERIMENTAL GAP AND SPEED LEVELS
# =============================================================================

df = df[
    df[GAP_COLUMN].isin(
        GAP_ORDER
    )
].copy()

df = df[
    df[SPEED_COLUMN].isin(
        SPEED_ORDER
    )
].copy()


# =============================================================================
# CHECK RETAINED VALUES
# =============================================================================

print(
    "\nGap values retained:"
)

print(
    sorted(
        df[GAP_COLUMN].unique()
    )
)


print(
    "\nSpeed values retained:"
)

print(
    sorted(
        df[SPEED_COLUMN].unique()
    )
)


# =============================================================================
# FIRST AVERAGE ACROSS PROCESSING METHODS WITHIN EACH UNIQUE SUB-FIELD
# =============================================================================
#
# Each physical sub-field occurs three times in the master dataset:
# once for each processing method.
#
# For this Gap × Speed figure, processing method is not the factor
# being plotted. Therefore, the three method-specific errors are first
# averaged within each unique sub-field.
#
# This prevents the same experimental sub-field from being treated as
# three independent observations when calculating the standard error.
# =============================================================================

subfield_summary = (
    df
    .groupby(
        [
            "Field",
            "Row",
            "Physical_Block",
            GAP_COLUMN,
            SPEED_COLUMN,
        ],
        as_index=False
    )
    .agg(
        Mean_AE_Across_Methods=(
            "Absolute_Error_bu_ac",
            "mean"
        ),

        N_Methods=(
            "Method",
            "nunique"
        ),
    )
)


# =============================================================================
# CHECK NUMBER OF METHODS PER SUB-FIELD
# =============================================================================

print(
    "\n============================================================"
)

print(
    "NUMBER OF PROCESSING METHODS PER SUB-FIELD"
)

print(
    "============================================================\n"
)

print(
    subfield_summary[
        "N_Methods"
    ].value_counts().sort_index()
)


# =============================================================================
# CALCULATE GAP × SPEED SUMMARY
# =============================================================================

summary = (
    subfield_summary
    .groupby(
        [
            GAP_COLUMN,
            SPEED_COLUMN
        ],
        as_index=False
    )
    .agg(
        N=(
            "Mean_AE_Across_Methods",
            "count"
        ),

        Mean_Absolute_Error=(
            "Mean_AE_Across_Methods",
            "mean"
        ),

        SD_Absolute_Error=(
            "Mean_AE_Across_Methods",
            "std"
        ),
    )
)


# =============================================================================
# CALCULATE STANDARD ERROR
# =============================================================================

summary["SE_Absolute_Error"] = (
    summary["SD_Absolute_Error"]
    / np.sqrt(
        summary["N"]
    )
)


# =============================================================================
# PRINT SUMMARY FOR VERIFICATION
# =============================================================================

print(
    "\n============================================================"
)

print(
    "GAP LENGTH × COMBINE SPEED SUMMARY"
)

print(
    "============================================================\n"
)

print(
    summary.to_string(
        index=False
    )
)


# =============================================================================
# PRINT SAMPLE SIZE TABLE
# =============================================================================

print(
    "\n============================================================"
)

print(
    "UNIQUE SUB-FIELD SAMPLE SIZE BY GAP × SPEED"
)

print(
    "============================================================\n"
)

sample_size_table = (
    subfield_summary
    .pivot_table(
        index=GAP_COLUMN,
        columns=SPEED_COLUMN,
        values="Mean_AE_Across_Methods",
        aggfunc="count",
        fill_value=0
    )
)

print(
    sample_size_table
)


# =============================================================================
# CREATE FIGURE
# =============================================================================

fig, ax = plt.subplots(
    figsize=(
        FIGURE_WIDTH_IN,
        FIGURE_HEIGHT_IN
    )
)


# Equally spaced categorical gap positions
x = np.arange(
    len(GAP_ORDER)
)


# =============================================================================
# PLOT EACH SPEED
# =============================================================================

for speed in SPEED_ORDER:

    temp = (
        summary[
            summary[SPEED_COLUMN] == speed
        ]
        .set_index(
            GAP_COLUMN
        )
        .reindex(
            GAP_ORDER
        )
    )

    y = (
        temp[
            "Mean_Absolute_Error"
        ]
        .to_numpy()
    )

    yerr = (
        temp[
            "SE_Absolute_Error"
        ]
        .to_numpy()
    )

    ax.errorbar(
        x,
        y,
        yerr=yerr,

        marker=SPEED_MARKERS[
            speed
        ],

        markersize=MARKER_SIZE,

        linewidth=LINE_WIDTH,

        elinewidth=ERRORBAR_LINE_WIDTH,

        capsize=ERRORBAR_CAPSIZE,

        label=SPEED_LABELS[
            speed
        ]
    )


# =============================================================================
# X-AXIS
# =============================================================================

ax.set_xticks(
    x
)

ax.set_xticklabels(
    [
        "20",
        "40",
        "80"
    ],
    fontsize=TICK_LABEL_SIZE
)


# =============================================================================
# AXIS LABELS
# =============================================================================

ax.set_xlabel(
    "Non-harvested gap length (ft)",
    fontsize=AXIS_LABEL_SIZE
)

ax.set_ylabel(
    "Mean absolute error (bu ac$^{-1}$)",
    fontsize=AXIS_LABEL_SIZE
)


# =============================================================================
# AXIS BORDER / SPINES
# =============================================================================

for spine in ax.spines.values():

    spine.set_linewidth(
        SPINE_WIDTH
    )


# =============================================================================
# AXIS TICKS
# =============================================================================

ax.tick_params(
    axis="both",
    which="major",
    labelsize=TICK_LABEL_SIZE,
    width=TICK_WIDTH,
    length=TICK_LENGTH
)


# =============================================================================
# NO GRIDLINES
# =============================================================================

ax.grid(
    False
)


# =============================================================================
# LEGEND
# =============================================================================

ax.legend(
    loc="upper left",
    fontsize=LEGEND_SIZE,
    frameon=True,
    framealpha=0.95,
    borderpad=0.4,
    labelspacing=0.35,
    handlelength=1.8
)


# =============================================================================
# SMALL HORIZONTAL MARGIN
# =============================================================================

ax.margins(
    x=0.05
)


# =============================================================================
# LAYOUT
# =============================================================================

plt.tight_layout()


# =============================================================================
# SAVE FIGURE
# =============================================================================

png_file = os.path.join(
    OUTPUT_DIR,
    "Gap_by_Speed_Interaction.png"
)

svg_file = os.path.join(
    OUTPUT_DIR,
    "Gap_by_Speed_Interaction.svg"
)


fig.savefig(
    png_file,
    dpi=PNG_DPI,
    bbox_inches="tight"
)


fig.savefig(
    svg_file,
    format="svg",
    bbox_inches="tight"
)


plt.close(
    fig
)


# =============================================================================
# PRINT OUTPUT PATHS
# =============================================================================

print(
    "\nSaved:"
)

print(
    png_file
)

print(
    svg_file
)