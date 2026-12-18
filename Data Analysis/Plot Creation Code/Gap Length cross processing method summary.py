"""
=================================================
PROCESSING METHOD × GAP LENGTH INTERACTION FIGURE
=================================================

Purpose
-------
Create a manuscript-quality figure showing mean absolute yield error
across non-harvested gap lengths for the three retained yield-monitor
processing methods.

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
- Transition-Aware results are excluded.
- Sub-fields without a preceding non-harvested gap are excluded.
- Points represent mean absolute error.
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


# Labels shown in the manuscript figure
METHOD_LABELS = {
    "Clean Yield Data":
        "Yield Editor-cleaned",

    "Raw - No Reassignment":
        "Raw - No binning",

    "Raw - Reassigned":
        "Raw - binned",
}


METHOD_MARKERS = {
    "Clean Yield Data": "o",
    "Raw - No Reassignment": "s",
    "Raw - Reassigned": "^",
}


# =============================================================================
# GAP SETTINGS
# =============================================================================

# IMPORTANT:
# Use the harmonized preceding-gap variable from the combined analysis.
# This column contains the pooled 20, 40, and 80 ft gap categories.
GAP_COLUMN = "Preceding_Gap_ft"

GAP_ORDER = [
    20.0,
    40.0,
    80.0,
]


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
# CHECK COLUMN NAMES
# =============================================================================

print(
    "\nAvailable columns:"
)

for column in df.columns:
    print(
        "  ",
        column
    )


# =============================================================================
# CHECK REQUIRED GAP COLUMN
# =============================================================================

if GAP_COLUMN not in df.columns:
    raise ValueError(
        f"\nRequired gap column '{GAP_COLUMN}' was not found.\n"
        "Check the available column names printed above."
    )

print(
    "\nGap column used:",
    GAP_COLUMN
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


# =============================================================================
# REMOVE SUB-FIELDS WITHOUT A PRECEDING GAP
# =============================================================================

df = df.dropna(
    subset=[
        "Method",
        GAP_COLUMN,
        "Absolute_Error_bu_ac"
    ]
)


# =============================================================================
# KEEP ONLY THE THREE GAP CATEGORIES
# =============================================================================

df = df[
    df[GAP_COLUMN].isin(
        GAP_ORDER
    )
].copy()


# =============================================================================
# VERIFY GAP DATA
# =============================================================================

print(
    "\n============================================================"
)

print(
    "AVAILABLE GAP LENGTHS AFTER FILTERING"
)

print(
    "============================================================\n"
)

print(
    df[GAP_COLUMN]
    .value_counts()
    .sort_index()
)


# =============================================================================
# CALCULATE GAP × METHOD SUMMARY
# =============================================================================

summary = (
    df
    .groupby(
        [
            GAP_COLUMN,
            "Method"
        ],
        as_index=False
    )
    .agg(
        N=(
            "Absolute_Error_bu_ac",
            "count"
        ),

        Mean_Absolute_Error=(
            "Absolute_Error_bu_ac",
            "mean"
        ),

        SD_Absolute_Error=(
            "Absolute_Error_bu_ac",
            "std"
        ),
    )
)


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
    "GAP LENGTH × PROCESSING METHOD SUMMARY"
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
# PRINT SAMPLE SIZE BY GAP
# =============================================================================

print(
    "\n============================================================"
)

print(
    "SAMPLE SIZE BY GAP LENGTH"
)

print(
    "============================================================\n"
)

sample_size = (
    df[
        df["Method"] == METHODS[0]
    ]
    .groupby(
        GAP_COLUMN
    )
    .size()
)

print(
    sample_size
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


# Equally spaced categorical positions
x = np.arange(
    len(GAP_ORDER)
)


# =============================================================================
# PLOT EACH PROCESSING METHOD
# =============================================================================

for method in METHODS:

    temp = (
        summary[
            summary["Method"] == method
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

        marker=METHOD_MARKERS[
            method
        ],

        markersize=MARKER_SIZE,

        linewidth=LINE_WIDTH,

        elinewidth=ERRORBAR_LINE_WIDTH,

        capsize=ERRORBAR_CAPSIZE,

        label=METHOD_LABELS[
            method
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
    "Processing_Method_by_Gap_Interaction.png"
)

svg_file = os.path.join(
    OUTPUT_DIR,
    "Processing_Method_by_Gap_Interaction.svg"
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