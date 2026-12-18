"""
PROCESSING METHOD × FIELD INTERACTION FIGURE
============================================

Purpose
-------
Create a manuscript-quality figure showing field-specific mean absolute
yield error for the three retained yield-monitor processing methods.

Input
-----
Combined Analysis/
    01_master_physical_block_dataset.csv

Output
------
PNG (500 dpi)
SVG

Transition-Aware results are excluded.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# SI conversion used for figure display only
BU_AC_TO_MG_HA = 0.0672511  # soybean: bu ac^-1 to Mg ha^-1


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

# Figure dimensions
FIGURE_WIDTH_IN = 4.0
FIGURE_HEIGHT_IN = 2.8

# PNG resolution
PNG_DPI = 500

# Font sizes
AXIS_LABEL_SIZE = 8
TICK_LABEL_SIZE = 6
LEGEND_SIZE = 6

# Data line and marker settings
MARKER_SIZE = 4
LINE_WIDTH = 0.9
ERRORBAR_CAPSIZE = 2

# Plot border and tick thickness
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


# Marker for each processing method
METHOD_MARKERS = {
    "Clean Yield Data": "o",
    "Raw - No Reassignment": "s",
    "Raw - Reassigned": "^",
}


# =============================================================================
# FIELD ORDER AND MANUSCRIPT LABELS
# =============================================================================

FIELD_ORDER = [
    "Field A 2023",
    "Field A 2025",
    "Field B 2024",
    "Field B 2025",
]


FIELD_LABELS = {
    "Field A 2023": "Field A-2023",
    "Field A 2025": "Field A-2025",
    "Field B 2024": "Field B-2024",
    "Field B 2025": "Field B-2025",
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
# KEEP ONLY THE THREE FINAL PROCESSING METHODS
# =============================================================================

df = df[
    df["Method"].isin(
        METHODS
    )
].copy()


# Convert absolute error to numeric
df["Absolute_Error_bu_ac"] = pd.to_numeric(
    df["Absolute_Error_bu_ac"],
    errors="coerce"
)


# Remove incomplete observations
df = df.dropna(
    subset=[
        "Field",
        "Method",
        "Absolute_Error_bu_ac"
    ]
)


# Convert absolute yield error to SI units for the figure
df["Absolute_Error_bu_ac"] = df["Absolute_Error_bu_ac"] * BU_AC_TO_MG_HA

# =============================================================================
# CALCULATE FIELD × METHOD SUMMARY
# =============================================================================

summary = (
    df
    .groupby(
        [
            "Field",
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


# Calculate standard error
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
    "FIELD × PROCESSING METHOD SUMMARY"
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
# CREATE FIGURE
# =============================================================================

fig, ax = plt.subplots(
    figsize=(
        FIGURE_WIDTH_IN,
        FIGURE_HEIGHT_IN
    )
)


x = np.arange(
    len(FIELD_ORDER)
)


# =============================================================================
# PLOT EACH PROCESSING METHOD
# =============================================================================

for method in METHODS:

    temp = (
        summary[
            summary["Method"] == method
        ]
        .set_index("Field")
        .reindex(FIELD_ORDER)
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
        FIELD_LABELS[field]
        for field in FIELD_ORDER
    ],
    fontsize=TICK_LABEL_SIZE
)


# =============================================================================
# AXIS LABELS
# =============================================================================

ax.set_ylabel(
    "Mean absolute error (Mg ha$^{-1}$)",
    fontsize=AXIS_LABEL_SIZE
)

ax.set_xlabel(
    "Field-year",
    fontsize=AXIS_LABEL_SIZE
)


# =============================================================================
# AXIS BORDER / SPINES
# =============================================================================

# Reduce thickness of the black border around the plotting area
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
# NO TITLE
# =============================================================================

# No figure title is used.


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
    "Processing_Method_by_Field_Interaction.png"
)

svg_file = os.path.join(
    OUTPUT_DIR,
    "Processing_Method_by_Field_Interaction.svg"
)


# Save PNG
fig.savefig(
    png_file,
    dpi=PNG_DPI,
    bbox_inches="tight"
)


# Save editable vector SVG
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