import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================

# Change this to your Combined Analysis folder
DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Combined Analysis")


INPUT_FILE = os.path.join(
    DATA_FOLDER,
    "01_master_physical_block_dataset.csv"
)

OUTPUT_FOLDER = os.path.join(
    DATA_FOLDER,
    "Figures"
)

PNG_NAME = "Processing_Method_by_Speed_Interaction.png"
SVG_NAME = "Processing_Method_by_Speed_Interaction.svg"


# ============================================================
# FIGURE SETTINGS
# ============================================================

FIGURE_WIDTH = 4.0
FIGURE_HEIGHT = 2.8
DPI = 500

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


# ============================================================
# PROCESSING METHODS
# ============================================================

METHOD_ORDER = [
    "Clean Yield Data",
    "Raw - No Reassignment",
    "Raw - Reassigned",
]

METHOD_LABELS = {
    "Clean Yield Data": "Yield Editor-cleaned",
    "Raw - No Reassignment": "Raw - No binning",
    "Raw - Reassigned": "Raw - binned",
}

METHOD_MARKERS = {
    "Clean Yield Data": "o",
    "Raw - No Reassignment": "s",
    "Raw - Reassigned": "^",
}


# ============================================================
# SPEED SETTINGS
# ============================================================

SPEED_COLUMN = "Target_Speed_mph"

SPEED_ORDER = [
    2,
    3,
    4,
]


# ============================================================
# READ DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("\nColumns in dataset:")
print(df.columns.tolist())


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Method",
    SPEED_COLUMN,
    "Absolute_Error_bu_ac",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# KEEP ONLY THREE RETAINED METHODS
# ============================================================

plot_df = df[
    df["Method"].isin(METHOD_ORDER)
].copy()


# ============================================================
# CLEAN SPEED COLUMN
# ============================================================

plot_df[SPEED_COLUMN] = pd.to_numeric(
    plot_df[SPEED_COLUMN],
    errors="coerce"
)

plot_df = plot_df.dropna(
    subset=[
        SPEED_COLUMN,
        "Absolute_Error_bu_ac",
    ]
)

plot_df = plot_df[
    plot_df[SPEED_COLUMN].isin(SPEED_ORDER)
].copy()


# ============================================================
# CALCULATE MEAN ABSOLUTE ERROR AND STANDARD ERROR
# ============================================================

summary = (
    plot_df
    .groupby(
        [
            SPEED_COLUMN,
            "Method",
        ],
        observed=True,
    )
    .agg(
        N=(
            "Absolute_Error_bu_ac",
            "count",
        ),
        Mean_Absolute_Error=(
            "Absolute_Error_bu_ac",
            "mean",
        ),
        SD_Absolute_Error=(
            "Absolute_Error_bu_ac",
            "std",
        ),
    )
    .reset_index()
)


summary["SE_Absolute_Error"] = (
    summary["SD_Absolute_Error"]
    / np.sqrt(summary["N"])
)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\nSummary used for Figure 5:")
print(
    summary[
        [
            SPEED_COLUMN,
            "Method",
            "N",
            "Mean_Absolute_Error",
            "SE_Absolute_Error",
        ]
    ].to_string(index=False)
)


# ============================================================
# CREATE FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        FIGURE_WIDTH,
        FIGURE_HEIGHT,
    )
)


# Equally spaced categorical x positions
x_positions = np.arange(
    len(SPEED_ORDER)
)


# ============================================================
# PLOT EACH PROCESSING METHOD
# ============================================================

for method in METHOD_ORDER:

    method_data = summary[
        summary["Method"] == method
    ].copy()

    # Reindex so speeds always appear as 2, 3, 4 mph
    method_data = (
        method_data
        .set_index(SPEED_COLUMN)
        .reindex(SPEED_ORDER)
        .reset_index()
    )

    y_values = method_data[
        "Mean_Absolute_Error"
    ].to_numpy()

    y_error = method_data[
        "SE_Absolute_Error"
    ].to_numpy()

    ax.errorbar(
        x_positions,
        y_values,
        yerr=y_error,

        marker=METHOD_MARKERS[method],
        markersize=MARKER_SIZE,

        linewidth=LINE_WIDTH,
        elinewidth=ERRORBAR_LINE_WIDTH,
        capsize=ERRORBAR_CAPSIZE,

        label=METHOD_LABELS[method],
    )


# ============================================================
# AXES
# ============================================================

ax.set_xlabel(
    "Target combine speed (mph)",
    fontsize=AXIS_LABEL_SIZE,
)

ax.set_ylabel(
    r"Mean absolute error (bu ac$^{-1}$)",
    fontsize=AXIS_LABEL_SIZE,
)


ax.set_xticks(
    x_positions
)

ax.set_xticklabels(
    [
        "2",
        "3",
        "4",
    ],
    fontsize=TICK_LABEL_SIZE,
)


ax.tick_params(
    axis="y",
    labelsize=TICK_LABEL_SIZE,
    width=TICK_WIDTH,
    length=TICK_LENGTH,
)

ax.tick_params(
    axis="x",
    width=TICK_WIDTH,
    length=TICK_LENGTH,
)


# ============================================================
# SPINES
# ============================================================

for spine in ax.spines.values():
    spine.set_linewidth(
        SPINE_WIDTH
    )


# ============================================================
# LEGEND
# ============================================================

ax.legend(
    loc="upper left",
    fontsize=LEGEND_SIZE,
    frameon=True,
)


# ============================================================
# NO GRID / NO TITLE
# ============================================================

ax.grid(False)


# ============================================================
# LAYOUT
# ============================================================

fig.tight_layout()


# ============================================================
# SAVE
# ============================================================

png_path = os.path.join(
    OUTPUT_FOLDER,
    PNG_NAME
)

svg_path = os.path.join(
    OUTPUT_FOLDER,
    SVG_NAME
)


fig.savefig(
    png_path,
    dpi=DPI,
    bbox_inches="tight",
)

fig.savefig(
    svg_path,
    format="svg",
    bbox_inches="tight",
)


plt.show()


# ============================================================
# OUTPUT LOCATIONS
# ============================================================

print("\nFigure saved successfully:")
print("PNG:", png_path)
print("SVG:", svg_path)