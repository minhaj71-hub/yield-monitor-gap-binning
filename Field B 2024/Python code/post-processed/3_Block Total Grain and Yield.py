"""
Block-level total grain and yield estimation after gap-point reassignment.

INPUT
-----
The point-level output created by the gap-reassignment script:
    point_level_pattern_reassignment.csv

Required columns:
    Row
    Adjusted_Range
    Grain_Flow
    Logging_Interval
    Swath

Optional columns used for diagnostics:
    Yield
    Distance
    Assignment_Source

METHOD
------
For each Row x Physical Block:

1. Point grain mass (lb):
       Grain_Flow * Logging_Interval

2. Total grain (bu):
       sum(Point_Grain_lb) / POUNDS_PER_BUSHEL

3. Representative harvested width:
       median (or another selected statistic) of the observed Swath values
       assigned to that Row x Physical Block.

4. Known physical block area:
       Known_Block_Length_ft * Representative_Swath_ft

5. Final block yield:
       Total_Grain_bushels / Known_Block_Area_acres

The traveled Distance is NOT used to define final block area. It is retained
only as an optional diagnostic because the experimental block length is known.
"""

import os
import numpy as np
import pandas as pd


# =============================================================================
# USER SETTINGS — CHECK THESE FOR EACH FIELD
# =============================================================================

WORKDIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

INPUT_FILE = os.path.join(
    WORKDIR,
    "Python code",
    "post-processed",
    "Outputs",
    "Pattern based gap analysis",
    "point_level_pattern_reassignment.csv"
)

RAW_DATA_FILE = os.path.join(
    WORKDIR,
    "Raw Data - Field B 2024.txt"
)

OUTPUT_DIR = os.path.join(
    WORKDIR,
    "Python code",
    "post-processed",
    "Outputs",
    "Block total grain and yield"
)

RANGE_LENGTHS_FT = [50] * 12

GAP_AFTER_FT = {
    3: 25,
    6: 40,
    9: 80
}

POUNDS_PER_BUSHEL = 60.0

SWATH_UNIT = "inches"   # allowed: "inches", "feet", "meters"

FIXED_SWATH_IN = 220.0
FIXED_SWATH_FT = FIXED_SWATH_IN / 12.0


REQUIRE_POSITIVE_GRAIN_VALUES = True

SAVE_POINT_LEVEL_OUTPUT = True

# Raw-data moisture settings
RAW_MOISTURE_COLUMN_POSITION = 8   # 1-based column number
MOISTURE_OUTPUT_COLUMN = "Moisture"

# Preferred matching keys between the reassigned point file and raw data.
# The script will use the most specific available combination.
MOISTURE_MERGE_KEY_CANDIDATES = [
    ["Longitude", "Latitude", "GPS_Time"],
    ["Longitude", "Latitude"],
]


# =============================================================================
# HELPERS
# =============================================================================

FT2_PER_ACRE = 43560.0


def convert_swath_to_feet(series, unit):
    values = pd.to_numeric(series, errors="coerce")
    unit = unit.lower().strip()

    if unit == "inches":
        return values / 12.0
    if unit == "feet":
        return values
    if unit == "meters":
        return values * 3.280839895

    raise ValueError(
        "SWATH_UNIT must be 'inches', 'feet', or 'meters'."
    )


def representative_width(values, statistic):
    values = pd.Series(values).dropna()

    if values.empty:
        return np.nan

    statistic = statistic.lower().strip()

    if statistic == "median":
        return float(values.median())
    if statistic == "mean":
        return float(values.mean())
    if statistic == "mode":
        modes = values.round(3).mode()
        return float(modes.iloc[0]) if not modes.empty else np.nan

    raise ValueError(
        "SWATH_WIDTH_STATISTIC must be 'median', 'mean', or 'mode'."
    )


def assign_physical_block(range_id, gap_after_ranges):
    return 1 + sum(
        int(range_id) > int(gap_range)
        for gap_range in gap_after_ranges
    )


def build_physical_block_layout(range_lengths_ft, gap_after_ft):
    range_table = pd.DataFrame({
        "Range": np.arange(1, len(range_lengths_ft) + 1),
        "Range_Length_ft": np.asarray(range_lengths_ft, dtype=float)
    })

    gap_after_ranges = sorted(int(k) for k in gap_after_ft.keys())

    range_table["Physical_Block"] = range_table["Range"].apply(
        lambda value: assign_physical_block(value, gap_after_ranges)
    )

    layout = (
        range_table
        .groupby("Physical_Block", as_index=False)
        .agg(
            First_Range=("Range", "min"),
            Last_Range=("Range", "max"),
            Number_of_Ranges=("Range", "count"),
            Known_Block_Length_ft=("Range_Length_ft", "sum")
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



def add_raw_moisture(points):
    """
    Add raw combine moisture to the reassigned point dataframe.

    Raw Data - Field B 2024.txt is comma-separated and the 8th
    column contains moisture. The function prefers a coordinate/time
    merge and avoids relying on row position unless no safe key exists.
    """
    if not os.path.exists(RAW_DATA_FILE):
        raise FileNotFoundError(
            f"\nRaw data file not found:\n{RAW_DATA_FILE}"
        )

    RAW_COLUMN_NAMES = [
        "Longitude",
        "Latitude",
        "Grain_Flow",
        "GPS_Time",
        "Logging_Interval",
        "Distance",
        "Swath",
        "Moisture",
        "Header_Status",
        "Pass",
        "Serial_Number",
        "Field_ID",
        "Load_ID",
        "Grain_Type",
        "GPS_Status",
        "PDOP",
        "Altitude"
    ]
    
    raw = pd.read_csv(
        RAW_DATA_FILE,
        header=None,
        names=RAW_COLUMN_NAMES
    )
    
    raw.columns = raw.columns.astype(str).str.strip()

    if raw.shape[1] < RAW_MOISTURE_COLUMN_POSITION:
        raise ValueError(
            "Raw data file does not contain at least "
            f"{RAW_MOISTURE_COLUMN_POSITION} columns."
        )

    raw_moisture_source = "Moisture"

    raw[MOISTURE_OUTPUT_COLUMN] = pd.to_numeric(
        raw["Moisture"],
        errors="coerce"
    )

    print("\n============================================================")
    print("RAW MOISTURE IMPORT")
    print("============================================================")
    print(
        f"Raw moisture source column: "
        f"{raw_moisture_source!r} "
        f"(column {RAW_MOISTURE_COLUMN_POSITION})"
    )

    # Use the most specific matching key available in both datasets.
    merge_keys = None
    for candidate in MOISTURE_MERGE_KEY_CANDIDATES:
        if (
            all(column in points.columns for column in candidate)
            and all(column in raw.columns for column in candidate)
        ):
            merge_keys = candidate
            break

    if merge_keys is None:
        raise ValueError(
            "\nCould not safely merge raw moisture into the reassigned "
            "point file.\n"
            "Expected one of these matching-key combinations in BOTH files:\n"
            f"{MOISTURE_MERGE_KEY_CANDIDATES}\n\n"
            f"Reassigned point columns:\n{list(points.columns)}\n\n"
            f"Raw-data columns:\n{list(raw.columns)}"
        )

    left = points.copy()
    right = raw.copy()

    # Round coordinates to six decimals for stable matching.
    coordinate_columns = [
        column for column in ["Longitude", "Latitude"]
        if column in merge_keys
    ]

    left_merge_keys = []
    right_merge_keys = []

    for column in merge_keys:
        if column in coordinate_columns:
            left_key = f"__merge_{column}_round"
            right_key = f"__merge_{column}_round"

            left[left_key] = pd.to_numeric(
                left[column],
                errors="coerce"
            ).round(6)

            right[right_key] = pd.to_numeric(
                right[column],
                errors="coerce"
            ).round(6)

            left_merge_keys.append(left_key)
            right_merge_keys.append(right_key)
        else:
            left_merge_keys.append(column)
            right_merge_keys.append(column)

    # Keep one raw record per merge key. If duplicates exist, retain
    # the first record and report the count so the merge does not expand rows.
    raw_for_merge = right[
        right_merge_keys + [MOISTURE_OUTPUT_COLUMN]
    ].copy()

    duplicate_raw_keys = raw_for_merge.duplicated(
        subset=right_merge_keys,
        keep=False
    )

    duplicate_count = int(duplicate_raw_keys.sum())

    if duplicate_count > 0:
        print(
            f"WARNING: {duplicate_count} raw rows have duplicate "
            "moisture merge keys. The first record per key will be used."
        )

        raw_for_merge = raw_for_merge.drop_duplicates(
            subset=right_merge_keys,
            keep="first"
        )

    left["__original_row_order"] = np.arange(len(left))

    merged = left.merge(
        raw_for_merge,
        left_on=left_merge_keys,
        right_on=right_merge_keys,
        how="left",
        validate="many_to_one"
    )

    merged = merged.sort_values(
        "__original_row_order"
    ).drop(
        columns=["__original_row_order"],
        errors="ignore"
    )

    # Remove temporary merge columns.
    temporary_columns = [
        column
        for column in merged.columns
        if column.startswith("__merge_")
    ]

    merged = merged.drop(
        columns=temporary_columns,
        errors="ignore"
    )

    matched = int(
        merged[MOISTURE_OUTPUT_COLUMN].notna().sum()
    )
    total = int(len(merged))
    percent = 100.0 * matched / total if total else np.nan

    print(f"Moisture merge keys used: {merge_keys}")
    print(
        f"Moisture matched: {matched:,} / {total:,} "
        f"({percent:.2f}%)"
    )

    if matched == 0:
        raise ValueError(
            "No moisture values were matched. "
            "Check coordinate/time columns and raw file structure."
        )

    return merged


# =============================================================================
# MAIN CALCULATION
# =============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"\nInput file not found:\n{INPUT_FILE}\n\n"
            "Check WORKDIR and INPUT_FILE."
        )

    points = pd.read_csv(INPUT_FILE)
    points.columns = points.columns.astype(str).str.strip()

    # Add raw combine moisture before block calculations.
    points = add_raw_moisture(points)

    required_columns = [
        "Row",
        "Adjusted_Range",
        "Grain_Flow",
        "Logging_Interval"
    ]

    missing = [
        column for column in required_columns
        if column not in points.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(points.columns)}"
        )

    numeric_columns = [
        "Row",
        "Adjusted_Range",
        "Grain_Flow",
        "Logging_Interval"
    ]

    optional_numeric = [
        "Yield",
        "Distance",
        "Swath",
        MOISTURE_OUTPUT_COLUMN
    ]

    for column in numeric_columns + [
        c for c in optional_numeric if c in points.columns
    ]:
        points[column] = pd.to_numeric(
            points[column],
            errors="coerce"
        )

    work = points.dropna(
        subset=[
            "Row",
            "Adjusted_Range",
            "Grain_Flow",
            "Logging_Interval",
        ]
    ).copy()

    work["Row"] = work["Row"].astype(int)
    work["Adjusted_Range"] = work["Adjusted_Range"].astype(int)

    if REQUIRE_POSITIVE_GRAIN_VALUES:
        work = work[
            (work["Grain_Flow"] > 0)
            & (work["Logging_Interval"] > 0)
        ].copy()

    work["Swath_ft"] = convert_swath_to_feet(
        work["Swath"],
        SWATH_UNIT
    )

    print("\n============================================================")
    print("SWATH CONFIRMATION")
    print("============================================================")
    print(f"Raw Swath unit assumed: {SWATH_UNIT}")

    print("\nRaw Swath summary:")
    print(work["Swath"].describe().to_string())

    print("\nConverted Swath summary (ft):")
    print(work["Swath_ft"].describe().to_string())

    print("\nMost common raw Swath values:")
    print(
        work["Swath"]
        .round(3)
        .value_counts()
        .head(20)
        .to_string()
    )

    print("\nMost common converted Swath values (ft):")
    print(
        work["Swath_ft"]
        .round(3)
        .value_counts()
        .head(20)
        .to_string()
    )

    range_table, physical_layout = build_physical_block_layout(
        range_lengths_ft=RANGE_LENGTHS_FT,
        gap_after_ft=GAP_AFTER_FT
    )

    gap_after_ranges = sorted(int(k) for k in GAP_AFTER_FT.keys())

    work["Physical_Block"] = work["Adjusted_Range"].apply(
        lambda value: assign_physical_block(
            value,
            gap_after_ranges
        )
    )

    work["Point_Grain_lb"] = (
        work["Grain_Flow"]
        * work["Logging_Interval"]
    )

    work["Point_Grain_bushels"] = (
        work["Point_Grain_lb"]
        / POUNDS_PER_BUSHEL
    )
        
    if (
        "Distance" in work.columns
        and "Swath" in work.columns
        and SWATH_UNIT == "inches"
    ):
        work["Point_Monitor_Area_ft2"] = (
            work["Distance"]
            * work["Swath"]
            / 144.0
        )
    else:
        work["Point_Monitor_Area_ft2"] = np.nan

    grouped_rows = []

    for (row_id, physical_block), group in work.groupby(
        ["Row", "Physical_Block"],
        sort=True
    ):
        swath_width_ft = FIXED_SWATH_FT

        grouped_rows.append({
            "Row": int(row_id),
            "Physical_Block": int(physical_block),
            "Number_of_Yield_Points": int(len(group)),
            "Total_Grain_lb": float(group["Point_Grain_lb"].sum()),
            "Total_Grain_bushels": float(
                group["Point_Grain_bushels"].sum()
            ),
            "Representative_Swath_ft": swath_width_ft,
            "Simple_Mean_Point_Yield_bu_ac": (
                float(group["Yield"].mean())
                if "Yield" in group.columns
                else np.nan
            ),
            "Monitor_Area_Sum_ft2_Diagnostic": (
                float(group["Point_Monitor_Area_ft2"].sum())
                if "Point_Monitor_Area_ft2" in group.columns
                else np.nan
            ),
            "Original_Block_Point_Count": (
                int((group["Assignment_Source"] == "Original block").sum())
                if "Assignment_Source" in group.columns
                else np.nan
            ),
            "Gap_Point_Count_to_Previous_Block": (
                int((group["Assignment_Source"] == "Previous block").sum())
                if "Assignment_Source" in group.columns
                else np.nan
            ),
            "Gap_Point_Count_to_Next_Block": (
                int((group["Assignment_Source"] == "Next block").sum())
                if "Assignment_Source" in group.columns
                else np.nan
            ),
            "Mean_Moisture_percent": (
                float(group[MOISTURE_OUTPUT_COLUMN].mean())
                if MOISTURE_OUTPUT_COLUMN in group.columns
                else np.nan
            )
        })

    block_grain = pd.DataFrame(grouped_rows)

    result = block_grain.merge(
        physical_layout,
        on="Physical_Block",
        how="left"
    )

    result["Known_Block_Area_ft2"] = (
        result["Known_Block_Length_ft"]
        * result["Representative_Swath_ft"]
    )

    result["Known_Block_Area_acres"] = (
        result["Known_Block_Area_ft2"]
        / FT2_PER_ACRE
    )

    result["Estimated_Block_Yield_bu_ac"] = (
        result["Total_Grain_bushels"]
        / result["Known_Block_Area_acres"]
    )

    result["Pounds_Per_Bushel_Used"] = POUNDS_PER_BUSHEL
    result["Swath_Statistic_Used"] = "Fixed header width"
    result["Fixed_Header_Swath_in"] = FIXED_SWATH_IN
    result["Swath_Input_Unit"] = SWATH_UNIT

    result["Monitor_to_Known_Area_Ratio_Diagnostic"] = (
        result["Monitor_Area_Sum_ft2_Diagnostic"]
        / result["Known_Block_Area_ft2"]
    )

    preferred_order = [
        "Row",
        "Physical_Block",
        "Ranges_In_Block",
        "First_Range",
        "Last_Range",
        "Number_of_Ranges",
        "Known_Block_Length_ft",
        "Known_Block_Area_ft2",
        "Known_Block_Area_acres",
        "Number_of_Yield_Points",
        "Total_Grain_lb",
        "Total_Grain_bushels",
        "Estimated_Block_Yield_bu_ac",
        "Simple_Mean_Point_Yield_bu_ac",
        "Monitor_Area_Sum_ft2_Diagnostic",
        "Monitor_to_Known_Area_Ratio_Diagnostic",
        "Original_Block_Point_Count",
        "Gap_Point_Count_to_Previous_Block",
        "Gap_Point_Count_to_Next_Block",
        "Mean_Moisture_percent",
        "Pounds_Per_Bushel_Used",
    ]

    result = (
        result[preferred_order]
        .sort_values(["Row", "Physical_Block"])
        .reset_index(drop=True)
    )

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

    result.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "physical_block_total_grain_and_yield.csv"
        ),
        index=False
    )


    if SAVE_POINT_LEVEL_OUTPUT:
        work.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "point_level_grain_calculation.csv"
            ),
            index=False
        )

    print("\n============================================================")
    print("PHYSICAL BLOCK LAYOUT")
    print("============================================================")
    print(physical_layout.to_string(index=False))

    print("\n============================================================")
    print("BLOCK TOTAL GRAIN AND YIELD")
    print("============================================================")
    print(result.to_string(index=False))

    print(f"\nOutputs saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()