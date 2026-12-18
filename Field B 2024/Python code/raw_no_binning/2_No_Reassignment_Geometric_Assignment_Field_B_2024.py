"""
Field B 2024 — raw geometric/no-reassignment point preparation.

Purpose
-------
Create the fourth analysis set requested by the study design:
use raw yield-monitor observations exactly where they were recorded spatially.

Rules
-----
1. Do not detect transition valleys or recovery points.
2. Do not use rolling-median transition logic.
3. Do not move gap observations to the previous or next block.
4. Do not move observations from one geometric range to another.
5. Keep every valid raw yield point in the point-level output.
6. Points physically inside blank gaps remain unassigned and are excluded later
   from block grain/yield totals.

Input is produced by Script 1 and already contains geometric Row and Range.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

WORKDIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

INPUT_FILE = os.path.join(
    WORKDIR, "Python code", "raw_no_binning", "Outputs",
    "yield_points_geometric_no_reassignment.csv"
)

OUTPUT_DIR = os.path.join(
    WORKDIR, "Python code", "raw_no_binning", "Outputs",
    "Geometric no reassignment"
)

RANGE_LENGTHS_FT = [50] * 12
GAP_AFTER_FT = {3: 25, 6: 40, 9: 80}
FT_TO_M = 0.3048
SAVE_FIGURES = True


def build_layout(along_min):
    lengths_m = np.asarray(RANGE_LENGTHS_FT, dtype=float) * FT_TO_M
    gaps_m = {int(k): float(v) * FT_TO_M for k, v in GAP_AFTER_FT.items()}

    ranges = []
    current = float(along_min)
    for r, L in enumerate(lengths_m, start=1):
        start = current
        end = start + L
        ranges.append({
            "Range": r,
            "range_start_m": start,
            "range_end_m": end,
        })
        current = end
        if r in gaps_m:
            current += gaps_m[r]

    ranges_df = pd.DataFrame(ranges)

    gaps = []
    physical = ranges_df.sort_values("range_start_m").reset_index(drop=True)
    for i in range(len(physical) - 1):
        left = physical.iloc[i]
        right = physical.iloc[i + 1]
        if right["range_start_m"] > left["range_end_m"]:
            gaps.append({
                "Gap_ID": len(gaps) + 1,
                "Previous_Range": int(left["Range"]),
                "Next_Range": int(right["Range"]),
                "gap_start_m": float(left["range_end_m"]),
                "gap_end_m": float(right["range_start_m"]),
                "gap_width_ft": float(
                    (right["range_start_m"] - left["range_end_m"]) / FT_TO_M
                ),
            })

    return ranges_df, pd.DataFrame(gaps)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Input point file not found:\n{INPUT_FILE}")

    points = pd.read_csv(INPUT_FILE)
    points.columns = points.columns.astype(str).str.strip()

    required = ["Row", "along", "Yield", "Range"]
    missing = [c for c in required if c not in points.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\nAvailable: {list(points.columns)}"
        )

    for c in ["Row", "along", "Yield", "Range"]:
        points[c] = pd.to_numeric(points[c], errors="coerce")

    points = points.dropna(subset=["Row", "along", "Yield"]).copy()
    points["Row"] = points["Row"].astype(int)
    points["Yield_Point_ID"] = np.arange(1, len(points) + 1)

    ranges_df, gaps_df = build_layout(float(points["along"].min()))

    # Recalculate geometric range from the layout for an independent audit.
    points["Geometric_Range"] = pd.Series(pd.NA, index=points.index, dtype="Int64")
    for _, r in ranges_df.iterrows():
        mask = (
            (points["along"] >= float(r["range_start_m"]))
            & (points["along"] < float(r["range_end_m"]))
        )
        points.loc[mask, "Geometric_Range"] = int(r["Range"])

    # No reassignment: final analysis range is exactly the geometric range.
    points["Analysis_Range"] = points["Geometric_Range"]
    points["Assignment_Source"] = np.where(
        points["Analysis_Range"].notna(),
        "Geometric block — unchanged",
        "Gap/outside layout — unassigned",
    )
    points["Was_Reassigned"] = False

    # Cross-check against Script 1's Range column.
    original_range = pd.to_numeric(points["Range"], errors="coerce").astype("Int64")
    mismatch = original_range.fillna(-999) != points["Geometric_Range"].fillna(-999)
    points["Geometric_Range_Matches_Script1"] = ~mismatch

    mismatch_count = int(mismatch.sum())
    if mismatch_count:
        print(f"WARNING: {mismatch_count} point(s) differ from Script 1 Range assignment.")
    else:
        print("Geometric range audit: Script 1 and Script 2 assignments match exactly.")

    point_file = os.path.join(OUTPUT_DIR, "point_level_no_reassignment.csv")
    points.to_csv(point_file, index=False)

    ranges_df.to_csv(os.path.join(OUTPUT_DIR, "range_intervals_used.csv"), index=False)
    gaps_df.to_csv(os.path.join(OUTPUT_DIR, "gap_intervals_used.csv"), index=False)

    row_summary = (
        points.groupby("Row", as_index=False)
        .agg(
            Total_Raw_Yield_Points=("Yield_Point_ID", "count"),
            Geometric_Block_Points=("Analysis_Range", lambda s: int(s.notna().sum())),
            Gap_or_Outside_Points=("Analysis_Range", lambda s: int(s.isna().sum())),
            Range_Audit_Mismatches=("Geometric_Range_Matches_Script1", lambda s: int((~s).sum())),
        )
    )
    row_summary["Percent_Points_In_Gaps_or_Outside"] = np.where(
        row_summary["Total_Raw_Yield_Points"] > 0,
        100.0 * row_summary["Gap_or_Outside_Points"] / row_summary["Total_Raw_Yield_Points"],
        np.nan,
    )
    row_summary.to_csv(os.path.join(OUTPUT_DIR, "row_point_count_summary.csv"), index=False)

    block_summary = (
        points.dropna(subset=["Analysis_Range"])
        .groupby(["Row", "Analysis_Range"], as_index=False)
        .agg(
            Number_of_Yield_Points=("Yield", "count"),
            Mean_Point_Yield_bu_ac=("Yield", "mean"),
            Std_Point_Yield_bu_ac=("Yield", "std"),
        )
        .rename(columns={"Analysis_Range": "Range"})
        .sort_values(["Row", "Range"])
    )
    block_summary["Std_Point_Yield_bu_ac"] = block_summary["Std_Point_Yield_bu_ac"].fillna(0)
    block_summary.to_csv(os.path.join(OUTPUT_DIR, "geometric_range_point_summary.csv"), index=False)

    if SAVE_FIGURES:
        fig_dir = os.path.join(OUTPUT_DIR, "Row figures")
        os.makedirs(fig_dir, exist_ok=True)
        for row_id in sorted(points["Row"].unique()):
            d = points[points["Row"] == row_id].sort_values("along")
            in_block = d[d["Analysis_Range"].notna()]
            gap = d[d["Analysis_Range"].isna()]

            fig, ax = plt.subplots(figsize=(14, 5.5))
            ax.scatter(in_block["along"], in_block["Yield"], s=24, alpha=0.75,
                       label="Geometric block point")
            ax.scatter(gap["along"], gap["Yield"], s=42, marker="x",
                       linewidths=1.5, label="Gap/outside — excluded from block totals")

            for _, g in gaps_df.iterrows():
                ax.axvspan(g["gap_start_m"], g["gap_end_m"], facecolor="none",
                           edgecolor="red", linewidth=2)
                ax.text((g["gap_start_m"] + g["gap_end_m"]) / 2, 0.98,
                        f'{g["gap_width_ft"]:.0f} ft', transform=ax.get_xaxis_transform(),
                        ha="center", va="top", color="red")

            ax.set_xlabel("Distance along pass (m)")
            ax.set_ylabel("Yield (bu/acre)")
            ax.set_title(f"Raw Geometric Assignment — No Reassignment — Row {row_id}")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, f"No_Reassignment_Row_{row_id}.png"),
                        dpi=300, bbox_inches="tight")
            plt.close()

    print("\nNo-reassignment preparation completed.")
    print(f"Point-level output: {point_file}")
    print("\nRow summary:")
    print(row_summary.to_string(index=False))


if __name__ == "__main__":
    main()
