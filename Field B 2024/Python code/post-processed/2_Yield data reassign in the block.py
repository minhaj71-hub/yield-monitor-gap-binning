
"""
Pattern-based reassignment of yield points around experimental gaps.

This script is designed to run AFTER the original layout/yield script.

Required point-level input columns:
    Row, along, Yield, Range

The original script currently does NOT save merged_df. Add this line after
Step 8.6 (after Row is assigned), then rerun the original script once:

    point_file = os.path.join(base_output_dir, "yield_points_with_row_along.csv")
    merged_df.to_csv(point_file, index=False)
    print(f"Saved point-level data: {point_file}")

Method
------
For each Row and each gap:
1. Examine the configured number of observations before and after each gap,
   together with all observations inside the gap.
2. Smooth the local yield series only for detecting the pattern.
3. Find the transition valley.
4. Starting after the valley, find the first sustained yield recovery.
5. Reassign:
      - all transition observations before the recovery point
        to the previous block;
      - the recovery point and all later observations
        to the next block.
6. Keep every yield point.

This allows the delayed downward tail to extend through the gap and, when
needed, slightly into the next geometrically defined block.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# USER SETTINGS
# =============================================================================
WORKDIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

INPUT_POINT_FILE = os.path.join(
    WORKDIR,
    "Python code",
    "post-processed",
    "Outputs",
    "yield_points_with_row_along.csv"
)

OUTPUT_DIR = os.path.join(
    WORKDIR,
    "Python code",
    "post-processed",
    "Outputs",
    "Pattern based gap analysis"
)

# Same layout used in the original script
RANGE_LENGTHS_FT = [50] * 12
GAP_AFTER_FT = {
    3: 25,
    6: 40,
    9: 80
}

REVERSE_RANGE_ORDER = False

# Number of observations examined on each side of every gap
MAX_POINTS_BEFORE_GAP = 7
MAX_POINTS_AFTER_GAP = 7

# Minimum points required on each side of a candidate valley
MIN_POINTS_EACH_SIDE = 3

# Rolling median window used only for pattern detection
SMOOTHING_WINDOW = 3

# A sequence does not need to be perfectly monotonic.
# 0.60 means at least 60% of consecutive slopes should have the expected sign.
MIN_DOWNWARD_FRACTION = 0.60
MIN_UPWARD_FRACTION = 0.60

# Minimum drop and rise needed to accept a pattern
MIN_DROP_BU_AC = 5.0
MIN_RISE_BU_AC = 5.0

# Recovery-point settings
# The boundary between blocks is NOT the valley. It is the first point after
# the valley where a sustained upward recovery begins.
RECOVERY_WINDOW_POINTS = 3
MIN_RECOVERY_UPWARD_FRACTION = 0.67
MIN_RECOVERY_RISE_BU_AC = 3.0


# Automatic recovery defaults used when no explicit visual correction exists.
MIN_POINTS_AFTER_VALLEY_BY_GAP = {
    1: 1,   # 20-ft gap
    2: 1,   # 40-ft gap
    3: 2    # 80-ft gap
}

# Optional recovery-search overrides. Leave empty unless you specifically
# want to change the automatic recovery search for a Row × Gap combination.
MIN_POINTS_AFTER_VALLEY_BY_ROW_GAP = {}

MIN_POINTS_AFTER_VALLEY_BEFORE_RECOVERY = 1

# Explicit, visually verified corrections.
#
# Key: (Row, Gap_ID)
# Value: number of FINAL points inside that gap assigned to the NEXT block.
#
# 0 = all gap points remain with the previous block
# 1 = only the final gap point goes to the next block
# 2 = final two gap points go to the next block
#
# Delete or edit any entry after reviewing the corresponding row figure.
LAST_GAP_POINTS_TO_NEXT_BY_ROW_GAP = {
    (1, 3): 0,
    (3, 2): 0,
    (3, 3): 0,
    (4, 2): 0,
    (5, 2): 0,
    (6, 1): 0,
    (6, 2): 0,
    (6, 3): 0,
    (7, 2): 0,
    (8, 1): 0,
    (8, 2): 0,
    (9, 2): 0,
    (9, 3): 0,
    (10, 1): 0,
    (10, 3): 1,
    (11, 1): 0
    }

FIRST_NEXT_BLOCK_POINTS_TO_PREVIOUS_BY_ROW_GAP = {
    (1, 1): 2,
    (1, 2): 1,
    (2, 1): 1,
    (3, 1): 2,
    (5, 1): 2,
    (7, 1): 1,
}


TRANSITION_BOUNDARY_MODE = "recovery"

# If no candidate satisfies the thresholds, use the minimum smoothed yield
# inside the gap plus the first observations after the gap.
USE_FALLBACK_MINIMUM = True

SAVE_FIGURES = True

# Extend the final physical block separately for each row.
# The start is the first point assigned to the first range after the last gap.
ADJUST_LAST_PHYSICAL_BLOCK = True

FT_TO_M = 0.3048


# =============================================================================
# HELPERS
# =============================================================================
def build_layout(along_min):
    """Rebuild range and gap intervals exactly as in the original script."""
    lengths_m = np.asarray(RANGE_LENGTHS_FT, dtype=float) * FT_TO_M
    gaps_m = {k: v * FT_TO_M for k, v in GAP_AFTER_FT.items()}

    current = along_min
    ranges = []

    for range_id, length_m in enumerate(lengths_m, start=1):
        start_m = current
        end_m = current + length_m

        ranges.append({
            "Range": range_id,
            "range_start_m": start_m,
            "range_end_m": end_m
        })

        current = end_m

        if range_id in gaps_m:
            current += gaps_m[range_id]

    ranges_df = pd.DataFrame(ranges)

    if REVERSE_RANGE_ORDER:
        total_length = lengths_m.sum() + sum(gaps_m.values())
        reversed_lengths = lengths_m[::-1]

        reversed_gap_after = {
            3: gaps_m[6],
            6: gaps_m[3]
        }

        current = along_min
        rev_starts = []
        rev_ends = []

        for i, length_m in enumerate(reversed_lengths, start=1):
            start_m = current
            end_m = current + length_m
            rev_starts.append(start_m)
            rev_ends.append(end_m)
            current = end_m

            if i in reversed_gap_after:
                current += reversed_gap_after[i]

        ranges_df["range_start_m"] = np.asarray(rev_starts[::-1])
        ranges_df["range_end_m"] = np.asarray(rev_ends[::-1])

    physical = ranges_df.sort_values("range_start_m").reset_index(drop=True)

    gap_rows = []
    for i in range(len(physical) - 1):
        left = physical.iloc[i]
        right = physical.iloc[i + 1]

        if right["range_start_m"] > left["range_end_m"]:
            gap_rows.append({
                "Gap_ID": len(gap_rows) + 1,
                "Previous_Range": int(left["Range"]),
                "Next_Range": int(right["Range"]),
                "gap_start_m": float(left["range_end_m"]),
                "gap_end_m": float(right["range_start_m"]),
                "gap_width_m": float(
                    right["range_start_m"] - left["range_end_m"]
                ),
                "gap_width_ft": float(
                    (right["range_start_m"] - left["range_end_m"]) / FT_TO_M
                )
            })

    return ranges_df, pd.DataFrame(gap_rows)


def direction_fraction(values, direction):
    """
    Fraction of consecutive slopes following the requested direction.
    direction = "down" or "up"
    """
    values = np.asarray(values, dtype=float)

    if len(values) < 2:
        return 0.0

    slopes = np.diff(values)

    if direction == "down":
        return float(np.mean(slopes <= 0))
    if direction == "up":
        return float(np.mean(slopes >= 0))

    raise ValueError("direction must be 'down' or 'up'")


def find_transition_valley(local_df, gap_start, gap_end):
    """
    Find the best valley separating the downward tail and upward tail.

    Returns:
        valley_local_position, diagnostics dictionary
    """
    work = local_df.copy().reset_index(drop=True)

    work["Yield_Smoothed"] = (
        work["Yield"]
        .rolling(
            window=SMOOTHING_WINDOW,
            center=True,
            min_periods=1
        )
        .median()
    )

    n = len(work)

    best = None

    # Prefer valleys from the start of the gap through the first observations
    # after the gap. This allows the lag minimum to occur slightly inside the
    # next geometrically defined block.
    candidate_positions = [
        i for i in range(n)
        if work.loc[i, "along"] >= gap_start
    ]

    for valley_pos in candidate_positions:
        left_start = max(0, valley_pos - MAX_POINTS_BEFORE_GAP + 1)
        right_end = min(n, valley_pos + MAX_POINTS_AFTER_GAP)

        left = work.loc[left_start:valley_pos, "Yield_Smoothed"].to_numpy()
        right = work.loc[valley_pos:right_end - 1, "Yield_Smoothed"].to_numpy()

        if len(left) < MIN_POINTS_EACH_SIDE:
            continue
        if len(right) < MIN_POINTS_EACH_SIDE:
            continue

        down_fraction = direction_fraction(left, "down")
        up_fraction = direction_fraction(right, "up")

        left_reference = float(np.nanmedian(left[:min(3, len(left))]))
        right_reference = float(np.nanmedian(right[-min(3, len(right)):]))
        valley_yield = float(work.loc[valley_pos, "Yield_Smoothed"])

        drop = left_reference - valley_yield
        rise = right_reference - valley_yield

        accepted = (
            down_fraction >= MIN_DOWNWARD_FRACTION
            and up_fraction >= MIN_UPWARD_FRACTION
            and drop >= MIN_DROP_BU_AC
            and rise >= MIN_RISE_BU_AC
        )

        # Larger score is better.
        score = (
            2.0 * down_fraction
            + 2.0 * up_fraction
            + 0.03 * max(drop, 0)
            + 0.03 * max(rise, 0)
            - 0.002 * abs(work.loc[valley_pos, "along"] - gap_end)
        )

        candidate = {
            "valley_pos": valley_pos,
            "accepted": accepted,
            "score": score,
            "down_fraction": down_fraction,
            "up_fraction": up_fraction,
            "drop": drop,
            "rise": rise,
            "valley_yield_smoothed": valley_yield
        }

        if accepted and (best is None or candidate["score"] > best["score"]):
            best = candidate

    if best is not None:
        best["method"] = "Trend pattern detected"
        return best["valley_pos"], best, work

    if not USE_FALLBACK_MINIMUM:
        return None, {
            "method": "No accepted transition",
            "accepted": False
        }, work

    # Fallback search region:
    # all points in the gap plus up to MAX_POINTS_AFTER_GAP after it.
    gap_or_after = work[work["along"] >= gap_start].copy()

    if gap_or_after.empty:
        return None, {
            "method": "No points available",
            "accepted": False
        }, work

    after_gap_positions = work.index[work["along"] >= gap_end].tolist()

    if after_gap_positions:
        first_after = after_gap_positions[0]
        fallback_end = min(
            n - 1,
            first_after + MAX_POINTS_AFTER_GAP - 1
        )
    else:
        fallback_end = n - 1

    fallback_candidates = work.loc[
        (work.index <= fallback_end)
        & (work["along"] >= gap_start)
    ]

    if fallback_candidates.empty:
        return None, {
            "method": "No fallback candidate",
            "accepted": False
        }, work

    valley_pos = int(fallback_candidates["Yield_Smoothed"].idxmin())

    diagnostics = {
        "method": "Fallback minimum",
        "accepted": False,
        "score": np.nan,
        "down_fraction": np.nan,
        "up_fraction": np.nan,
        "drop": np.nan,
        "rise": np.nan,
        "valley_yield_smoothed": float(
            work.loc[valley_pos, "Yield_Smoothed"]
        )
    }

    return valley_pos, diagnostics, work


def find_recovery_point(work, valley_pos, gap_id, row_id, gap_end):
    """
    Find the first sustained upward recovery after the detected valley.

    The returned position is the first observation assigned to the next block.
    Points before it remain assigned to the previous block.

    A recovery candidate is accepted when:
      1. the smoothed yield rises by at least MIN_RECOVERY_RISE_BU_AC from
         the valley, and
      2. the following RECOVERY_WINDOW_POINTS observations are generally
         increasing.
    """
    if valley_pos is None:
        return None, {
            "Recovery_Method": "No valley available",
            "Recovery_Upward_Fraction": np.nan,
            "Recovery_Rise_bu_ac": np.nan
        }

    n = len(work)
    valley_yield = float(work.loc[valley_pos, "Yield_Smoothed"])

    # Search from the observation immediately after the valley.
    # First use the gap-level default
    minimum_tail_points = MIN_POINTS_AFTER_VALLEY_BY_GAP.get(
        int(gap_id),
        MIN_POINTS_AFTER_VALLEY_BEFORE_RECOVERY
    )
    
    # Then apply a Row × Gap override when one is defined
    minimum_tail_points = MIN_POINTS_AFTER_VALLEY_BY_ROW_GAP.get(
        (int(row_id), int(gap_id)),
        minimum_tail_points
    )
    
    first_recovery_candidate = (
        valley_pos
        + 1
        + minimum_tail_points
    )
    
    # Only a point physically inside the gap can define how gap points
    # are divided between the previous and next blocks.
    recovery_candidate_positions = [
        pos
        for pos in range(first_recovery_candidate, n)
        if float(work.loc[pos, "along"]) < float(gap_end)
    ]
    
    for recovery_pos in recovery_candidate_positions:
        window_end = min(
            n,
            recovery_pos + RECOVERY_WINDOW_POINTS
        )

        recovery_window = (
            work.loc[
                recovery_pos:window_end - 1,
                "Yield_Smoothed"
            ]
            .to_numpy()
        )

        if len(recovery_window) < 2:
            continue

        upward_fraction = direction_fraction(
            recovery_window,
            "up"
        )

        rise_from_valley = (
            float(work.loc[recovery_pos, "Yield_Smoothed"])
            - valley_yield
        )

        if (
            upward_fraction >= MIN_RECOVERY_UPWARD_FRACTION
            and rise_from_valley >= MIN_RECOVERY_RISE_BU_AC
        ):
            return recovery_pos, {
                "Recovery_Method": "Sustained upward recovery",
                "Recovery_Upward_Fraction": upward_fraction,
                "Recovery_Rise_bu_ac": rise_from_valley
            }

    # Fallback: move a small number of observations beyond the valley into
    # the previous block, then begin the next block.
    inside_gap_positions = [
        pos
        for pos in range(valley_pos + 1, n)
        if float(work.loc[pos, "along"]) < float(gap_end)
    ]
    
    desired_fallback_pos = (
        valley_pos
        + 1
        + minimum_tail_points
    )
    
    eligible_fallback_positions = [
        pos
        for pos in inside_gap_positions
        if pos >= desired_fallback_pos
    ]
    
    if eligible_fallback_positions:
        fallback_pos = eligible_fallback_positions[0]
    
    elif inside_gap_positions:
        # If the requested position is unavailable, use the final point
        # inside the gap as the beginning of the next block.
        fallback_pos = inside_gap_positions[-1]
    
    else:
        # No observation remains inside the gap after the valley.
        fallback_pos = valley_pos

    return fallback_pos, {
        "Recovery_Method": "Fallback after valley",
        "Recovery_Upward_Fraction": np.nan,
        "Recovery_Rise_bu_ac": (
            float(work.loc[fallback_pos, "Yield_Smoothed"])
            - valley_yield
        )
    }



def get_explicit_gap_boundary(
    row_df,
    row_id,
    gap_id,
    gap_start,
    gap_end
):
    """
    Return an explicit boundary when a Row × Gap correction is defined.

    The correction specifies how many FINAL observations inside the gap
    belong to the next block.

    Returns
    -------
    boundary : float or None
        The along-coordinate of the first point assigned to the next block.
        None means that automatic valley/recovery logic should be used.
    number_to_next : int or None
        Number of final gap points explicitly assigned to the next block.
    """
    key = (int(row_id), int(gap_id))

    if key not in LAST_GAP_POINTS_TO_NEXT_BY_ROW_GAP:
        return None, None

    number_to_next = int(
        LAST_GAP_POINTS_TO_NEXT_BY_ROW_GAP[key]
    )

    if number_to_next < 0:
        raise ValueError(
            f"LAST_GAP_POINTS_TO_NEXT_BY_ROW_GAP[{key}] must be >= 0."
        )

    gap_points = (
        row_df[
            (row_df["along"] >= gap_start)
            & (row_df["along"] < gap_end)
        ]
        .sort_values("along")
        .copy()
    )

    if gap_points.empty:
        return float(gap_end), number_to_next

    if number_to_next == 0:
        # Every point in the gap remains with the previous block.
        return float(gap_end), number_to_next

    number_to_next = min(number_to_next, len(gap_points))

    # First point among the final N observations in the gap.
    boundary = float(
        gap_points.iloc[-number_to_next]["along"]
    )

    return boundary, number_to_next


def assign_original_ranges(points, ranges_df):
    """Assign geometric block labels and identify gap points."""
    out = points.copy()

    out["Original_Range"] = pd.Series(
        pd.NA,
        index=out.index,
        dtype="Int64"
    )

    for _, row in ranges_df.iterrows():
        range_id = int(row["Range"])
        start_m = float(row["range_start_m"])
        end_m = float(row["range_end_m"])

        mask = (
            (out["along"] >= start_m)
            & (out["along"] < end_m)
        )

        out.loc[mask, "Original_Range"] = range_id

    out["Original_Location"] = np.where(
        out["Original_Range"].notna(),
        "Block",
        "Gap or outside layout"
    )

    return out


def analyze_all_transitions(points, ranges_df, gaps_df):
    """
    Detect one transition valley for every Row x Gap and create adjusted labels.
    """
    assigned = assign_original_ranges(points, ranges_df)

    assigned["Adjusted_Range"] = assigned["Original_Range"].copy()
    assigned["Assignment_Source"] = np.where(
        assigned["Original_Range"].notna(),
        "Original block",
        "Not assigned yet"
    )

    assigned["Transition_Gap_ID"] = pd.Series(
        pd.NA,
        index=assigned.index,
        dtype="Int64"
    )

    assigned["_point_id"] = np.arange(len(assigned))

    transition_rows = []
    detection_windows = []

    for row_id in sorted(assigned["Row"].unique()):
        row_df = (
            assigned[assigned["Row"] == row_id]
            .sort_values("along")
            .copy()
        )

        for _, gap in gaps_df.iterrows():
            gap_id = int(gap["Gap_ID"])
            previous_range = int(gap["Previous_Range"])
            next_range = int(gap["Next_Range"])
            gap_start = float(gap["gap_start_m"])
            gap_end = float(gap["gap_end_m"])

            before = row_df[row_df["along"] < gap_start].tail(
                MAX_POINTS_BEFORE_GAP
            )

            inside = row_df[
                (row_df["along"] >= gap_start)
                & (row_df["along"] < gap_end)
            ]

            after = row_df[row_df["along"] >= gap_end].head(
                MAX_POINTS_AFTER_GAP
            )

            local = (
                pd.concat([before, inside, after], axis=0)
                .drop_duplicates(subset="_point_id")
                .sort_values("along")
                .reset_index(drop=True)
            )

            if local.empty:
                transition_rows.append({
                    "Row": row_id,
                    "Gap_ID": gap_id,
                    "Previous_Range": previous_range,
                    "Next_Range": next_range,
                    "Detection_Method": "No local points",
                    "Valley_Along_m": np.nan,
                    "Valley_Yield": np.nan,
                    "Points_In_Gap": 0,
                    "Points_Reassigned_To_Previous": 0,
                    "Points_Assigned_To_Next_From_Gap": 0,
                    "Points_From_Next_Block_Reassigned_Back": 0
                })
                continue

            valley_pos, diagnostics, local_smoothed = find_transition_valley(
                local_df=local,
                gap_start=gap_start,
                gap_end=gap_end
            )

            if valley_pos is None:
                valley_along = gap_end
                valley_yield = np.nan
                recovery_pos = None
                recovery_along = gap_end
                recovery_yield = np.nan
                recovery_diagnostics = {
                    "Recovery_Method": "No valley; geometric gap end used",
                    "Recovery_Upward_Fraction": np.nan,
                    "Recovery_Rise_bu_ac": np.nan
                }
            else:
                valley_along = float(
                    local_smoothed.loc[valley_pos, "along"]
                )
                valley_yield = float(
                    local_smoothed.loc[valley_pos, "Yield"]
                )

                recovery_pos, recovery_diagnostics = find_recovery_point(
                    work=local_smoothed,
                    valley_pos=valley_pos,
                    gap_id=gap_id,
                    row_id=row_id,
                    gap_end=gap_end
                )

                recovery_along = float(
                    local_smoothed.loc[recovery_pos, "along"]
                )
                recovery_yield = float(
                    local_smoothed.loc[recovery_pos, "Yield"]
                )

            # -----------------------------------------------------------------
            # Select the boundary between previous and next blocks.
            #
            # Priority:
            #   1. Explicit Row × Gap final-point correction
            #   2. Automatic valley boundary
            #   3. Automatic recovery boundary
            # -----------------------------------------------------------------
            explicit_boundary, explicit_points_to_next = (
                get_explicit_gap_boundary(
                    row_df=row_df,
                    row_id=row_id,
                    gap_id=gap_id,
                    gap_start=gap_start,
                    gap_end=gap_end
                )
            )

            if explicit_boundary is not None:
                previous_boundary = float(explicit_boundary)
                boundary_method = (
                    "Explicit final-gap-point override"
                )

            elif TRANSITION_BOUNDARY_MODE == "valley":
                previous_boundary = float(
                    np.clip(
                        valley_along,
                        gap_start,
                        gap_end
                    )
                )
                boundary_method = "Detected valley"

            elif TRANSITION_BOUNDARY_MODE == "recovery":
                previous_boundary = float(
                    np.clip(
                        recovery_along,
                        gap_start,
                        gap_end
                    )
                )
                boundary_method = "Detected recovery"

            else:
                raise ValueError(
                    "TRANSITION_BOUNDARY_MODE must be either "
                    "'valley' or 'recovery'."
                )
            
            previous_transition = (
                (assigned["Row"] == row_id)
                & (assigned["along"] >= gap_start)
                & (assigned["along"] < previous_boundary)
            )

            assigned.loc[
                previous_transition,
                "Adjusted_Range"
            ] = previous_range

            assigned.loc[
                previous_transition,
                "Assignment_Source"
            ] = "Previous block"

            assigned.loc[
                previous_transition,
                "Transition_Gap_ID"
            ] = gap_id

            # The recovery point and all remaining gap points belong to the
            # next block. Points already geometrically inside the next block
            # remain assigned there.
            # Remaining points in the physical gap go to the next block.
            next_transition = (
                (assigned["Row"] == row_id)
                & (assigned["along"] >= previous_boundary)
                & (assigned["along"] < gap_end)
            )

            assigned.loc[
                next_transition,
                "Adjusted_Range"
            ] = next_range

            assigned.loc[
                next_transition,
                "Assignment_Source"
            ] = "Next block"

            assigned.loc[
                next_transition,
                "Transition_Gap_ID"
            ] = gap_id
            
            # -------------------------------------------------------------------------
            # OPTIONAL EXPLICIT CORRECTION:
            # Move the first N points that are already geometrically inside the
            # next range back to the previous block.
            # -------------------------------------------------------------------------
            
            move_back_key = (
                int(row_id),
                int(gap_id)
            )
            
            number_to_move_back = int(
                FIRST_NEXT_BLOCK_POINTS_TO_PREVIOUS_BY_ROW_GAP.get(
                    move_back_key,
                    0
                )
            )
            
            if number_to_move_back < 0:
                raise ValueError(
                    "FIRST_NEXT_BLOCK_POINTS_TO_PREVIOUS_BY_ROW_GAP"
                    f"[{move_back_key}] must be >= 0."
                )
            
            if number_to_move_back > 0:
            
                # Select only points that were originally geometrically located
                # inside the immediate next range.
                next_range_points = (
                    assigned[
                        (assigned["Row"] == row_id)
                        & (assigned["Original_Range"] == next_range)
                    ]
                    .sort_values("along")
                    .head(number_to_move_back)
                    .copy()
                )
            
                points_to_move_back = next_range_points.index
            
                assigned.loc[
                    points_to_move_back,
                    "Adjusted_Range"
                ] = previous_range
            
                assigned.loc[
                    points_to_move_back,
                    "Assignment_Source"
                ] = "Previous block"
            
                assigned.loc[
                    points_to_move_back,
                    "Transition_Gap_ID"
                ] = gap_id
            
                next_block_reassigned_back = int(
                    len(points_to_move_back)
                )
            
            else:
                next_block_reassigned_back = 0

            points_in_gap = int(
                (
                    (row_df["along"] >= gap_start)
                    & (row_df["along"] < gap_end)
                ).sum()
            )

            reassigned_previous = int(
                (
                    (row_df["along"] >= gap_start)
                    & (row_df["along"] < previous_boundary)
                ).sum()
            )
            
            assigned_next_from_gap = int(
                (
                    (row_df["along"] >= previous_boundary)
                    & (row_df["along"] < gap_end)
                ).sum()
            )

            transition_rows.append({
                "Row": row_id,
                "Gap_ID": gap_id,
                "Previous_Range": previous_range,
                "Next_Range": next_range,
                "Gap_Start_m": gap_start,
                "Gap_End_m": gap_end,
                "Detection_Method": diagnostics.get("method"),
                "Pattern_Accepted": diagnostics.get("accepted"),
                "Downward_Fraction": diagnostics.get("down_fraction"),
                "Upward_Fraction": diagnostics.get("up_fraction"),
                "Detected_Drop_bu_ac": diagnostics.get("drop"),
                "Detected_Rise_bu_ac": diagnostics.get("rise"),
                "Valley_Along_m": valley_along,
                "Valley_Yield": valley_yield,
                "Valley_Yield_Smoothed": diagnostics.get(
                    "valley_yield_smoothed"
                ),
                "Recovery_Along_m": recovery_along,
                "Recovery_Yield": recovery_yield,
                "Recovery_Method": recovery_diagnostics.get(
                    "Recovery_Method"
                ),
                "Recovery_Upward_Fraction": recovery_diagnostics.get(
                    "Recovery_Upward_Fraction"
                ),
                "Recovery_Rise_bu_ac": recovery_diagnostics.get(
                    "Recovery_Rise_bu_ac"
                ),
                "Boundary_Method": boundary_method,
                "Boundary_Along_m": previous_boundary,
                "Explicit_Last_Gap_Points_To_Next":
                    explicit_points_to_next,
                "Points_In_Gap": points_in_gap,
                "Points_Reassigned_To_Previous": reassigned_previous,
                "Points_Assigned_To_Next_From_Gap":
                    assigned_next_from_gap,
                "Points_From_Next_Block_Reassigned_Back":
                    next_block_reassigned_back,
                "Points_From_Next_Block_Reassigned_Back":
                    next_block_reassigned_back
            })

            local_smoothed["Row"] = row_id
            local_smoothed["Gap_ID"] = gap_id
            local_smoothed["Detected_Valley_Along_m"] = valley_along
            local_smoothed["Detected_Recovery_Along_m"] = recovery_along
            detection_windows.append(local_smoothed)

    transition_summary = pd.DataFrame(transition_rows)

    if detection_windows:
        detection_windows_df = pd.concat(
            detection_windows,
            ignore_index=True
        )
    else:
        detection_windows_df = pd.DataFrame()

    assigned["Adjusted_Range"] = assigned["Adjusted_Range"].astype("Int64")

    return assigned, transition_summary, detection_windows_df



def extend_last_physical_block(assigned):
    """
    Extend the last physical block separately for each row.

    For the current layout:
        last physical block = Ranges 10-12
        start = first point assigned to Range 10 in that row
        length = Range 10 + Range 11 + Range 12

    Points after the original Range 9 boundary are included up to the known
    total block length. Newly included points are assigned to the final range
    number so downstream grouping places them in the last physical block.
    """
    out = assigned.copy()

    if not GAP_AFTER_FT:
        raise ValueError(
            "GAP_AFTER_FT is empty, so the first range of the last physical "
            "block cannot be identified automatically."
        )

    first_range_last_block = max(int(k) for k in GAP_AFTER_FT.keys()) + 1
    last_range = len(RANGE_LENGTHS_FT)

    if first_range_last_block > last_range:
        raise ValueError(
            "The first range of the last physical block is greater than the "
            "number of range lengths provided."
        )

    last_block_length_ft = float(
        np.sum(RANGE_LENGTHS_FT[first_range_last_block - 1:last_range])
    )
    last_block_length_m = last_block_length_ft * FT_TO_M

    out["Last_Block_Adjusted"] = False

    summary_rows = []

    for row_id in sorted(out["Row"].dropna().astype(int).unique()):
        row_mask = out["Row"] == row_id

        # Use the first point already assigned to the first range
        # of the final physical block.
        first_range_points = out[
            row_mask
            & (out["Adjusted_Range"] == first_range_last_block)
        ].sort_values("along")

        if first_range_points.empty:
            summary_rows.append({
                "Row": row_id,
                "First_Range_Last_Block": first_range_last_block,
                "Last_Range": last_range,
                "Last_Block_Length_ft": last_block_length_ft,
                "Detected_Start_Along_m": np.nan,
                "Adjusted_End_Along_m": np.nan,
                "Newly_Included_Point_Count": 0,
                "Status": "No point assigned to first range of last block"
            })
            continue

        detected_start = float(first_range_points.iloc[0]["along"])
        adjusted_end = detected_start + last_block_length_m

        last_block_interval = (
            row_mask
            & (out["along"] >= detected_start)
            & (out["along"] <= adjusted_end)
        )

        # Only assign points that are currently unassigned. Existing Range
        # 7, 8, and 9 labels are preserved.
        newly_included = (
            last_block_interval
            & out["Adjusted_Range"].isna()
        )

        out.loc[newly_included, "Adjusted_Range"] = last_range
        out.loc[newly_included, "Assignment_Source"] = "Last block extension"
        out.loc[newly_included, "Last_Block_Adjusted"] = True

        summary_rows.append({
            "Row": row_id,
            "First_Range_Last_Block": first_range_last_block,
            "Last_Range": last_range,
            "Last_Block_Length_ft": last_block_length_ft,
            "Detected_Start_Along_m": detected_start,
            "Adjusted_End_Along_m": adjusted_end,
            "Newly_Included_Point_Count": int(newly_included.sum()),
            "Status": "Adjusted"
        })

    out["Adjusted_Range"] = out["Adjusted_Range"].astype("Int64")

    return out, pd.DataFrame(summary_rows)

def create_block_summary(assigned, ranges_df):
    """Create original and adjusted block summaries."""
    all_rows = sorted(assigned["Row"].unique())
    all_ranges = sorted(ranges_df["Range"].astype(int).unique())

    full = pd.MultiIndex.from_product(
        [all_rows, all_ranges],
        names=["Row", "Range"]
    ).to_frame(index=False)

    original = (
        assigned
        .dropna(subset=["Original_Range"])
        .groupby(["Row", "Original_Range"])["Yield"]
        .agg(
            Original_Block_Point_Count="count",
            Original_Average_Yield="mean",
            Original_Yield_Std_Dev="std"
        )
        .reset_index()
        .rename(columns={"Original_Range": "Range"})
    )

    adjusted = (
        assigned
        .dropna(subset=["Adjusted_Range"])
        .groupby(["Row", "Adjusted_Range"])["Yield"]
        .agg(
            Adjusted_Total_Point_Count="count",
            Adjusted_Average_Yield="mean",
            Adjusted_Yield_Std_Dev="std"
        )
        .reset_index()
        .rename(columns={"Adjusted_Range": "Range"})
    )

    added = (
        assigned[
            assigned["Adjusted_Range"].notna()
            & (
                assigned["Original_Range"].isna()
                | (
                    assigned["Original_Range"]
                    != assigned["Adjusted_Range"]
                )
            )
        ]
        .groupby(["Row", "Adjusted_Range"])["Yield"]
        .agg(
            Added_or_Reassigned_Point_Count="count",
            Added_or_Reassigned_Average_Yield="mean"
        )
        .reset_index()
        .rename(columns={"Adjusted_Range": "Range"})
    )

    summary = (
        full
        .merge(original, on=["Row", "Range"], how="left")
        .merge(adjusted, on=["Row", "Range"], how="left")
        .merge(added, on=["Row", "Range"], how="left")
        .sort_values(["Row", "Range"])
        .reset_index(drop=True)
    )

    count_cols = [
        "Original_Block_Point_Count",
        "Adjusted_Total_Point_Count",
        "Added_or_Reassigned_Point_Count"
    ]

    summary[count_cols] = summary[count_cols].fillna(0).astype(int)

    summary[
        ["Original_Yield_Std_Dev", "Adjusted_Yield_Std_Dev"]
    ] = summary[
        ["Original_Yield_Std_Dev", "Adjusted_Yield_Std_Dev"]
    ].fillna(0)

    summary["Average_Yield_Change"] = (
        summary["Adjusted_Average_Yield"]
        - summary["Original_Average_Yield"]
    )

    summary["Percent_Average_Yield_Change"] = np.where(
        summary["Original_Average_Yield"].notna()
        & (summary["Original_Average_Yield"] != 0),
        100
        * summary["Average_Yield_Change"]
        / summary["Original_Average_Yield"],
        np.nan
    )

    return summary


def create_row_count_summary(assigned):
    """Count all points by row and assignment status."""
    rows = []

    for row_id, group in assigned.groupby("Row"):
        total = len(group)
        original_block = int(group["Original_Range"].notna().sum())
        original_gap_or_outside = int(group["Original_Range"].isna().sum())
        adjusted = int(group["Adjusted_Range"].notna().sum())
        changed = int(
            (
                group["Original_Range"].fillna(-999)
                != group["Adjusted_Range"].fillna(-999)
            ).sum()
        )

        rows.append({
            "Row": int(row_id),
            "Original_Block_Point_Count": original_block,
            "Original_Gap_or_Outside_Point_Count": original_gap_or_outside,
            "Total_Yield_Point_Count": total,
            "Adjusted_Assigned_Point_Count": adjusted,
            "Points_With_Changed_Assignment": changed,
            "All_Points_Kept_Check": adjusted == total
        })

    return pd.DataFrame(rows).sort_values("Row").reset_index(drop=True)


def save_figures(assigned, gaps_df):
    figure_dir = os.path.join(OUTPUT_DIR, "Row figures")
    os.makedirs(figure_dir, exist_ok=True)

    for row_id in sorted(assigned["Row"].unique()):
        row_df = (
            assigned[assigned["Row"] == row_id]
            .sort_values("along")
            .copy()
        )

        original = row_df[
            row_df["Assignment_Source"] == "Original block"
        ]

        previous = row_df[
            row_df["Assignment_Source"] == "Previous block"
        ]

        next_block = row_df[
            row_df["Assignment_Source"] == "Next block"
        ]

        last_extension = row_df[
            row_df["Assignment_Source"] == "Last block extension"
        ]

        fig, ax = plt.subplots(figsize=(14, 5.5))

        ax.scatter(
            original["along"],
            original["Yield"],
            s=22,
            alpha=0.75,
            label="Original block points"
        )

        ax.scatter(
            previous["along"],
            previous["Yield"],
            s=46,
            marker="x",
            linewidths=1.6,
            label="Previous block"
        )

        ax.scatter(
            next_block["along"],
            next_block["Yield"],
            s=42,
            marker="^",
            alpha=0.85,
            label="Next block"
        )

        ax.scatter(
            last_extension["along"],
            last_extension["Yield"],
            s=40,
            marker="s",
            alpha=0.85,
            label="Last block extension"
        )

        for _, gap in gaps_df.iterrows():
            gap_start = gap["gap_start_m"]
            gap_end = gap["gap_end_m"]

            ax.axvspan(
                gap_start,
                gap_end,
                facecolor="none",
                edgecolor="red",
                linewidth=2
            )

            ax.text(
                (gap_start + gap_end) / 2,
                0.98,
                f'{gap["gap_width_ft"]:.0f} ft',
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                color="red",
                fontsize=10
            )

        ax.set_xlabel("Distance along pass (m)")
        ax.set_ylabel("Yield (bu/acre)")
        ax.set_title(f"Gap Point Assignment — Row {row_id}")

        ax.grid(True, alpha=0.25)

        # Put legend outside the data region
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=True
        )

        plt.tight_layout()

        output_file = os.path.join(
            figure_dir,
            f"Gap_Assignment_Row_{row_id}.png"
        )

        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {output_file}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_POINT_FILE):
        raise FileNotFoundError(
            "\nThe required point-level file was not found:\n"
            f"{INPUT_POINT_FILE}\n\n"
            "Your original script saves block summaries and figures, but it "
            "does not save merged_df. Add these lines immediately after "
            "Step 8.6, rerun the original script once, and then run this "
            "analysis script:\n\n"
            "point_file = os.path.join(\n"
            "    base_output_dir,\n"
            "    'yield_points_with_row_along.csv'\n"
            ")\n"
            "merged_df.to_csv(point_file, index=False)\n"
            "print(f'Saved point-level data: {point_file}')\n"
        )

    points = pd.read_csv(INPUT_POINT_FILE)
    points.columns = points.columns.astype(str).str.strip()

    required = ["Row", "along", "Yield"]
    missing = [col for col in required if col not in points.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(points.columns)}"
        )

    for col in ["Row", "along", "Yield"]:
        points[col] = pd.to_numeric(points[col], errors="coerce")

    points = points.dropna(
        subset=["Row", "along", "Yield"]
    ).copy()

    points["Row"] = points["Row"].astype(int)

    # Keep a permanent unique ID so every input point can be verified.
    points["Yield_Point_ID"] = np.arange(1, len(points) + 1)

    along_min = float(points["along"].min())

    ranges_df, gaps_df = build_layout(along_min)

    assigned, transition_summary, detection_windows = (
        analyze_all_transitions(
            points=points,
            ranges_df=ranges_df,
            gaps_df=gaps_df
        )
    )

    if ADJUST_LAST_PHYSICAL_BLOCK:
        assigned, last_block_adjustment_summary = extend_last_physical_block(
            assigned
        )
    else:
        last_block_adjustment_summary = pd.DataFrame()

    block_summary = create_block_summary(
        assigned=assigned,
        ranges_df=ranges_df
    )

    row_summary = create_row_count_summary(assigned)

    # Final verification: every valid yield point must have an adjusted block.
    unassigned = assigned["Adjusted_Range"].isna().sum()

    if unassigned > 0:
        print(
            f"WARNING: {unassigned} point(s) are outside the complete "
            "defined experimental layout and remain unassigned."
        )

    assigned.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "point_level_pattern_reassignment.csv"
        ),
        index=False
    )

    transition_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "transition_detection_summary.csv"
        ),
        index=False
    )

    block_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "block_yield_before_after_pattern_reassignment.csv"
        ),
        index=False
    )

    row_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "row_point_count_summary.csv"
        ),
        index=False
    )

    ranges_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "range_intervals_used.csv"
        ),
        index=False
    )

    gaps_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "gap_intervals_used.csv"
        ),
        index=False
    )

    if not last_block_adjustment_summary.empty:
        last_block_adjustment_summary.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "last_physical_block_adjustment_summary.csv"
            ),
            index=False
        )

    if not detection_windows.empty:
        detection_windows.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "local_transition_detection_windows.csv"
            ),
            index=False
        )

    if SAVE_FIGURES:
        save_figures(
            assigned=assigned,
            gaps_df=gaps_df
        )

    print("\nAnalysis completed.")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nRow point-count summary:")
    print(row_summary.to_string(index=False))

    print("\nTransition summary:")
    print(transition_summary.to_string(index=False))

    if not last_block_adjustment_summary.empty:
        print("\nLast physical block adjustment summary:")
        print(last_block_adjustment_summary.to_string(index=False))

    print("\nBlock summary preview:")
    print(block_summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()