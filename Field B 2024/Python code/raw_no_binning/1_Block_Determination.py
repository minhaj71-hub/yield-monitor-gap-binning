import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from sklearn.cluster import KMeans

os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================
base_output_dir = os.path.join("Python code", "raw_no_binning", "Outputs")
os.makedirs(base_output_dir, exist_ok=True)

print(f"Output directory ready: {os.path.abspath(base_output_dir)}")

# ============================================================
# USER INPUTS
# ============================================================
csv_file = r"Yield monitor data/Cleaned Data - All Points.csv"
raw_txt_file = r"Raw Data - Field B 2024.txt"

save_fig = True
output_fig = os.path.join(base_output_dir, "plot_blocks_overlay_11x12_no_reassignment.png")

# ============================================================
# FIELD LAYOUT
# ============================================================
expected_rows = 11
range_lengths_ft = [50] * 12

gap_after_ft = {
    3: 25,
    6: 40,
    9: 80
}

row_width_factor = 1.00

reverse_row_order = True
reverse_range_order = False

# ============================================================
# EXPECTED CLEANED DATA HEADER
# ============================================================
expected_header = [
    "UTM_Easting", "UTM_Northing", "Latitude", "Longitude",
    "Yield", "Moisture", "Swath_Width", "Trvl_Dstnc",
    "Grain_Flow", "Interval", "Trnsct_Nmbr", "GPS_Time",
    "UTM_Zone", "RmCode"
]

# ============================================================
# LOAD CLEANED DATA
# ============================================================
df = pd.read_csv(csv_file)
df.columns = df.columns.astype(str).str.strip()

if list(df.columns) != expected_header:
    print("Header not matching. Re-reading file and assigning header...")

    df = pd.read_csv(csv_file, header=None)

    if df.shape[1] != len(expected_header):
        raise ValueError(
            f"Column mismatch: File has {df.shape[1]} columns, "
            f"but expected {len(expected_header)}."
        )

    df.columns = expected_header
else:
    print("Header detected correctly.")

required_cols = ["UTM_Easting", "UTM_Northing"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in cleaned CSV.")

df = df[required_cols].dropna().copy()

df["x"] = df["UTM_Easting"].astype(float)
df["y"] = df["UTM_Northing"].astype(float)

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)

    if n == 0:
        raise ValueError("Zero-length vector encountered.")

    return v / n


def perp_vector(v):
    return np.array([-v[1], v[0]])


def project_points(points_xy, origin, axis_unit):
    return (points_xy - origin) @ axis_unit


def make_rectangle(center_cross, start_along, end_along, width,
                   origin, along_unit, cross_unit):

    half_w = width / 2.0

    p1 = origin + along_unit * start_along + cross_unit * (center_cross - half_w)
    p2 = origin + along_unit * end_along   + cross_unit * (center_cross - half_w)
    p3 = origin + along_unit * end_along   + cross_unit * (center_cross + half_w)
    p4 = origin + along_unit * start_along + cross_unit * (center_cross + half_w)

    return np.vstack([p1, p2, p3, p4])

# ============================================================
# CONVERT RANGE LENGTHS TO METERS
# ============================================================
FT_TO_M = 0.3048

range_lengths_m = np.array(range_lengths_ft, dtype=float) * FT_TO_M
gap_after_m = {k: v * FT_TO_M for k, v in gap_after_ft.items()}

# ============================================================
# STEP 1: ESTIMATE DOMINANT HARVEST DIRECTION
# ============================================================
pts_xy = df[["x", "y"]].values
pts_centered = pts_xy - pts_xy.mean(axis=0)

cov = np.cov(pts_centered.T)
eigvals, eigvecs = np.linalg.eigh(cov)

along_unit = eigvecs[:, np.argmax(eigvals)]
along_unit = unit_vector(along_unit)

if along_unit[1] < 0:
    along_unit = -along_unit

cross_unit = unit_vector(perp_vector(along_unit))

# ============================================================
# STEP 2: DEFINE LOCAL FIELD COORDINATES
# ============================================================
origin = np.array([df["x"].mean(), df["y"].mean()])
pts = df[["x", "y"]].values

df["along"] = project_points(pts, origin, along_unit)
df["cross"] = project_points(pts, origin, cross_unit)

# ============================================================
# STEP 3: DETECT 11 TRANSECTS USING K-MEANS
# ============================================================
cross_values = df["cross"].values.reshape(-1, 1)

kmeans = KMeans(
    n_clusters=expected_rows,
    random_state=42,
    n_init=10
)

df["row_cluster"] = kmeans.fit_predict(cross_values)

row_centers = (
    df.groupby("row_cluster")["cross"]
    .median()
    .reset_index()
    .rename(columns={"cross": "cross_center"})
    .sort_values("cross_center")
    .reset_index(drop=True)
)

if reverse_row_order:
    row_centers = row_centers.sort_values(
        "cross_center",
        ascending=False
    ).reset_index(drop=True)
else:
    row_centers = row_centers.sort_values(
        "cross_center",
        ascending=True
    ).reset_index(drop=True)

row_centers["row_id"] = np.arange(1, len(row_centers) + 1)

print("Detected 11 transect centers:")
print(row_centers[["row_id", "cross_center"]])

cross_vals = np.sort(row_centers["cross_center"].values)

if len(cross_vals) > 1:
    spacings = np.diff(cross_vals)
    typical_spacing = np.median(spacings)
else:
    typical_spacing = 1.0

row_width = typical_spacing * row_width_factor

print(f"Estimated row width: {row_width:.2f} m")

# ============================================================
# STEP 4: DEFINE RANGE BREAKS WITH GAPS
# ============================================================
along_min = df["along"].min()
along_max = df["along"].max()

field_length_data = along_max - along_min
total_plot_length = range_lengths_m.sum()
total_gap_length = sum(gap_after_m.values())
total_defined_length = total_plot_length + total_gap_length

print(f"Data length along harvest direction: {field_length_data:.2f} m")
print(f"Sum of plot lengths only:            {total_plot_length:.2f} m")
print(f"Sum of blank-strip gaps:             {total_gap_length:.2f} m")
print(f"Total defined length (plots+gaps):   {total_defined_length:.2f} m")

current_pos = along_min
range_starts = []
range_ends = []

for i, L in enumerate(range_lengths_m, start=1):
    start_i = current_pos
    end_i = start_i + L

    range_starts.append(start_i)
    range_ends.append(end_i)

    current_pos = end_i

    if i in gap_after_m:
        current_pos += gap_after_m[i]

range_starts = np.array(range_starts)
range_ends = np.array(range_ends)

if reverse_range_order:
    rev_lengths = range_lengths_m[::-1]

    rev_gap_after_m = {
        3: gap_after_m[9],
        6: gap_after_m[6],
        9: gap_after_m[3]
    }

    current_pos = along_max - total_defined_length
    rev_starts = []
    rev_ends = []

    for i, L in enumerate(rev_lengths, start=1):
        s = current_pos
        e = s + L

        rev_starts.append(s)
        rev_ends.append(e)

        current_pos = e

        if i in rev_gap_after_m:
            current_pos += rev_gap_after_m[i]

    range_starts = np.array(rev_starts[::-1])
    range_ends = np.array(rev_ends[::-1])

# ============================================================
# STEP 5: CREATE RECTANGULAR BLOCKS
# ============================================================
blocks = []
block_info = []

for _, row in row_centers.iterrows():
    row_id = int(row["row_id"])
    center_cross = row["cross_center"]

    for r_idx, (a0, a1) in enumerate(zip(range_starts, range_ends), start=1):
        corners = make_rectangle(
            center_cross=center_cross,
            start_along=a0,
            end_along=a1,
            width=row_width,
            origin=origin,
            along_unit=along_unit,
            cross_unit=cross_unit
        )

        blocks.append(corners)

        block_info.append({
            "Row": row_id,
            "Range": r_idx,
            "along_start_m": a0,
            "along_end_m": a1,
            "cross_center_m": center_cross
        })

blocks_df = pd.DataFrame(block_info)

# ============================================================
# STEP 6: PLOT RAW POINTS + BLOCKS
# ============================================================
fig, ax = plt.subplots(figsize=(10, 14))

ax.scatter(
    df["x"],
    df["y"],
    s=8,
    c="black",
    alpha=0.55,
    label="Raw yield points"
)

patches = [Polygon(poly, closed=True) for poly in blocks]

pc = PatchCollection(
    patches,
    facecolor="none",
    edgecolor="red",
    linewidth=1.2,
    alpha=0.9
)

ax.add_collection(pc)

for poly, info in zip(blocks, block_info):
    center = poly.mean(axis=0)

    ax.text(
        center[0],
        center[1],
        f"R{info['Row']}-G{info['Range']}",
        fontsize=6,
        ha="center",
        va="center",
        color="blue"
    )

ax.set_aspect("equal")
ax.set_xlabel("UTM Easting (m)")
ax.set_ylabel("UTM Northing (m)")
ax.set_title("Experimental Plot Blocks Overlaid on Raw Yield Points")
ax.legend(loc="best")

plt.tight_layout()

if save_fig:
    plt.savefig(output_fig, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {output_fig}")

plt.show()

# ============================================================
# STEP 7: SAVE BLOCK METADATA AND CORNERS
# ============================================================
blocks_csv = os.path.splitext(output_fig)[0] + "_block_metadata.csv"
blocks_df.to_csv(blocks_csv, index=False)
print(f"Block metadata saved to: {blocks_csv}")

corner_rows = []

for poly, info in zip(blocks, block_info):
    for i, (xx, yy) in enumerate(poly, start=1):
        corner_rows.append({
            "Row": info["Row"],
            "Range": info["Range"],
            "Corner": i,
            "UTM_Easting": xx,
            "UTM_Northing": yy
        })

corners_df = pd.DataFrame(corner_rows)

corners_csv = os.path.splitext(output_fig)[0] + "_block_corners.csv"
corners_df.to_csv(corners_csv, index=False)
print(f"Block corners saved to: {corners_csv}")

# ============================================================
# STEP 8: LOAD RAW TXT AND CALCULATE BLOCK-WISE YIELD
# ============================================================
raw_csv_file = os.path.splitext(output_fig)[0] + "_raw_data_converted.csv"
cleaned_csv_file = csv_file

raw_headers = [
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

raw_df = pd.read_csv(raw_txt_file, sep=",", engine="python", header=None)

if raw_df.shape[1] != len(raw_headers):
    raise ValueError(
        f"Raw file has {raw_df.shape[1]} columns, but {len(raw_headers)} headers were expected. "
        f"Please check delimiter."
    )

raw_df.columns = raw_headers

for col in ["Longitude", "Latitude", "Grain_Flow", "Logging_Interval", "Distance", "Swath"]:
    raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

raw_df.to_csv(raw_csv_file, index=False)
print(f"Converted raw CSV saved to: {raw_csv_file}")

# ============================================================
# STEP 8.1: READ CLEANED DATA WITH LAT/LON
# ============================================================
cleaned_full = pd.read_csv(cleaned_csv_file)
cleaned_full.columns = cleaned_full.columns.astype(str).str.strip()

required_cleaned_cols = ["UTM_Easting", "UTM_Northing", "Latitude", "Longitude"]

if not all(col in cleaned_full.columns for col in required_cleaned_cols):
    print("Cleaned file header not detected. Reading again with manual headers...")

    cleaned_full = pd.read_csv(cleaned_csv_file, header=None)

    if cleaned_full.shape[1] != len(expected_header):
        raise ValueError(
            f"Column mismatch: file has {cleaned_full.shape[1]} columns, "
            f"but expected {len(expected_header)} columns."
        )

    cleaned_full.columns = expected_header

cleaned_full = cleaned_full[required_cleaned_cols].dropna().copy()

cleaned_full["x"] = cleaned_full["UTM_Easting"].astype(float)
cleaned_full["y"] = cleaned_full["UTM_Northing"].astype(float)
cleaned_full["Latitude"] = cleaned_full["Latitude"].astype(float)
cleaned_full["Longitude"] = cleaned_full["Longitude"].astype(float)

# ============================================================
# STEP 8.2: MATCH RAW AND CLEANED BY LAT/LON
# ============================================================
merge_decimals = 6

cleaned_full["Latitude_round"] = cleaned_full["Latitude"].round(merge_decimals)
cleaned_full["Longitude_round"] = cleaned_full["Longitude"].round(merge_decimals)

raw_df["Latitude_round"] = raw_df["Latitude"].round(merge_decimals)
raw_df["Longitude_round"] = raw_df["Longitude"].round(merge_decimals)

raw_subset = raw_df[
    [
        "Latitude_round",
        "Longitude_round",
        "Grain_Flow",
        "Logging_Interval",
        "Distance",
        "Swath"
    ]
].copy()

raw_subset = raw_subset.drop_duplicates(
    subset=["Latitude_round", "Longitude_round"]
)

merged_df = cleaned_full.merge(
    raw_subset,
    on=["Latitude_round", "Longitude_round"],
    how="left"
)

print(f"Merged rows: {len(merged_df)}")
print(f"Rows matched with raw data: {merged_df['Grain_Flow'].notna().sum()}")

# ============================================================
# STEP 8.3: PROJECT MERGED POINTS
# ============================================================
merged_pts = merged_df[["x", "y"]].values

merged_df["along"] = project_points(merged_pts, origin, along_unit)
merged_df["cross"] = project_points(merged_pts, origin, cross_unit)

# ============================================================
# STEP 8.4: CALCULATE YIELD
# ============================================================
merged_df["Yield"] = np.nan

valid_yield_mask = (
    merged_df["Grain_Flow"].notna() &
    merged_df["Logging_Interval"].notna() &
    merged_df["Distance"].notna() &
    merged_df["Swath"].notna() &
    (merged_df["Distance"] > 0) &
    (merged_df["Swath"] > 0)
)

merged_df.loc[valid_yield_mask, "Yield"] = (
    merged_df.loc[valid_yield_mask, "Grain_Flow"] *
    merged_df.loc[valid_yield_mask, "Logging_Interval"] *
    104544
) / (
    merged_df.loc[valid_yield_mask, "Distance"] *
    merged_df.loc[valid_yield_mask, "Swath"]
)

# ============================================================
# STEP 8.5: ASSIGN RANGE
# ============================================================
merged_df["Range"] = np.nan

for i, (a0, a1) in enumerate(zip(range_starts, range_ends), start=1):
    mask = (merged_df["along"] >= a0) & (merged_df["along"] < a1)
    merged_df.loc[mask, "Range"] = i

# ============================================================
# STEP 8.6: ASSIGN ROW
# ============================================================
row_centers_array = row_centers[["row_id", "cross_center"]].values

def assign_row(cross_val):
    idx = np.argmin(np.abs(row_centers_array[:, 1] - cross_val))
    return int(row_centers_array[idx, 0])

merged_df["Row"] = merged_df["cross"].apply(assign_row)

# ============================================================
# SAVE POINT-LEVEL RAW GEOMETRIC DATA (NO REASSIGNMENT)
# ============================================================
point_level_file = os.path.join(
    base_output_dir,
    "yield_points_geometric_no_reassignment.csv"
)

merged_df.to_csv(point_level_file, index=False)

print(f"Saved raw geometric point-level data: {point_level_file}")

# ============================================================
# STEP 8.7: KEEP ONLY GEOMETRICALLY-IN-BLOCK POINTS FOR BLOCK ANALYSIS
# ============================================================
df_blocks = merged_df.dropna(subset=["Row", "Range", "Yield"]).copy()

df_blocks["Row"] = df_blocks["Row"].astype(int)
df_blocks["Range"] = df_blocks["Range"].astype(int)


# ============================================================
# STEP 8.7.1: PLOT ALL YIELD POINTS PER PASS WITH GAP RECTANGLES
# ============================================================

yield_pass_dir = os.path.join(base_output_dir, "Yield per Pass")
os.makedirs(yield_pass_dir, exist_ok=True)

# Use ALL valid yield points for plotting, including gap points; gap points remain unassigned
plot_df = merged_df.dropna(subset=["Row", "Yield", "along"]).copy()
plot_df["Row"] = plot_df["Row"].astype(int)

for row_id in sorted(plot_df["Row"].unique()):

    pass_df = plot_df[plot_df["Row"] == row_id].copy()
    pass_df = pass_df.sort_values("along")

    fig, ax = plt.subplots(figsize=(12, 5))

    # Scatter only
    ax.scatter(
        pass_df["along"],
        pass_df["Yield"],
        s=20,
        alpha=0.8
    )

    # Add true gap rectangles using along-distance
    for i in gap_after_m.keys():

        gap_start = range_ends[i - 1]
        gap_end = range_starts[i]

        ax.axvspan(
            gap_start,
            gap_end,
            facecolor="none",
            edgecolor="red",
            linewidth=2,
            alpha=0.8
        )

        ax.text(
            (gap_start + gap_end) / 2,
            ax.get_ylim()[1],
            f"{gap_after_m[i] / 0.3048:.0f} ft",
            ha="center",
            va="top",
            color="red",
            fontsize=9
        )

    ax.set_xlabel("Distance along pass (m)")
    ax.set_ylabel("Yield (bu/acre)")
    ax.set_title(f"Yield per Pass (Row {row_id})")

    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_pass_fig = os.path.join(
        yield_pass_dir,
        f"Yield_per_Pass_Row_{row_id}.png"
    )

    plt.savefig(output_pass_fig, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_pass_fig}")

# ============================================================
# STEP 8.8: BLOCK-WISE SUMMARY
# ============================================================
block_yield = (
    df_blocks
    .groupby(["Row", "Range"])["Yield"]
    .agg(["mean", "std", "count"])
    .reset_index()
    .rename(columns={
        "mean": "Combine Average Yield",
        "std": "Combine Yield Std Dev",
        "count": "Number of Yield Points"
    })
    .sort_values(["Row", "Range"])
    .reset_index(drop=True)
)

block_yield["Combine Yield Std Dev"] = block_yield["Combine Yield Std Dev"].fillna(0)

# ============================================================
# STEP 8.9: SAVE RESULT
# ============================================================
yield_csv = os.path.splitext(output_fig)[0] + "_block_average_yield.csv"

block_yield.to_csv(yield_csv, index=False)

print(f"Block-wise average yield saved to: {yield_csv}")
print(block_yield.head())