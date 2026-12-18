# Data dictionary

All files are plain CSV or comma-separated TXT. Units are US customary (see README). Column names for headerless files are those assigned in the analysis scripts.

## `<site-year>/Yield monitor data/Cleaned Data - All Points.csv` and `Cleaned Data - Cleaned Points.csv`

Yield monitor points exported from Yield Editor. *All Points* holds every point before Yield Editor removal; *Cleaned Points* holds the points that remained after post-processing. Some files have no header row; the columns are:

| Column | Meaning | Unit |
| --- | --- | --- |
| UTM_Easting, UTM_Northing | Point position | m |
| Latitude, Longitude | Point position | decimal degrees |
| Yield | Yield at the point | bu/ac |
| Moisture | Grain moisture reported by the monitor | % |
| Swath_Width | Swath width | in |
| Trvl_Dstnc | Travel distance since the previous point | in |
| Grain_Flow | Grain flow | lb/s |
| Interval | Logging interval | s |
| Trnsct_Nmbr | Pass (transect) number | integer |
| GPS_Time | GPS time stamp | Unix seconds |
| UTM_Zone | UTM zone | integer |
| RmCode | Yield Editor removal code | integer |

## `<site-year>/Raw Data - <site-year>.txt`

Raw combine yield monitor export, no header, 17 columns. Columns: Longitude, Latitude (decimal degrees), Grain_Flow (lb/s), GPS_Time (Unix seconds), Logging_Interval (s), Distance (in), Swath (in), Moisture (%), Header_Status, Pass, Serial_Number, Field_ID, Load_ID, Grain_Type, GPS_Status, PDOP, Altitude. Raw yield is recomputed in step 1 as Grain_Flow x Logging_Interval x 104,544 / (Distance x Swath), in bu/ac for soybean at 60 lb/bu.

## `Plot Combine.(csv|xlsx)`

Plot combine reference harvest, one row per plot. Columns vary by site-year but include Range, Row, plot weight (lb), Moisture (%), Test Weight (lb/bu) and Bu/ac. Field A 2023 is an Excel file (sheet "Field A plot combine 23"; the second sheet "Layout" is the plot layout).

## Step 4 result tables in `Data Analysis/<site-year>/<method>/`

Three tables per method: `plot_combine_vs_yield_monitor_comparison.csv` (the step 4 comparison table described below), `physical_block_diagnostic_summary.csv` (block-level diagnostics) and `overall_validation_metrics.csv` (overall error metrics). They are provided for Field A 2023, Field A 2025 and Field B 2025; for Field B 2024 they are created by `collect_step4_results.py`.

## Files created by the scripts

Step 3 writes `Outputs/Block total grain and yield/physical_block_total_grain_and_yield.csv`: one row per row x physical block with ranges in the block, known block length (ft) and area (ft2, acres), number of yield points, total grain (lb, bu), estimated block yield (bu/ac) and diagnostic counts.

Step 4 writes `Outputs/Plot combine vs yield monitor/plot_combine_vs_yield_monitor_comparison.csv`: one row per row x physical block with target speed (mph), plot combine yield and moisture, yield monitor yield (bu/ac), signed, absolute and percentage error, and diagnostics such as reassigned point counts.

`Data Analysis/Combined_Analysis.py` writes the tables in `Data Analysis/Combined Analysis/` (described in `README_combined_analysis.txt`, which is created with them). `01_master_physical_block_dataset.csv` is the main table: one row per field x processing method x row x physical block.
