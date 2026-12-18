# Yield monitor accuracy under harvest interruptions: data and code

This repository supports the manuscript *Commercial Yield Monitor Accuracy under Harvest Interruptions: Effects of Gap Length, Ground Speed, and Transition-Aware Observation Binning*. It contains the yield monitor data, the plot combine reference data, and the analysis code used in the paper.

**Units.** All data files and code use US customary units (feet, inches, mph, lb, bu/ac). The conversion to SI units (m, km/h, kg, Mg/ha) was done afterwards, when the manuscript tables and figures were prepared. Conversion factors: 1 ft = 0.3048 m, 1 mph = 1.609344 km/h, 1 lb = 0.45359237 kg, 1 bu/ac of soybean (60 lb/bu) = 67.25 kg/ha.

## Site-years and naming

| Folder | Crop |
| --- | --- |
| `Field A 2023`, `Field A 2025` | soybean |
| `Field B 2024`, `Field B 2025` | soybean |

Each site-year was processed three ways. The folder names used in this repository are:

| Folder name | Meaning |
| --- | --- |
| `post-processed` | Yield data after Yield Editor post-processing (the "Cleaned Points" file) |
| `raw_binned` | Raw (unprocessed) yield points with transition-aware observation binning (reassignment of points across harvest transitions) |
| `raw_no_binning` | Raw yield points assigned geometrically to blocks with no reassignment |

The same workflow was applied to every site-year, each with its own field layout settings (number of rows, plot lengths, gap positions and target speeds). The complete code is provided for one site-year, Field B 2024, as the worked example. For the other three site-years the repository provides the input data and the step 4 result tables that the combined analysis uses.

## Repository layout

```
Field B 2024/                        worked example with the complete code
  Yield monitor data/                Cleaned Data - All Points.csv, Cleaned Data - Cleaned Points.csv
  Raw Data - Field B 2024.txt        raw yield monitor export
  Plot Combine.csv                   plot combine reference measurements (input to step 4)
  Python code/<method>/              steps 1 to 4 for post-processed, raw_binned, raw_no_binning
Field A 2023/, Field A 2025/, Field B 2025/      input data only
  Yield monitor data/                Cleaned Data - All Points.csv, Cleaned Data - Cleaned Points.csv
  Raw Data - <site-year>.txt         raw yield monitor export
  Plot Combine.(csv|xlsx)            plot combine reference measurements
Data Analysis/
  collect_step4_results.py           copies the Field B 2024 step 4 tables to where the combined analysis reads them
  Combined_Analysis.py               combines all site-years and methods
  Formal_Statistical_Analysis.py     mixed-effects models
  Normalized_Error_Statistical_Analysis.py
  Plot Creation Code/                scripts for the manuscript figures
  <site-year>/<method>/              step 4 result tables read by Combined_Analysis.py (Field A 2023, Field A 2025, Field B 2025)
```

Result tables and figures that the scripts create are not stored in the repository; they are written to the `Outputs` folders and to `Data Analysis/Combined Analysis` when the scripts are run.

## How to run

Install the packages in `requirements.txt` (Python 3.10 or later). Every script finds its input files relative to its own location, so it can be run from anywhere, for example `python "Field B 2024/Python code/post-processed/1_Block Determination.py"`.

1. For the worked example, run the four scripts in `Field B 2024/Python code/<method>/` in numeric order for each of the three methods. Step 1 determines the physical blocks and joins the raw export to the yield monitor points, step 2 assigns (or reassigns) yield points to blocks, step 3 totals grain and yield per physical block, and step 4 compares the yield monitor with the plot combine.
2. Run `Data Analysis/collect_step4_results.py` once, then `Data Analysis/Combined_Analysis.py`, then `Formal_Statistical_Analysis.py` and `Normalized_Error_Statistical_Analysis.py`, then the scripts in `Data Analysis/Plot Creation Code/`. They combine the Field B 2024 tables created in step 1 with the tables already provided for the other three site-years.

## Requirements

See `requirements.txt`. The statistical scripts need `statsmodels`.

## Data files

See `DATA_DICTIONARY.md` for the columns and units of every input file.

## Licenses and citation

Code: GNU General Public License v3.0 (`LICENSE`). Data: Creative Commons Attribution 4.0 International (`DATA_LICENSE.md`). Please cite the manuscript and this dataset (see `CITATION.cff`). A DOI will be added when available.
