"""Copy the step 4 result tables of Field B 2024 (all three methods) into
Data Analysis/Field B 2024/<method>/, where Combined_Analysis.py reads them.
The result tables of the other site-years are already provided there.
Run this after step 4 has been run for the three methods."""
import os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SITES = ["Field B 2024"]
METHODS = ["post-processed", "raw_binned", "raw_no_binning"]
FILES = [
    "overall_validation_metrics.csv",
    "physical_block_diagnostic_summary.csv",
    "plot_combine_vs_yield_monitor_comparison.csv",
]

for site in SITES:
    for method in METHODS:
        src = os.path.join(ROOT, site, "Python code", method, "Outputs", "Plot combine vs yield monitor")
        dst = os.path.join(HERE, site, method)
        os.makedirs(dst, exist_ok=True)
        for name in FILES:
            f = os.path.join(src, name)
            if os.path.exists(f):
                shutil.copy2(f, os.path.join(dst, name))
            else:
                print("missing:", f)
print("done")
