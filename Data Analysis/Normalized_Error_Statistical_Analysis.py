"""
Normalized Error Statistical Analysis for Yield-Monitor Study

Purpose
-------
Run a separate sensitivity analysis using error normalized by the independent
plot-combine reference yield, without modifying the existing formal statistical
analysis.

Input:
    Results/Combined Analysis/01_master_physical_block_dataset.csv

Responses:
    Absolute_Percent_Error
        = abs(Yield_Monitor_Yield_bu_ac - Plot_Combine_Yield_bu_ac)
          / Plot_Combine_Yield_bu_ac * 100

    Signed_Percent_Error
        = (Yield_Monitor_Yield_bu_ac - Plot_Combine_Yield_bu_ac)
          / Plot_Combine_Yield_bu_ac * 100

Primary question:
    Does the Field effect remain after error is normalized to plot-combine yield?

Models:
    Linear mixed-effects models fit by maximum likelihood (ML).
    Random intercept: Field_Row_ID
    Variance component: Physical_Block_ID when processing methods are repeated.
"""

import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from patsy import build_design_matrices


# =============================================================================
# USER SETTINGS — same root/input as the existing formal analysis
# =============================================================================

RESULTS_ROOT = os.path.dirname(os.path.abspath(__file__))

COMBINED_DIR = os.path.join(RESULTS_ROOT, "Combined Analysis")
INPUT_FILE = os.path.join(COMBINED_DIR, "01_master_physical_block_dataset.csv")

# Separate folder so the existing Formal Statistical Analysis stays untouched.
OUTPUT_DIR = os.path.join(COMBINED_DIR, "Normalized Error Statistical Analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# SETTINGS
# =============================================================================

METHOD_LEVELS = [
    "Clean Yield Data",
    "Raw - No Reassignment",
    "Raw - Reassigned",
]

GAP_LEVELS = ["Short", "Medium", "Long"]
SPEED_LEVELS = [2.0, 3.0, 4.0]
ALPHA = 0.05
OPTIMIZERS = ["lbfgs", "powell"]


# =============================================================================
# HELPERS
# =============================================================================

def prepare_data(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    numeric = [
        "Row", "Physical_Block",
        "Plot_Combine_Yield_bu_ac",
        "Yield_Monitor_Yield_bu_ac",
        "Difference_YM_minus_Plot_bu_ac",
        "Absolute_Error_bu_ac",
        "Absolute_Percent_Error",
        "Target_Speed_mph",
        "Preceding_Gap_ft",
    ]

    for c in numeric:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Recalculate normalized responses directly from YM and plot-combine yields.
    # This makes the definition explicit and does not depend on a previously
    # calculated percent-error column.
    pc = df["Plot_Combine_Yield_bu_ac"]
    ym = df["Yield_Monitor_Yield_bu_ac"]

    valid_ref = np.isfinite(pc) & np.isfinite(ym) & (pc > 0)

    df["Signed_Percent_Error"] = np.nan
    df["Absolute_Percent_Error_Normalized"] = np.nan

    df.loc[valid_ref, "Signed_Percent_Error"] = (
        (ym.loc[valid_ref] - pc.loc[valid_ref]) / pc.loc[valid_ref] * 100.0
    )
    df.loc[valid_ref, "Absolute_Percent_Error_Normalized"] = (
        np.abs(ym.loc[valid_ref] - pc.loc[valid_ref]) / pc.loc[valid_ref] * 100.0
    )

    # Gap categories match the existing formal-analysis script.
    df["Gap_Category"] = np.nan
    df.loc[
        df["Preceding_Gap_ft"].isin([20.0, 25.0]),
        "Gap_Category"
    ] = "Short"
    df.loc[
        np.isclose(df["Preceding_Gap_ft"], 40.0, equal_nan=False),
        "Gap_Category"
    ] = "Medium"
    df.loc[
        np.isclose(df["Preceding_Gap_ft"], 80.0, equal_nan=False),
        "Gap_Category"
    ] = "Long"

    df["Method"] = pd.Categorical(
        df["Method"], categories=METHOD_LEVELS, ordered=True
    )
    df["Gap_Category"] = pd.Categorical(
        df["Gap_Category"], categories=GAP_LEVELS, ordered=True
    )
    df["Target_Speed_mph"] = pd.Categorical(
        df["Target_Speed_mph"], categories=SPEED_LEVELS, ordered=True
    )

    return df


def fit_model(data, formula, name, block_vc=True):
    last_error = None

    for optimizer in OPTIMIZERS:
        try:
            kwargs = dict(
                formula=formula,
                data=data,
                groups=data["Field_Row_ID"],
                re_formula="1",
            )

            if block_vc:
                kwargs["vc_formula"] = {
                    "Physical_Block": "0 + C(Physical_Block_ID)"
                }

            model = smf.mixedlm(**kwargs)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = model.fit(
                    reml=False,
                    method=optimizer,
                    maxiter=3000,
                    disp=False,
                )

            print(
                f"FIT: {name} | optimizer={optimizer} | "
                f"converged={getattr(result, 'converged', np.nan)}"
            )
            return result

        except Exception as exc:
            last_error = exc
            print(f"WARNING: {name} failed with {optimizer}: {exc}")

    raise RuntimeError(
        f"Model failed: {name}\nFormula: {formula}\nLast error: {last_error}"
    )


def lrt(full, reduced, effect, model_name):
    stat = 2.0 * (full.llf - reduced.llf)
    df_diff = len(full.fe_params) - len(reduced.fe_params)
    p = stats.chi2.sf(stat, df_diff) if df_diff > 0 else np.nan

    return {
        "Model": model_name,
        "Tested_Effect": effect,
        "LR_ChiSquare": stat,
        "df": df_diff,
        "P_value": p,
        "Significant_at_0_05": bool(p < ALPHA) if np.isfinite(p) else False,
        "Full_LogLik": full.llf,
        "Reduced_LogLik": reduced.llf,
    }


def coefficients(result, model_name):
    beta = result.fe_params
    se = result.bse_fe
    z = beta / se
    p = 2.0 * stats.norm.sf(np.abs(z))

    return pd.DataFrame({
        "Model": model_name,
        "Term": beta.index,
        "Estimate": beta.values,
        "SE": se.values,
        "Z": z.values,
        "P_value": p,
        "CI95_Lower": (beta - 1.96 * se).values,
        "CI95_Upper": (beta + 1.96 * se).values,
    })


def design_row(result, row_df):
    design_info = result.model.data.design_info
    X = build_design_matrices(
        [design_info], row_df, return_type="dataframe"
    )[0]
    return X[list(result.fe_params.index)].to_numpy(dtype=float)[0]


def pairwise(result, data, factor, levels, model_name):
    reference = data.iloc[[0]].copy()
    names = list(result.fe_params.index)
    beta = result.fe_params.loc[names].to_numpy(dtype=float)
    cov = result.cov_params().loc[names, names].to_numpy(dtype=float)

    observed = set(pd.Series(data[factor]).dropna().astype(str).unique())
    valid_levels = [x for x in levels if str(x) in observed]

    rows = []

    for a, b in combinations(valid_levels, 2):
        ra = reference.copy()
        rb = reference.copy()
        ra[factor] = a
        rb[factor] = b

        xa = design_row(result, ra)
        xb = design_row(result, rb)
        c = xa - xb

        est = float(c @ beta)
        var = float(c @ cov @ c.T)
        se = np.sqrt(var) if var >= 0 else np.nan

        if np.isfinite(se) and se > 0:
            z = est / se
            p = 2.0 * stats.norm.sf(abs(z))
            lo = est - 1.96 * se
            hi = est + 1.96 * se
        else:
            z = p = lo = hi = np.nan

        rows.append({
            "Model": model_name,
            "Factor": factor,
            "Level_A": a,
            "Level_B": b,
            "Difference_A_minus_B_percentage_points": est,
            "SE": se,
            "Z": z,
            "P_value_unadjusted": p,
            "CI95_Lower": lo,
            "CI95_Upper": hi,
        })

    out = pd.DataFrame(rows)

    if not out.empty:
        mask = out["P_value_unadjusted"].notna()
        if mask.any():
            reject, p_adj, _, _ = multipletests(
                out.loc[mask, "P_value_unadjusted"],
                alpha=ALPHA,
                method="holm",
            )
            out.loc[mask, "P_value_Holm"] = p_adj
            out.loc[mask, "Significant_after_Holm"] = reject

    return out


def save_summary(result, filename):
    with open(
        os.path.join(OUTPUT_DIR, filename),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(result.summary().as_text())


def diagnostic(result, name):
    resid = np.asarray(result.resid, dtype=float)
    fitted = np.asarray(result.fittedvalues, dtype=float)

    valid = np.isfinite(resid)
    r = resid[valid]

    if len(r) >= 3:
        skew = stats.skew(r, bias=False)
        kurt = stats.kurtosis(r, fisher=True, bias=False)
        W, p_shapiro = stats.shapiro(r)
    else:
        skew = kurt = W = p_shapiro = np.nan

    safe = (
        name.replace(" ", "_")
        .replace("/", "_")
        .replace("*", "x")
        .replace(":", "_")
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(fitted, resid, s=20, alpha=0.7)
    ax.axhline(0, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Fitted value")
    ax.set_ylabel("Residual")
    ax.set_title(f"Residuals vs Fitted — {name}")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"diagnostic_residual_{safe}.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 6))
    stats.probplot(r, dist="norm", plot=ax)
    ax.set_title(f"Normal Q-Q — {name}")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"diagnostic_qq_{safe}.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close()

    return {
        "Model": name,
        "N": len(r),
        "Residual_Mean": np.mean(r),
        "Residual_SD": np.std(r, ddof=1),
        "Residual_Skewness": skew,
        "Residual_Excess_Kurtosis": kurt,
        "Shapiro_W": W,
        "Shapiro_P": p_shapiro,
        "AIC": result.aic,
        "BIC": result.bic,
        "LogLik": result.llf,
        "Converged": getattr(result, "converged", np.nan),
    }


# =============================================================================
# LOAD AND AUDIT
# =============================================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input not found:\n{INPUT_FILE}\nRun the combined-results script first."
    )

data = prepare_data(pd.read_csv(INPUT_FILE))

required = [
    "Field", "Method", "Field_Row_ID", "Physical_Block_ID",
    "Plot_Combine_Yield_bu_ac", "Yield_Monitor_Yield_bu_ac",
    "Target_Speed_mph", "Preceding_Gap_ft",
]

missing = [c for c in required if c not in data.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

# Save the exact normalized dataset used in this analysis.
audit_cols = [
    "Field", "Row", "Physical_Block", "Physical_Block_ID",
    "Method", "Plot_Combine_Yield_bu_ac", "Yield_Monitor_Yield_bu_ac",
    "Absolute_Error_bu_ac", "Absolute_Percent_Error",
    "Absolute_Percent_Error_Normalized", "Signed_Percent_Error",
    "Preceding_Gap_ft", "Gap_Category", "Target_Speed_mph",
]
audit_cols = [c for c in audit_cols if c in data.columns]
data[audit_cols].to_csv(
    os.path.join(OUTPUT_DIR, "00_normalized_error_dataset.csv"),
    index=False,
)

# Check agreement with an existing Absolute_Percent_Error column, if present.
if "Absolute_Percent_Error" in data.columns:
    chk = data[
        ["Absolute_Percent_Error", "Absolute_Percent_Error_Normalized"]
    ].dropna().copy()
    if not chk.empty:
        chk["Difference"] = (
            chk["Absolute_Percent_Error"]
            - chk["Absolute_Percent_Error_Normalized"]
        )
        pd.DataFrame([{
            "N_compared": len(chk),
            "Maximum_absolute_difference": chk["Difference"].abs().max(),
            "Mean_absolute_difference": chk["Difference"].abs().mean(),
        }]).to_csv(
            os.path.join(
                OUTPUT_DIR,
                "01_existing_vs_recalculated_percent_error_check.csv"
            ),
            index=False,
        )

# Descriptive summary by field and method.
descriptive = (
    data.dropna(subset=["Absolute_Percent_Error_Normalized"])
    .groupby(["Field", "Method"], observed=True, as_index=False)
    .agg(
        N=("Absolute_Percent_Error_Normalized", "count"),
        Mean_Absolute_Percent_Error=("Absolute_Percent_Error_Normalized", "mean"),
        Median_Absolute_Percent_Error=("Absolute_Percent_Error_Normalized", "median"),
        SD_Absolute_Percent_Error=("Absolute_Percent_Error_Normalized", "std"),
        Mean_Signed_Percent_Error=("Signed_Percent_Error", "mean"),
    )
)
descriptive.to_csv(
    os.path.join(OUTPUT_DIR, "02_normalized_error_summary_by_field_method.csv"),
    index=False,
)


# =============================================================================
# 10 — PRIMARY JD QUESTION: DOES FIELD REMAIN SIGNIFICANT?
# Same structure as the original Method + Field model.
# =============================================================================

d = data.dropna(
    subset=["Absolute_Percent_Error_Normalized", "Method", "Field"]
).copy()

m10 = fit_model(
    d,
    "Absolute_Percent_Error_Normalized ~ C(Method) + C(Field)",
    "Normalized Absolute Error — Method + Field",
)

# Test Field by removing only Field from the same model.
m10_field_reduced = fit_model(
    d,
    "Absolute_Percent_Error_Normalized ~ C(Method)",
    "Normalized Absolute Error — Field Reduced",
)

# Also test Method for completeness.
m10_method_reduced = fit_model(
    d,
    "Absolute_Percent_Error_Normalized ~ C(Field)",
    "Normalized Absolute Error — Method Reduced",
)

primary_lrt = pd.DataFrame([
    lrt(
        m10, m10_field_reduced,
        "Field",
        "Normalized Absolute Error — Method + Field"
    ),
    lrt(
        m10, m10_method_reduced,
        "Processing Method",
        "Normalized Absolute Error — Method + Field"
    ),
])

primary_lrt.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "10_normalized_method_field_main_effects_LRT.csv"
    ),
    index=False,
)

coefficients(
    m10,
    "Normalized Absolute Error — Method + Field"
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "11_normalized_method_field_coefficients.csv"
    ),
    index=False,
)

pairwise(
    m10, d, "Method", METHOD_LEVELS,
    "Normalized Absolute Error — Method"
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "12_normalized_method_pairwise.csv"
    ),
    index=False,
)


# =============================================================================
# 13 — METHOD x FIELD
# Checks whether the method effect differs among fields after normalization.
# =============================================================================

m13 = fit_model(
    d,
    "Absolute_Percent_Error_Normalized ~ C(Method) * C(Field)",
    "Normalized Absolute Error — Method x Field",
)

m13r = fit_model(
    d,
    "Absolute_Percent_Error_Normalized ~ C(Method) + C(Field)",
    "Normalized Absolute Error — Method x Field Reduced",
)

pd.DataFrame([
    lrt(
        m13, m13r,
        "Processing Method x Field",
        "Normalized Absolute Error — Method x Field"
    )
]).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "13_normalized_method_by_field_interaction_LRT.csv"
    ),
    index=False,
)


# =============================================================================
# 20 — CONDITION MODEL
# Direct normalized counterpart of the original condition-main-effects model.
# =============================================================================

gap_data = data.dropna(
    subset=["Gap_Category", "Target_Speed_mph"]
).copy()

c = gap_data.dropna(
    subset=[
        "Absolute_Percent_Error_Normalized",
        "Method", "Gap_Category", "Target_Speed_mph", "Field",
    ]
).copy()

main_formula = (
    "Absolute_Percent_Error_Normalized ~ "
    "C(Method) + C(Gap_Category) + C(Target_Speed_mph) + C(Field)"
)

m20 = fit_model(
    c,
    main_formula,
    "Normalized Absolute Error — Condition Main Effects",
)

reduced = {
    "Processing Method":
        "Absolute_Percent_Error_Normalized ~ "
        "C(Gap_Category) + C(Target_Speed_mph) + C(Field)",

    "Gap Category":
        "Absolute_Percent_Error_Normalized ~ "
        "C(Method) + C(Target_Speed_mph) + C(Field)",

    "Target Speed":
        "Absolute_Percent_Error_Normalized ~ "
        "C(Method) + C(Gap_Category) + C(Field)",

    "Field":
        "Absolute_Percent_Error_Normalized ~ "
        "C(Method) + C(Gap_Category) + C(Target_Speed_mph)",
}

lrt_rows = []
for effect, formula in reduced.items():
    r = fit_model(
        c, formula,
        f"Normalized Absolute Error — Reduced {effect}"
    )
    lrt_rows.append(
        lrt(
            m20, r, effect,
            "Normalized Absolute Error — Condition Main Effects"
        )
    )

pd.DataFrame(lrt_rows).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "20_normalized_condition_main_effects_LRT.csv"
    ),
    index=False,
)

coefficients(
    m20,
    "Normalized Absolute Error — Condition Main Effects"
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "21_normalized_condition_coefficients.csv"
    ),
    index=False,
)

pairwise(
    m20, c, "Gap_Category", GAP_LEVELS,
    "Normalized Absolute Error — Gap Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "22_normalized_gap_pairwise.csv"),
    index=False,
)

pairwise(
    m20, c, "Target_Speed_mph", SPEED_LEVELS,
    "Normalized Absolute Error — Speed Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "23_normalized_speed_pairwise.csv"),
    index=False,
)

pairwise(
    m20, c, "Method", METHOD_LEVELS,
    "Normalized Absolute Error — Method Adjusted for Gap and Speed"
).to_csv(
    os.path.join(OUTPUT_DIR, "24_normalized_method_pairwise_adjusted.csv"),
    index=False,
)


# =============================================================================
# 30–32 — TWO-WAY INTERACTIONS, MATCHING ORIGINAL ANALYSIS
# =============================================================================

interaction_specs = [
    (
        "30_normalized_method_by_gap_interaction_LRT.csv",
        "Normalized Absolute Error — Method x Gap",
        "Processing Method x Gap Category",
        "Absolute_Percent_Error_Normalized ~ "
        "C(Method) * C(Gap_Category) + C(Target_Speed_mph) + C(Field)",
    ),
    (
        "31_normalized_method_by_speed_interaction_LRT.csv",
        "Normalized Absolute Error — Method x Speed",
        "Processing Method x Target Speed",
        "Absolute_Percent_Error_Normalized ~ "
        "C(Method) * C(Target_Speed_mph) + C(Gap_Category) + C(Field)",
    ),
    (
        "32_normalized_gap_by_speed_interaction_LRT.csv",
        "Normalized Absolute Error — Gap x Speed",
        "Gap Category x Target Speed",
        "Absolute_Percent_Error_Normalized ~ "
        "C(Gap_Category) * C(Target_Speed_mph) + C(Method) + C(Field)",
    ),
]

for filename, name, effect, full_formula in interaction_specs:
    full = fit_model(c, full_formula, name)
    red = fit_model(c, main_formula, name + " Reduced")

    pd.DataFrame([
        lrt(full, red, effect, name)
    ]).to_csv(
        os.path.join(OUTPUT_DIR, filename),
        index=False,
    )


# =============================================================================
# 40 — NORMALIZED SIGNED ERROR
# Useful supplementary check of directional bias on a relative scale.
# =============================================================================

sd = data.dropna(
    subset=["Signed_Percent_Error", "Method", "Field"]
).copy()

s40 = fit_model(
    sd,
    "Signed_Percent_Error ~ C(Method) + C(Field)",
    "Normalized Signed Error — Method + Field",
)

s40_field_reduced = fit_model(
    sd,
    "Signed_Percent_Error ~ C(Method)",
    "Normalized Signed Error — Field Reduced",
)

s40_method_reduced = fit_model(
    sd,
    "Signed_Percent_Error ~ C(Field)",
    "Normalized Signed Error — Method Reduced",
)

pd.DataFrame([
    lrt(
        s40, s40_field_reduced,
        "Field",
        "Normalized Signed Error — Method + Field"
    ),
    lrt(
        s40, s40_method_reduced,
        "Processing Method",
        "Normalized Signed Error — Method + Field"
    ),
]).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "40_normalized_signed_method_field_main_effects_LRT.csv"
    ),
    index=False,
)


# =============================================================================
# 50 — DIAGNOSTICS
# =============================================================================

diag_models = [
    (m10, "Normalized Absolute Error — Method + Field"),
    (m20, "Normalized Absolute Error — Condition Main Effects"),
    (s40, "Normalized Signed Error — Method + Field"),
]

diag_rows = [diagnostic(m, name) for m, name in diag_models]

pd.DataFrame(diag_rows).to_csv(
    os.path.join(OUTPUT_DIR, "50_normalized_model_residual_diagnostics.csv"),
    index=False,
)


# =============================================================================
# SAVE MODEL SUMMARIES AND INTERPRETATION AID
# =============================================================================

save_summary(m10, "model_10_normalized_method_field.txt")
save_summary(m13, "model_13_normalized_method_by_field.txt")
save_summary(m20, "model_20_normalized_condition_main_effects.txt")
save_summary(s40, "model_40_normalized_signed_method_field.txt")

# Create a compact file answering the professor's exact question.
primary_field_row = primary_lrt[
    primary_lrt["Tested_Effect"] == "Field"
].iloc[0]

condition_lrt_path = os.path.join(
    OUTPUT_DIR, "20_normalized_condition_main_effects_LRT.csv"
)
condition_results = pd.read_csv(condition_lrt_path)
condition_field_row = condition_results[
    condition_results["Tested_Effect"] == "Field"
].iloc[0]

answer = pd.DataFrame([
    {
        "Analysis": "Method + Field model",
        "Response": "Absolute percent error",
        "Field_LR_ChiSquare": primary_field_row["LR_ChiSquare"],
        "df": primary_field_row["df"],
        "Field_P_value": primary_field_row["P_value"],
        "Field_significant_at_0_05": primary_field_row["Significant_at_0_05"],
    },
    {
        "Analysis": "Condition model adjusted for Method + Gap + Speed",
        "Response": "Absolute percent error",
        "Field_LR_ChiSquare": condition_field_row["LR_ChiSquare"],
        "df": condition_field_row["df"],
        "Field_P_value": condition_field_row["P_value"],
        "Field_significant_at_0_05": condition_field_row["Significant_at_0_05"],
    },
])

answer.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "00_JD_FIELD_EFFECT_AFTER_NORMALIZATION.csv"
    ),
    index=False,
)

notes = """
NORMALIZED ERROR STATISTICAL ANALYSIS
=====================================

Purpose
-------
This is a separate sensitivity analysis and does not modify the original
Formal Statistical Analysis.

Normalization
-------------
Absolute percent error =
    abs(YM yield - plot-combine yield) / plot-combine yield * 100

Signed percent error =
    (YM yield - plot-combine yield) / plot-combine yield * 100

The plot-combine yield is used as the denominator because it is the independent
reference measurement.

Primary professor question
--------------------------
Does the Field effect remain significant after error is normalized?

Review first:
    00_JD_FIELD_EFFECT_AFTER_NORMALIZATION.csv

This file reports the Field likelihood-ratio test from:
    1. Method + Field model
    2. Condition model adjusted for Method + Gap + Speed

Statistical structure
---------------------
Models are fitted by maximum likelihood.
Field_Row_ID is a random intercept.
Physical_Block_ID is included as a variance component when repeated processing
methods from the same physical block are analyzed together.

Gap categories match the original formal analysis:
    Short  = 20 ft (Field A) or 25 ft (Field B)
    Medium = 40 ft
    Long   = 80 ft

Interpretation
--------------
If Field_P_value < 0.05, the field effect remains statistically significant
after normalization.

If Field_P_value >= 0.05, the field effect is no longer statistically
significant after normalization, suggesting that differences in yield scale
among fields may explain at least part of the field effect observed for error
expressed in bu/ac.

Do not interpret normalization as replacing the original absolute-error
analysis. It is a sensitivity analysis addressing whether conclusions about
Field depend on expressing error on an absolute versus relative yield scale.
"""

with open(
    os.path.join(OUTPUT_DIR, "NORMALIZED_ANALYSIS_NOTES.txt"),
    "w",
    encoding="utf-8",
) as f:
    f.write(notes)


# =============================================================================
# FINISH
# =============================================================================

print("\n============================================================")
print("NORMALIZED ERROR STATISTICAL ANALYSIS COMPLETE")
print("============================================================")
print(f"\nInput:\n{INPUT_FILE}")
print(f"\nOutput folder:\n{OUTPUT_DIR}")

print("\nProfessor's question — review this file FIRST:")
print("  - 00_JD_FIELD_EFFECT_AFTER_NORMALIZATION.csv")

print("\nSupporting files:")
for x in [
    "00_normalized_error_dataset.csv",
    "01_existing_vs_recalculated_percent_error_check.csv",
    "02_normalized_error_summary_by_field_method.csv",
    "10_normalized_method_field_main_effects_LRT.csv",
    "13_normalized_method_by_field_interaction_LRT.csv",
    "20_normalized_condition_main_effects_LRT.csv",
    "30_normalized_method_by_gap_interaction_LRT.csv",
    "31_normalized_method_by_speed_interaction_LRT.csv",
    "32_normalized_gap_by_speed_interaction_LRT.csv",
    "40_normalized_signed_method_field_main_effects_LRT.csv",
    "50_normalized_model_residual_diagnostics.csv",
    "NORMALIZED_ANALYSIS_NOTES.txt",
]:
    path = os.path.join(OUTPUT_DIR, x)
    if os.path.exists(path):
        print(f"  - {x}")

print(
    "\nAfter it finishes, send the 'Normalized Error Statistical Analysis' "
    "folder (or at minimum 00_JD_FIELD_EFFECT_AFTER_NORMALIZATION.csv and "
    "20_normalized_condition_main_effects_LRT.csv) for interpretation."
)
