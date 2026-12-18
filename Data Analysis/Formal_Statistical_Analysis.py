
"""
Formal Statistical Analysis for Yield-Monitor Study

Input:
    Results/Combined Analysis/01_master_physical_block_dataset.csv

Primary response:
    Absolute_Error_bu_ac

Secondary response:
    Difference_YM_minus_Plot_bu_ac

Models:
    Linear mixed-effects models fit by ML.
    Random intercept: Field_Row_ID
    Variance component: Physical_Block_ID when processing methods are repeated.

Gap categories:
    Short  = 20 ft (Field A) or 25 ft (Field B)
    Medium = 40 ft
    Long   = 80 ft

Outputs:
    Formal Statistical Analysis/...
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
# USER SETTING
# =============================================================================

RESULTS_ROOT = os.path.dirname(os.path.abspath(__file__))

COMBINED_DIR = os.path.join(RESULTS_ROOT, "Combined Analysis")
INPUT_FILE = os.path.join(COMBINED_DIR, "01_master_physical_block_dataset.csv")
OUTPUT_DIR = os.path.join(COMBINED_DIR, "Formal Statistical Analysis")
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
        "Target_Speed_mph",
        "Preceding_Gap_ft",
    ]

    for c in numeric:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Gap_Category"] = np.nan
    df.loc[df["Preceding_Gap_ft"].isin([20.0, 25.0]), "Gap_Category"] = "Short"
    df.loc[np.isclose(df["Preceding_Gap_ft"], 40.0, equal_nan=False), "Gap_Category"] = "Medium"
    df.loc[np.isclose(df["Preceding_Gap_ft"], 80.0, equal_nan=False), "Gap_Category"] = "Long"

    df["Log_Absolute_Error"] = np.log1p(df["Absolute_Error_bu_ac"])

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
            "Difference_A_minus_B": est,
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
# LOAD
# =============================================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input not found:\n{INPUT_FILE}\nRun the combined-results script first."
    )

data = prepare_data(pd.read_csv(INPUT_FILE))

required = [
    "Field", "Method", "Field_Row_ID", "Physical_Block_ID",
    "Absolute_Error_bu_ac", "Difference_YM_minus_Plot_bu_ac",
    "Target_Speed_mph", "Preceding_Gap_ft",
]

missing = [c for c in required if c not in data.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")


# =============================================================================
# 00 / 01 — SAMPLE AUDIT
# =============================================================================

sample = (
    data.groupby("Field", as_index=False)
    .agg(
        Rows=("Row", "nunique"),
        Unique_Physical_Blocks=("Physical_Block_ID", "nunique"),
        Processing_Records=("Physical_Block_ID", "count"),
        Methods=("Method", "nunique"),
    )
)

sample.to_csv(
    os.path.join(OUTPUT_DIR, "00_formal_analysis_sample_summary.csv"),
    index=False,
)

gap_data = data.dropna(
    subset=["Gap_Category", "Target_Speed_mph"]
).copy()

cells = (
    gap_data.groupby(
        ["Field", "Method", "Gap_Category", "Target_Speed_mph"],
        observed=True,
        as_index=False,
    )
    .agg(
        N=("Physical_Block_ID", "count"),
        Unique_Blocks=("Physical_Block_ID", "nunique"),
    )
)

cells.to_csv(
    os.path.join(OUTPUT_DIR, "01_factor_cell_counts.csv"),
    index=False,
)


# =============================================================================
# 10–14 — ABSOLUTE ERROR: PROCESSING METHOD
# =============================================================================

d = data.dropna(
    subset=["Absolute_Error_bu_ac", "Method", "Field"]
).copy()

m10 = fit_model(
    d,
    "Absolute_Error_bu_ac ~ C(Method) + C(Field)",
    "Absolute Error — Method Main Effect",
)

m10r = fit_model(
    d,
    "Absolute_Error_bu_ac ~ C(Field)",
    "Absolute Error — Method Reduced",
)

pd.DataFrame([
    lrt(m10, m10r, "Processing Method", "Absolute Error — Method Main Effect")
]).to_csv(
    os.path.join(OUTPUT_DIR, "10_absolute_method_model_LRT.csv"),
    index=False,
)

coefficients(m10, "Absolute Error — Method Main Effect").to_csv(
    os.path.join(OUTPUT_DIR, "11_absolute_method_coefficients.csv"),
    index=False,
)

pairwise(
    m10, d, "Method", METHOD_LEVELS,
    "Absolute Error — Method Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "12_absolute_method_pairwise.csv"),
    index=False,
)

m13 = fit_model(
    d,
    "Absolute_Error_bu_ac ~ C(Method) * C(Field)",
    "Absolute Error — Method x Field",
)

m13r = fit_model(
    d,
    "Absolute_Error_bu_ac ~ C(Method) + C(Field)",
    "Absolute Error — Method x Field Reduced",
)

pd.DataFrame([
    lrt(
        m13, m13r,
        "Processing Method x Field",
        "Absolute Error — Method x Field"
    )
]).to_csv(
    os.path.join(OUTPUT_DIR, "13_absolute_method_by_field_interaction_LRT.csv"),
    index=False,
)

field_tables = []

for field in sorted(d["Field"].dropna().unique()):
    s = d[d["Field"] == field].copy()

    fm = fit_model(
        s,
        "Absolute_Error_bu_ac ~ C(Method)",
        f"Absolute Error — Method within {field}",
    )

    pw = pairwise(
        fm, s, "Method", METHOD_LEVELS,
        f"Absolute Error — Method within {field}"
    )

    pw.insert(0, "Field", field)
    field_tables.append(pw)

pd.concat(field_tables, ignore_index=True).to_csv(
    os.path.join(OUTPUT_DIR, "14_absolute_method_pairwise_by_field.csv"),
    index=False,
)


# =============================================================================
# 20–24 — ABSOLUTE ERROR: MAIN EFFECTS OF METHOD, GAP, SPEED
# =============================================================================

c = gap_data.dropna(
    subset=[
        "Absolute_Error_bu_ac",
        "Method",
        "Gap_Category",
        "Target_Speed_mph",
        "Field",
    ]
).copy()

main_formula = (
    "Absolute_Error_bu_ac ~ "
    "C(Method) + C(Gap_Category) + C(Target_Speed_mph) + C(Field)"
)

m20 = fit_model(
    c,
    main_formula,
    "Absolute Error — Condition Main Effects",
)

reduced = {
    "Processing Method":
        "Absolute_Error_bu_ac ~ "
        "C(Gap_Category) + C(Target_Speed_mph) + C(Field)",

    "Gap Category":
        "Absolute_Error_bu_ac ~ "
        "C(Method) + C(Target_Speed_mph) + C(Field)",

    "Target Speed":
        "Absolute_Error_bu_ac ~ "
        "C(Method) + C(Gap_Category) + C(Field)",

    "Field":
        "Absolute_Error_bu_ac ~ "
        "C(Method) + C(Gap_Category) + C(Target_Speed_mph)",
}

lrt_rows = []

for effect, f in reduced.items():
    r = fit_model(
        c, f,
        f"Absolute Error — Reduced {effect}"
    )
    lrt_rows.append(
        lrt(m20, r, effect, "Absolute Error — Condition Main Effects")
    )

pd.DataFrame(lrt_rows).to_csv(
    os.path.join(OUTPUT_DIR, "20_absolute_condition_main_effects_LRT.csv"),
    index=False,
)

coefficients(m20, "Absolute Error — Condition Main Effects").to_csv(
    os.path.join(OUTPUT_DIR, "21_absolute_condition_coefficients.csv"),
    index=False,
)

pairwise(
    m20, c, "Gap_Category", GAP_LEVELS,
    "Absolute Error — Gap Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "22_absolute_gap_pairwise.csv"),
    index=False,
)

pairwise(
    m20, c, "Target_Speed_mph", SPEED_LEVELS,
    "Absolute Error — Speed Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "23_absolute_speed_pairwise.csv"),
    index=False,
)

pairwise(
    m20, c, "Method", METHOD_LEVELS,
    "Absolute Error — Method Adjusted for Gap and Speed"
).to_csv(
    os.path.join(OUTPUT_DIR, "24_absolute_method_pairwise_adjusted.csv"),
    index=False,
)


# =============================================================================
# 30–32 — TWO-WAY INTERACTIONS
# =============================================================================

interaction_specs = [
    (
        "30_absolute_method_by_gap_interaction_LRT.csv",
        "Absolute Error — Method x Gap",
        "Processing Method x Gap Category",
        "Absolute_Error_bu_ac ~ "
        "C(Method) * C(Gap_Category) + C(Target_Speed_mph) + C(Field)",
        main_formula,
    ),
    (
        "31_absolute_method_by_speed_interaction_LRT.csv",
        "Absolute Error — Method x Speed",
        "Processing Method x Target Speed",
        "Absolute_Error_bu_ac ~ "
        "C(Method) * C(Target_Speed_mph) + C(Gap_Category) + C(Field)",
        main_formula,
    ),
    (
        "32_absolute_gap_by_speed_interaction_LRT.csv",
        "Absolute Error — Gap x Speed",
        "Gap Category x Target Speed",
        "Absolute_Error_bu_ac ~ "
        "C(Gap_Category) * C(Target_Speed_mph) + C(Method) + C(Field)",
        main_formula,
    ),
]

for filename, name, effect, full_formula, reduced_formula in interaction_specs:
    full = fit_model(c, full_formula, name)
    red = fit_model(c, reduced_formula, name + " Reduced")

    pd.DataFrame([
        lrt(full, red, effect, name)
    ]).to_csv(
        os.path.join(OUTPUT_DIR, filename),
        index=False,
    )


# =============================================================================
# 33–34 — GAP AND SPEED PAIRWISE WITHIN EACH METHOD
# =============================================================================

gap_tables = []
speed_tables = []

for method in METHOD_LEVELS:
    s = c[c["Method"].astype(str) == method].copy()

    if s.empty:
        continue

    # One record per block after selecting one processing method;
    # row remains the random intercept.
    gm = fit_model(
        s,
        "Absolute_Error_bu_ac ~ "
        "C(Gap_Category) + C(Target_Speed_mph) + C(Field)",
        f"Absolute Error — Gap within {method}",
        block_vc=False,
    )

    gpw = pairwise(
        gm, s, "Gap_Category", GAP_LEVELS,
        f"Absolute Error — Gap within {method}"
    )
    gpw.insert(0, "Method", method)
    gap_tables.append(gpw)

    sm = fit_model(
        s,
        "Absolute_Error_bu_ac ~ "
        "C(Target_Speed_mph) + C(Gap_Category) + C(Field)",
        f"Absolute Error — Speed within {method}",
        block_vc=False,
    )

    spw = pairwise(
        sm, s, "Target_Speed_mph", SPEED_LEVELS,
        f"Absolute Error — Speed within {method}"
    )
    spw.insert(0, "Method", method)
    speed_tables.append(spw)

pd.concat(gap_tables, ignore_index=True).to_csv(
    os.path.join(OUTPUT_DIR, "33_absolute_gap_pairwise_by_method.csv"),
    index=False,
)

pd.concat(speed_tables, ignore_index=True).to_csv(
    os.path.join(OUTPUT_DIR, "34_absolute_speed_pairwise_by_method.csv"),
    index=False,
)


# =============================================================================
# 40–41 — CONTINUOUS GAP DISTANCE
# =============================================================================

cg = c.copy()

cg["Gap_ft_centered"] = (
    pd.to_numeric(cg["Preceding_Gap_ft"], errors="coerce")
    - pd.to_numeric(cg["Preceding_Gap_ft"], errors="coerce").mean()
)

m40 = fit_model(
    cg,
    "Absolute_Error_bu_ac ~ "
    "C(Method) + Gap_ft_centered + C(Target_Speed_mph) + C(Field)",
    "Absolute Error — Continuous Gap",
)

m40r = fit_model(
    cg,
    "Absolute_Error_bu_ac ~ "
    "C(Method) + C(Target_Speed_mph) + C(Field)",
    "Absolute Error — Continuous Gap Reduced",
)

pd.DataFrame([
    lrt(
        m40, m40r,
        "Actual Preceding Gap Distance (ft)",
        "Absolute Error — Continuous Gap"
    )
]).to_csv(
    os.path.join(OUTPUT_DIR, "40_absolute_continuous_gap_LRT.csv"),
    index=False,
)

m41 = fit_model(
    cg,
    "Absolute_Error_bu_ac ~ "
    "C(Method) * Gap_ft_centered + C(Target_Speed_mph) + C(Field)",
    "Absolute Error — Method x Continuous Gap",
)

m41r = fit_model(
    cg,
    "Absolute_Error_bu_ac ~ "
    "C(Method) + Gap_ft_centered + C(Target_Speed_mph) + C(Field)",
    "Absolute Error — Method x Continuous Gap Reduced",
)

pd.DataFrame([
    lrt(
        m41, m41r,
        "Processing Method x Actual Gap Distance",
        "Absolute Error — Method x Continuous Gap"
    )
]).to_csv(
    os.path.join(OUTPUT_DIR, "41_absolute_method_by_continuous_gap_LRT.csv"),
    index=False,
)


# =============================================================================
# 50–58 — SIGNED ERROR
# =============================================================================

sd = data.dropna(
    subset=["Difference_YM_minus_Plot_bu_ac", "Method", "Field"]
).copy()

s50 = fit_model(
    sd,
    "Difference_YM_minus_Plot_bu_ac ~ C(Method) + C(Field)",
    "Signed Error — Method Main Effect",
)

s50r = fit_model(
    sd,
    "Difference_YM_minus_Plot_bu_ac ~ C(Field)",
    "Signed Error — Method Reduced",
)

pd.DataFrame([
    lrt(s50, s50r, "Processing Method", "Signed Error — Method Main Effect")
]).to_csv(
    os.path.join(OUTPUT_DIR, "50_signed_method_model_LRT.csv"),
    index=False,
)

pairwise(
    s50, sd, "Method", METHOD_LEVELS,
    "Signed Error — Method Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "51_signed_method_pairwise.csv"),
    index=False,
)

s52 = fit_model(
    sd,
    "Difference_YM_minus_Plot_bu_ac ~ C(Method) * C(Field)",
    "Signed Error — Method x Field",
)

s52r = fit_model(
    sd,
    "Difference_YM_minus_Plot_bu_ac ~ C(Method) + C(Field)",
    "Signed Error — Method x Field Reduced",
)

pd.DataFrame([
    lrt(
        s52, s52r,
        "Processing Method x Field",
        "Signed Error — Method x Field"
    )
]).to_csv(
    os.path.join(OUTPUT_DIR, "52_signed_method_by_field_interaction_LRT.csv"),
    index=False,
)

sc = gap_data.dropna(
    subset=[
        "Difference_YM_minus_Plot_bu_ac",
        "Method", "Gap_Category", "Target_Speed_mph", "Field",
    ]
).copy()

signed_main_formula = (
    "Difference_YM_minus_Plot_bu_ac ~ "
    "C(Method) + C(Gap_Category) + C(Target_Speed_mph) + C(Field)"
)

s53 = fit_model(
    sc,
    signed_main_formula,
    "Signed Error — Condition Main Effects",
)

signed_reduced = {
    "Processing Method":
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Gap_Category) + C(Target_Speed_mph) + C(Field)",

    "Gap Category":
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Method) + C(Target_Speed_mph) + C(Field)",

    "Target Speed":
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Method) + C(Gap_Category) + C(Field)",

    "Field":
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Method) + C(Gap_Category) + C(Target_Speed_mph)",
}

rows = []

for effect, f in signed_reduced.items():
    r = fit_model(sc, f, f"Signed Error — Reduced {effect}")
    rows.append(
        lrt(s53, r, effect, "Signed Error — Condition Main Effects")
    )

pd.DataFrame(rows).to_csv(
    os.path.join(OUTPUT_DIR, "53_signed_condition_main_effects_LRT.csv"),
    index=False,
)

pairwise(
    s53, sc, "Gap_Category", GAP_LEVELS,
    "Signed Error — Gap Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "54_signed_gap_pairwise.csv"),
    index=False,
)

pairwise(
    s53, sc, "Target_Speed_mph", SPEED_LEVELS,
    "Signed Error — Speed Main Effect"
).to_csv(
    os.path.join(OUTPUT_DIR, "55_signed_speed_pairwise.csv"),
    index=False,
)

signed_interactions = [
    (
        "56_signed_method_by_gap_interaction_LRT.csv",
        "Signed Error — Method x Gap",
        "Processing Method x Gap Category",
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Method) * C(Gap_Category) + C(Target_Speed_mph) + C(Field)",
    ),
    (
        "57_signed_method_by_speed_interaction_LRT.csv",
        "Signed Error — Method x Speed",
        "Processing Method x Target Speed",
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Method) * C(Target_Speed_mph) + C(Gap_Category) + C(Field)",
    ),
    (
        "58_signed_gap_by_speed_interaction_LRT.csv",
        "Signed Error — Gap x Speed",
        "Gap Category x Target Speed",
        "Difference_YM_minus_Plot_bu_ac ~ "
        "C(Gap_Category) * C(Target_Speed_mph) + C(Method) + C(Field)",
    ),
]

for filename, name, effect, full_formula in signed_interactions:
    full = fit_model(sc, full_formula, name)
    red = fit_model(sc, signed_main_formula, name + " Reduced")

    pd.DataFrame([
        lrt(full, red, effect, name)
    ]).to_csv(
        os.path.join(OUTPUT_DIR, filename),
        index=False,
    )


# =============================================================================
# 60–61 — LOG-ABSOLUTE-ERROR SENSITIVITY
# =============================================================================

ld = data.dropna(
    subset=["Log_Absolute_Error", "Method", "Field"]
).copy()

l60 = fit_model(
    ld,
    "Log_Absolute_Error ~ C(Method) + C(Field)",
    "Log Absolute Error — Method",
)

l60r = fit_model(
    ld,
    "Log_Absolute_Error ~ C(Field)",
    "Log Absolute Error — Method Reduced",
)

pd.DataFrame([
    lrt(l60, l60r, "Processing Method", "Log Absolute Error — Method")
]).to_csv(
    os.path.join(OUTPUT_DIR, "60_log_absolute_method_LRT.csv"),
    index=False,
)

lc = gap_data.dropna(
    subset=[
        "Log_Absolute_Error",
        "Method", "Gap_Category", "Target_Speed_mph", "Field",
    ]
).copy()

lfull = fit_model(
    lc,
    "Log_Absolute_Error ~ "
    "C(Method) + C(Gap_Category) + C(Target_Speed_mph) + C(Field)",
    "Log Absolute Error — Condition",
)

log_reduced = {
    "Processing Method":
        "Log_Absolute_Error ~ "
        "C(Gap_Category) + C(Target_Speed_mph) + C(Field)",
    "Gap Category":
        "Log_Absolute_Error ~ "
        "C(Method) + C(Target_Speed_mph) + C(Field)",
    "Target Speed":
        "Log_Absolute_Error ~ "
        "C(Method) + C(Gap_Category) + C(Field)",
}

rows = []

for effect, f in log_reduced.items():
    r = fit_model(lc, f, f"Log Absolute Error — Reduced {effect}")
    rows.append(
        lrt(lfull, r, effect, "Log Absolute Error — Condition")
    )

pd.DataFrame(rows).to_csv(
    os.path.join(OUTPUT_DIR, "61_log_absolute_condition_LRT.csv"),
    index=False,
)


# =============================================================================
# 70 — DIAGNOSTICS
# =============================================================================

diag_models = [
    (m10, "Absolute Error — Method Main Effect"),
    (m20, "Absolute Error — Condition Main Effects"),
    (s50, "Signed Error — Method Main Effect"),
    (s53, "Signed Error — Condition Main Effects"),
    (l60, "Log Absolute Error — Method"),
    (lfull, "Log Absolute Error — Condition"),
]

diag_rows = [diagnostic(m, name) for m, name in diag_models]

pd.DataFrame(diag_rows).to_csv(
    os.path.join(OUTPUT_DIR, "70_model_residual_diagnostics.csv"),
    index=False,
)


# =============================================================================
# SAVE MODEL SUMMARIES / NOTES
# =============================================================================

save_summary(m10, "model_10_absolute_method.txt")
save_summary(m20, "model_20_absolute_condition_main_effects.txt")
save_summary(m13, "model_13_absolute_method_by_field.txt")
save_summary(m40, "model_40_absolute_continuous_gap.txt")
save_summary(m41, "model_41_absolute_method_by_continuous_gap.txt")
save_summary(s50, "model_50_signed_method.txt")
save_summary(s53, "model_53_signed_condition.txt")

notes = """
FORMAL STATISTICAL ANALYSIS NOTES
=================================

Primary response:
    Absolute_Error_bu_ac

Secondary response:
    Difference_YM_minus_Plot_bu_ac

Sensitivity response:
    log(1 + Absolute_Error_bu_ac)

Random structure:
    Field_Row_ID random intercept.
    Physical_Block_ID variance component when all processing methods are
    analyzed together.

Model fitting:
    Maximum likelihood (ML), because likelihood-ratio tests compare models
    that differ in fixed effects.

Pairwise comparisons:
    Holm-adjusted p-values.

Gap categories:
    Short  = 20 ft (Field A) or 25 ft (Field B)
    Medium = 40 ft
    Long   = 80 ft

Physical Block 1:
    Excluded from gap analysis because it has no preceding experimental gap.

Important imbalance:
    4 mph is available only in some fields. Field is therefore included as
    a fixed effect. Interpret 4-mph comparisons with this design limitation.

Interactions tested separately:
    Method x Field
    Method x Gap
    Method x Speed
    Gap x Speed

No three-way interaction is fitted because the design is unbalanced and some
factor combinations have limited replication.

Supporting analysis:
    Actual preceding gap distance is also tested as a continuous variable.
"""

with open(
    os.path.join(OUTPUT_DIR, "MODEL_FORMULAS_AND_NOTES.txt"),
    "w",
    encoding="utf-8",
) as f:
    f.write(notes)


# =============================================================================
# FINISH
# =============================================================================

print("\n============================================================")
print("FORMAL STATISTICAL ANALYSIS COMPLETE")
print("============================================================")
print(f"\nInput:\n{INPUT_FILE}")
print(f"\nOutput folder:\n{OUTPUT_DIR}")

print("\nReview these files first:")
for x in [
    "10_absolute_method_model_LRT.csv",
    "12_absolute_method_pairwise.csv",
    "13_absolute_method_by_field_interaction_LRT.csv",
    "14_absolute_method_pairwise_by_field.csv",
    "20_absolute_condition_main_effects_LRT.csv",
    "22_absolute_gap_pairwise.csv",
    "23_absolute_speed_pairwise.csv",
    "30_absolute_method_by_gap_interaction_LRT.csv",
    "31_absolute_method_by_speed_interaction_LRT.csv",
    "32_absolute_gap_by_speed_interaction_LRT.csv",
    "33_absolute_gap_pairwise_by_method.csv",
    "34_absolute_speed_pairwise_by_method.csv",
    "40_absolute_continuous_gap_LRT.csv",
    "41_absolute_method_by_continuous_gap_LRT.csv",
    "50_signed_method_model_LRT.csv",
    "53_signed_condition_main_effects_LRT.csv",
    "56_signed_method_by_gap_interaction_LRT.csv",
    "57_signed_method_by_speed_interaction_LRT.csv",
    "58_signed_gap_by_speed_interaction_LRT.csv",
    "60_log_absolute_method_LRT.csv",
    "61_log_absolute_condition_LRT.csv",
    "70_model_residual_diagnostics.csv",
]:
    print(f"  - {x}")

print(
    "\nAfter it finishes, ZIP the entire 'Formal Statistical Analysis' "
    "folder and send it for interpretation."
)
