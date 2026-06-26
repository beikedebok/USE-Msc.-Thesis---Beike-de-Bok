# ============================================================
# THESIS ANALYSIS: Subquestion 3
# Governance × Finance (Domestic Credit) interactions → VC per capita
# Extended dataset version
#
# H3a: Rule of Law × Domestic Credit → VC
# H3b: Control of Corruption × Domestic Credit → VC
# ============================================================

import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
from scipy import stats
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

# -------------------------------------------------------
# 1. SETTINGS
# -------------------------------------------------------
FILE_PATH = "Thesis Dataset Extended.xlsx"
START_YEAR = 2019
END_YEAR = 2024

# -------------------------------------------------------
# 2. HELPER FUNCTIONS
# -------------------------------------------------------
def clean_country_names(df, country_col="Country"):
    if country_col in df.columns:
        df[country_col] = (
            df[country_col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
    return df


def to_numeric_series(series):
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def load_sheet_subset(xl, sheet_name, keep_cols, rename_map=None):
    df = pd.read_excel(xl, sheet_name=sheet_name)
    df.columns = [str(c).strip() for c in df.columns]
    df = clean_country_names(df)

    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Sheet '{sheet_name}' is missing expected columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df[keep_cols].copy()

    if rename_map:
        df = df.rename(columns=rename_map)

    for col in df.columns:
        if col not in ["Country", "Year"]:
            df[col] = to_numeric_series(df[col])

    return df


def find_sheet(xl, keyword_options):
    sheet_names = xl.sheet_names
    for kw in keyword_options:
        for s in sheet_names:
            if kw.lower() in s.lower():
                return s
    raise ValueError(f"Could not find sheet using keywords: {keyword_options}")


def load_norm_sheet(xl, sheet_name, out_name):
    df = pd.read_excel(xl, sheet_name=sheet_name)
    df.columns = [str(c).strip() for c in df.columns]
    df = clean_country_names(df)

    norm_col = None
    for c in ["Normalized (0-1)", "Normalized value", "Normalized Value", "Normalized 0-1"]:
        if c in df.columns:
            norm_col = c
            break

    if norm_col is None:
        raise ValueError(
            f"Sheet '{sheet_name}' is missing a normalized column.\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df[["Country", "Year", norm_col]].copy()
    df = df.rename(columns={norm_col: out_name})
    df[out_name] = to_numeric_series(df[out_name])
    return df


def get_model_row(res, var, label):
    try:
        coef = res.params[var]
        se = res.std_errors[var]
        p = res.pvalues[var]
        stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
        return {
            "Variable": label,
            "Coef": f"{coef:.3f}{stars}",
            "SE": f"({se:.3f})",
            "p": f"{p:.3f}"
        }
    except Exception:
        return {
            "Variable": label,
            "Coef": "N/A",
            "SE": "",
            "p": ""
        }


# -------------------------------------------------------
# 3. LOAD DATA
# -------------------------------------------------------
xl = pd.ExcelFile(FILE_PATH)
print("\nLoaded workbook successfully.")
print("Available sheets:")
for s in xl.sheet_names:
    print(f" - {s}")


sheet_rol = find_sheet(xl, ["Rule of Law Gov", "Rule of Law"])
sheet_coc = find_sheet(xl, ["Control of Corruption Gov", "Control of Corruption"])
sheet_vc = find_sheet(xl, ["Venture Capital F", "Venture Capital"])
sheet_gdp = find_sheet(xl, ["GDP MA", "GDP"])
sheet_pop = find_sheet(xl, ["Population MA", "Population"])
sheet_credit = find_sheet(xl, ["Domestic credit F", "Domestic credit"])

print("\nUsing sheets:")
print(f" - Rule of Law: {sheet_rol}")
print(f" - Control of Corruption: {sheet_coc}")
print(f" - Venture Capital: {sheet_vc}")
print(f" - GDP: {sheet_gdp}")
print(f" - Population: {sheet_pop}")
print(f" - Domestic Credit: {sheet_credit}")


rol = load_norm_sheet(xl, sheet_rol, "rol_norm")
coc = load_norm_sheet(xl, sheet_coc, "corrupt_norm")
credit = load_norm_sheet(xl, sheet_credit, "credit_norm")

gdp = load_sheet_subset(
    xl,
    sheet_gdp,
    keep_cols=["Country", "Year", "Value GDP"],
    rename_map={"Value GDP": "gdp_value"}
)

pop = load_sheet_subset(
    xl,
    sheet_pop,
    keep_cols=["Country", "Year", "Value Pop"],
    rename_map={"Value Pop": "population"}
)

vc_raw = pd.read_excel(xl, sheet_name=sheet_vc)
vc_raw.columns = [str(c).strip() for c in vc_raw.columns]
vc_raw = clean_country_names(vc_raw)

expected_vc_cols = ["Country", "Year", "VC", "Population", "VC per capita", "Normalized 0-1"]
if all(col in vc_raw.columns for col in expected_vc_cols):
    vc = vc_raw[expected_vc_cols].copy()
    vc = vc.rename(columns={
        "VC": "vc_total_usd",
        "Population": "population_vc",
        "VC per capita": "vc_per_cap",
        "Normalized 0-1": "vc_norm"
    })
else:
    vc = vc_raw.iloc[:, :6].copy()
    vc.columns = ["Country", "Year", "vc_total_usd", "population_vc", "vc_per_cap", "vc_norm"]

for col in ["vc_total_usd", "population_vc", "vc_per_cap", "vc_norm"]:
    if col in vc.columns:
        vc[col] = to_numeric_series(vc[col])

# -------------------------------------------------------
# 4. MERGE INTO PANEL
# -------------------------------------------------------
panel = rol.merge(coc, on=["Country", "Year"], how="inner")
panel = panel.merge(vc[["Country", "Year", "vc_per_cap"]], on=["Country", "Year"], how="left")
panel = panel.merge(gdp, on=["Country", "Year"], how="left")
panel = panel.merge(pop, on=["Country", "Year"], how="left")
panel = panel.merge(credit, on=["Country", "Year"], how="left")

# -------------------------------------------------------
# 5. FILTER & TRANSFORM
# -------------------------------------------------------
vc_countries = vc.dropna(subset=["vc_per_cap"])["Country"].unique()

df = panel[
    (panel["Year"] >= START_YEAR) &
    (panel["Year"] <= END_YEAR) &
    (panel["Country"].isin(vc_countries))
].copy()

df["vc_log"] = np.log1p(df["vc_per_cap"])
df["gdp_log"] = np.log(df["gdp_value"])
df["pop_log"] = np.log(df["population"])

df["rol_x_credit"] = df["rol_norm"] * df["credit_norm"]
df["coc_x_credit"] = df["corrupt_norm"] * df["credit_norm"]

required_cols = [
    "vc_log", "rol_norm", "corrupt_norm",
    "credit_norm", "gdp_log", "pop_log",
    "rol_x_credit", "coc_x_credit"
]

df_model = df.dropna(subset=required_cols).copy()

print("\n============================================================")
print("PANEL READY")
print("============================================================")
print(f"Observations: {len(df_model)}")
print(f"Countries:    {df_model['Country'].nunique()}")
print(f"Years:        {sorted(df_model['Year'].unique())}")
print("============================================================\n")

# -------------------------------------------------------
# 6. DESCRIPTIVE STATS
# -------------------------------------------------------
print("=== DESCRIPTIVE STATISTICS ===")
desc_vars = ["vc_log", "vc_per_cap", "rol_norm", "corrupt_norm", "credit_norm", "gdp_log", "pop_log"]
print(df_model[desc_vars].describe().round(3))

# -------------------------------------------------------
# 7. CORRELATION MATRIX
# -------------------------------------------------------
print("\n=== CORRELATIONS: Governance × Finance ===")
corr_vars = ["vc_log", "rol_norm", "corrupt_norm", "credit_norm"]
print(df_model[corr_vars].corr().round(3))

# -------------------------------------------------------
# 8. SCATTER PLOTS
# -------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

plot_data = df_model.dropna(subset=["credit_norm", "vc_log", "rol_norm", "corrupt_norm"]).copy()

x1 = plot_data["credit_norm"]
y1 = plot_data["vc_log"]
axes[0].scatter(x1, y1, alpha=0.55, edgecolors="k", linewidths=0.3)
if len(plot_data) > 1 and x1.nunique() > 1:
    m, b, r, p, _ = stats.linregress(x1, y1)
    xline = np.linspace(x1.min(), x1.max(), 100)
    axes[0].plot(xline, m * xline + b, color="red", linewidth=1.5, label=f"r={r:.2f}, p={p:.3f}")
    axes[0].legend()
axes[0].set_xlabel("Domestic Credit (norm 0–1)")
axes[0].set_ylabel("VC per capita (log)")
axes[0].set_title("Domestic Credit vs VC")

x2 = plot_data["credit_norm"]
y2 = plot_data["rol_norm"]
axes[1].scatter(x2, y2, alpha=0.55, edgecolors="k", linewidths=0.3, color="steelblue")
if len(plot_data) > 1 and x2.nunique() > 1:
    m2, b2, r2, p2, _ = stats.linregress(x2, y2)
    xline2 = np.linspace(x2.min(), x2.max(), 100)
    axes[1].plot(xline2, m2 * xline2 + b2, color="red", linewidth=1.5, label=f"r={r2:.2f}, p={p2:.3f}")
    axes[1].legend()
axes[1].set_xlabel("Domestic Credit (norm 0–1)")
axes[1].set_ylabel("Rule of Law (norm 0–1)")
axes[1].set_title("Domestic Credit vs Rule of Law")

x3 = plot_data["credit_norm"]
y3 = plot_data["corrupt_norm"]
axes[2].scatter(x3, y3, alpha=0.55, edgecolors="k", linewidths=0.3, color="darkorange")
if len(plot_data) > 1 and x3.nunique() > 1:
    m3, b3, r3, p3, _ = stats.linregress(x3, y3)
    xline3 = np.linspace(x3.min(), x3.max(), 100)
    axes[2].plot(xline3, m3 * xline3 + b3, color="red", linewidth=1.5, label=f"r={r3:.2f}, p={p3:.3f}")
    axes[2].legend()
axes[2].set_xlabel("Domestic Credit (norm 0–1)")
axes[2].set_ylabel("Control of Corruption (norm 0–1)")
axes[2].set_title("Domestic Credit vs Corruption Control")

plt.suptitle("SQ3 Extended — Finance Indicator (Domestic Credit): Bivariate Relationships",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figure_sq3_extended_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✓ Scatter plots saved: figure_sq3_extended_scatter.png")

# -------------------------------------------------------
# 9. FIXED EFFECTS PANEL MODELS
# -------------------------------------------------------
df_fe = df_model.set_index(["Country", "Year"])
controls = "+ gdp_log + pop_log"

mod_rol_credit = PanelOLS.from_formula(
    f"vc_log ~ rol_norm + credit_norm + rol_x_credit {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

mod_coc_credit = PanelOLS.from_formula(
    f"vc_log ~ corrupt_norm + credit_norm + coc_x_credit {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

mod_joint = PanelOLS.from_formula(
    f"vc_log ~ rol_norm + corrupt_norm + credit_norm + rol_x_credit + coc_x_credit {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

# -------------------------------------------------------
# 10. MODEL OUTPUT
# -------------------------------------------------------
print("\n" + "=" * 70)
print("MODEL 12 — Rule of Law × Domestic Credit (H3a)")
print("=" * 70)
print(mod_rol_credit.summary)

print("\n" + "=" * 70)
print("MODEL 13 — Control of Corruption × Domestic Credit (H3b)")
print("=" * 70)
print(mod_coc_credit.summary)

print("\n" + "=" * 70)
print("MODEL 14 — Joint model (both governance × credit)")
print("=" * 70)
print(mod_joint.summary)

# -------------------------------------------------------
# 11. SUMMARY TABLE
# -------------------------------------------------------
rows = [
    {"Variable": "--- Model 12: RoL × Credit ---", "Coef": "", "SE": "", "p": ""},
    get_model_row(mod_rol_credit, "rol_norm", "Rule of Law (main effect)"),
    get_model_row(mod_rol_credit, "credit_norm", "Domestic Credit (main effect)"),
    get_model_row(mod_rol_credit, "rol_x_credit", "Interaction term ★ (RoL × Credit)"),

    {"Variable": "--- Model 13: CoC × Credit ---", "Coef": "", "SE": "", "p": ""},
    get_model_row(mod_coc_credit, "corrupt_norm", "Control of Corruption (main effect)"),
    get_model_row(mod_coc_credit, "credit_norm", "Domestic Credit (main effect)"),
    get_model_row(mod_coc_credit, "coc_x_credit", "Interaction term ★ (CoC × Credit)"),

    {"Variable": "--- Model 14: Joint ---", "Coef": "", "SE": "", "p": ""},
    get_model_row(mod_joint, "rol_norm", "Rule of Law (main effect)"),
    get_model_row(mod_joint, "corrupt_norm", "Control of Corruption (main effect)"),
    get_model_row(mod_joint, "credit_norm", "Domestic Credit (main effect)"),
    get_model_row(mod_joint, "rol_x_credit", "Interaction RoL × Credit ★"),
    get_model_row(mod_joint, "coc_x_credit", "Interaction CoC × Credit ★"),
]

summary_df = pd.DataFrame(rows)

print("\n=== SUMMARY TABLE SQ3 EXTENDED ===")
print(summary_df.to_string(index=False))

summary_df.to_csv("results_sq3_extended.csv", index=False)
print("\n✓ Results saved to results_sq3_extended.csv")

# -------------------------------------------------------
# 12. MARGINAL EFFECTS PLOT -> DELTA METHOD WITH COVARIANCE
# -------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(
    "Marginal Effect of Governance on VC\nat Different Levels of Domestic Credit",
    fontsize=13,
    fontweight="bold"
)

credit_range = np.linspace(0, 1, 100)

for ax, res, gov_var, inter_var, gov_label, model_name in [
    (axes[0], mod_rol_credit, "rol_norm", "rol_x_credit", "Rule of Law", "M13"),
    (axes[1], mod_coc_credit, "corrupt_norm", "coc_x_credit", "Control of Corruption", "M14"),
]:
    try:
        b_gov = res.params[gov_var]
        b_inter = res.params[inter_var]

        cov = res.cov
        var_gov = cov.loc[gov_var, gov_var]
        var_inter = cov.loc[inter_var, inter_var]
        cov_gi = cov.loc[gov_var, inter_var]

        marginal = b_gov + b_inter * credit_range
        se_marginal = np.sqrt(var_gov + (credit_range ** 2) * var_inter + 2 * credit_range * cov_gi)

        ax.plot(credit_range, marginal, color="steelblue", linewidth=2)
        ax.fill_between(
            credit_range,
            marginal - 1.96 * se_marginal,
            marginal + 1.96 * se_marginal,
            alpha=0.2,
            color="steelblue"
        )
        ax.axhline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"{model_name}: {gov_label} × Domestic Credit", fontsize=11)
        ax.set_xlabel("Domestic Credit (normalised 0–1)", fontsize=10)
        ax.set_ylabel("Marginal effect on log(VC)", fontsize=10)
    except Exception as e:
        ax.text(0.5, 0.5, f"Insufficient data\n{e}", ha="center", va="center", transform=ax.transAxes)

plt.tight_layout()
plt.savefig("figure_sq3_extended_marginal_effects.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Marginal effects plot saved: figure_sq3_extended_marginal_effects.png")
