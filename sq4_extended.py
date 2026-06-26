# ============================================================
# THESIS ANALYSIS: Subquestion 4
# Governance × Market Access interactions → VC per capita
# Fixed Effects Panel Model
#
# H4a: Rule of Law × Market Access → VC
# H4b: Control of Corruption × Market Access → VC
# ============================================================

import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS
from scipy import stats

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
    for kw in keyword_options:
        for s in xl.sheet_names:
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


def get_row(res, var, label):
    try:
        c = res.params[var]
        se = res.std_errors[var]
        p = res.pvalues[var]
        stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
        return {"Variable": label, "Coef": f"{c:.3f}{stars}", "SE": f"({se:.3f})", "p": f"{p:.3f}"}
    except:
        return {"Variable": label, "Coef": "N/A", "SE": "", "p": ""}


# -------------------------------------------------------
# 3. LOAD DATA
# -------------------------------------------------------
xl = pd.ExcelFile(FILE_PATH)
print("\nLoaded workbook successfully.")
print("Available sheets:")
for s in xl.sheet_names:
    print(f" - {s}")


sheet_rol = find_sheet(xl, ["Rule of Law (Gov)", "Rule of Law"])
sheet_coc = find_sheet(xl, ["Control of Corruption (Gov)", "Control of Corruption"])
sheet_vc = find_sheet(xl, ["Venture Capital (F)", "Venture Capital"])
sheet_gdp = find_sheet(xl, ["GDP (MA)", "GDP"])
sheet_pop = find_sheet(xl, ["Population (MA)", "Population"])
sheet_cons = find_sheet(xl, ["Household final Consumption (MA", "Household final Consumption"])
sheet_trade = find_sheet(xl, ["ImpExp (MA)", "ImpExp"])

print("\nUsing sheets:")
print(f" - Rule of Law: {sheet_rol}")
print(f" - Control of Corruption: {sheet_coc}")
print(f" - Venture Capital: {sheet_vc}")
print(f" - GDP: {sheet_gdp}")
print(f" - Population: {sheet_pop}")
print(f" - Household final Consumption: {sheet_cons}")
print(f" - ImpExp: {sheet_trade}")


rol = load_norm_sheet(xl, sheet_rol, "rol_norm")
coc = load_norm_sheet(xl, sheet_coc, "corrupt_norm")
gdp = load_sheet_subset(xl, sheet_gdp, ["Country", "Year", "Value GDP"], {"Value GDP": "gdp_value"})
pop = load_sheet_subset(xl, sheet_pop, ["Country", "Year", "Value Pop"], {"Value Pop": "population"})
cons = load_norm_sheet(xl, sheet_cons, "consumption_norm")
trade = load_norm_sheet(xl, sheet_trade, "trade_norm")

vc_raw = pd.read_excel(xl, sheet_name=sheet_vc)
vc_raw.columns = [str(c).strip() for c in vc_raw.columns]
vc_raw = clean_country_names(vc_raw)

vc_expected = [
    "Country",
    "Year",
    "Value Venture Capital (Total VC deals (in M USD))",
    "Population",
    "Value Venture capital (Total VC Deals (in M USD/1 million population)",
    "Normalized (0-1)"
]

if all(col in vc_raw.columns for col in vc_expected):
    vc = vc_raw[vc_expected].copy()
    vc = vc.rename(columns={
        "Value Venture Capital (Total VC deals (in M USD))": "vc_total_usd",
        "Population": "population_vc",
        "Value Venture capital (Total VC Deals (in M USD/1 million population)": "vc_per_cap",
        "Normalized (0-1)": "vc_norm"
    })
else:
    raise ValueError(
        f"VC sheet '{sheet_vc}' does not match expected columns.\n"
        f"Available columns: {list(vc_raw.columns)}"
    )

for col in ["vc_total_usd", "population_vc", "vc_per_cap", "vc_norm"]:
    vc[col] = to_numeric_series(vc[col])


# -------------------------------------------------------
# 4. MERGE INTO PANEL
# -------------------------------------------------------
panel = rol.merge(coc, on=["Country", "Year"], how="inner")
panel = panel.merge(vc[["Country", "Year", "vc_per_cap"]], on=["Country", "Year"], how="left")
panel = panel.merge(gdp, on=["Country", "Year"], how="left")
panel = panel.merge(pop, on=["Country", "Year"], how="left")
panel = panel.merge(cons, on=["Country", "Year"], how="left")
panel = panel.merge(trade, on=["Country", "Year"], how="left")


# -------------------------------------------------------
# 5. FILTER & TRANSFORM DATA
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

df["rol_x_consumption"] = df["rol_norm"] * df["consumption_norm"]
df["rol_x_trade"] = df["rol_norm"] * df["trade_norm"]
df["rol_x_gdp"] = df["rol_norm"] * df["gdp_norm"] if "gdp_norm" in df.columns else df["rol_norm"] * np.nan

df["coc_x_consumption"] = df["corrupt_norm"] * df["consumption_norm"]
df["coc_x_trade"] = df["corrupt_norm"] * df["trade_norm"]
df["coc_x_gdp"] = df["corrupt_norm"] * df["gdp_norm"] if "gdp_norm" in df.columns else df["corrupt_norm"] * np.nan

drop_cols = [
    "vc_log", "corrupt_norm", "rol_norm", "gdp_log", "pop_log",
    "consumption_norm", "trade_norm"
]
df_model = df.dropna(subset=drop_cols).copy()

print(f"\n✓ Panel ready: {len(df_model)} obs | {df_model['Country'].nunique()} countries | Years: {sorted(df_model['Year'].unique())}\n")

# -------------------------------------------------------
# 6. DESCRIPTIVE STATS
# -------------------------------------------------------
print("=== DESCRIPTIVE STATISTICS — Market Access Indicators ===")
print(df_model[["consumption_norm", "trade_norm"]].describe().round(3))

print("\n=== CORRELATIONS: Governance × Market Access ===")
corr_vars = ["vc_log", "rol_norm", "corrupt_norm", "consumption_norm", "trade_norm"]
print(df_model[corr_vars].corr().round(3))

# -------------------------------------------------------
# 7. FIXED EFFECTS INTERACTION MODELS
# -------------------------------------------------------
df_fe = df_model.set_index(["Country", "Year"])
controls = "+ gdp_log + pop_log"

mod_rol_cons = PanelOLS.from_formula(
    f"vc_log ~ rol_norm + consumption_norm + rol_x_consumption {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

mod_rol_trade = PanelOLS.from_formula(
    f"vc_log ~ rol_norm + trade_norm + rol_x_trade {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

mod_coc_cons = PanelOLS.from_formula(
    f"vc_log ~ corrupt_norm + consumption_norm + coc_x_consumption {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

mod_coc_trade = PanelOLS.from_formula(
    f"vc_log ~ corrupt_norm + trade_norm + coc_x_trade {controls} + EntityEffects + TimeEffects",
    data=df_fe
).fit(cov_type="clustered", cluster_entity=True)

# -------------------------------------------------------
# 8. PRINT RESULTS
# -------------------------------------------------------
models = {
    "M15: RoL × Consumption": (mod_rol_cons, "rol_norm", "consumption_norm", "rol_x_consumption"),
    "M16: RoL × Trade": (mod_rol_trade, "rol_norm", "trade_norm", "rol_x_trade"),
    "M17: CoC × Consumption": (mod_coc_cons, "corrupt_norm", "consumption_norm", "coc_x_consumption"),
    "M18: CoC × Trade": (mod_coc_trade, "corrupt_norm", "trade_norm", "coc_x_trade"),
}

for name, (res, gov, mkt, inter) in models.items():
    print(f"\n{'='*60}")
    print(name)
    print(f"{'='*60}")
    print(res.summary)

# -------------------------------------------------------
# 9. CLEAN SUMMARY TABLE
# -------------------------------------------------------
rows = []
for name, (res, gov, mkt, inter) in models.items():
    rows.append({"Variable": f"--- {name} ---", "Coef": "", "SE": "", "p": ""})
    rows.append(get_row(res, gov, "Governance (main effect)"))
    rows.append(get_row(res, mkt, "Market Access (main effect)"))
    rows.append(get_row(res, inter, "Interaction term ★"))

summary_df = pd.DataFrame(rows)
print("\n=== SUMMARY TABLE SQ4 EXTENDED ===")
print(summary_df.to_string(index=False))
summary_df.to_csv("results_sq4_extended.csv", index=False)
print("\n✓ Results saved to results_sq4_extended.csv")

# -------------------------------------------------------
# 10. MARGINAL EFFECTS PLOT
# -------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle(
    "Marginal Effects of Governance on VC\nat Different Levels of Market Access",
    fontsize=14,
    fontweight="bold",
    y=1.02
)

plot_configs = [
    (axes[0, 0], mod_rol_cons, "rol_norm", "rol_x_consumption", "Rule of Law", "Consumption", "M15"),
    (axes[0, 1], mod_rol_trade, "rol_norm", "rol_x_trade", "Rule of Law", "Trade", "M16"),
    (axes[1, 0], mod_coc_cons, "corrupt_norm", "coc_x_consumption", "Corruption Control", "Consumption", "M17"),
    (axes[1, 1], mod_coc_trade, "corrupt_norm", "coc_x_trade", "Corruption Control", "Trade", "M18"),
]

mkt_range = np.linspace(0, 1, 100)

for ax, res, gov_var, inter_var, gov_label, mkt_label, model_name in plot_configs:
    try:
        b_gov = res.params[gov_var]
        b_inter = res.params[inter_var]
        cov = res.cov
        var_gov = cov.loc[gov_var, gov_var]
        var_inter = cov.loc[inter_var, inter_var]
        cov_gi = cov.loc[gov_var, inter_var]

        marginal = b_gov + b_inter * mkt_range
        se_marginal = np.sqrt(var_gov + (mkt_range ** 2) * var_inter + 2 * mkt_range * cov_gi)

        ax.plot(mkt_range, marginal, color="steelblue", linewidth=2)
        ax.fill_between(
            mkt_range,
            marginal - 1.96 * se_marginal,
            marginal + 1.96 * se_marginal,
            alpha=0.2,
            color="steelblue"
        )
        ax.axhline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"{model_name}: {gov_label} × {mkt_label}", fontsize=10)
        ax.set_xlabel(f"{mkt_label} (0–1)", fontsize=9)
        ax.set_ylabel("Marginal effect on log(VC)", fontsize=9)
    except Exception as e:
        ax.text(0.5, 0.5, f"Insufficient data\n{e}", ha="center", va="center", transform=ax.transAxes)

plt.tight_layout()
plt.savefig("figure_sq4_marginal_effects.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Marginal effects plot saved: figure_sq4_marginal_effects.png")