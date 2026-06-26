# ============================================================
# THESIS ANALYSIS: Subquestions 1 & 2 — EXTENDED DATASET
# Governance (Rule of Law + Control of Corruption) & VC per capita
# Fixed Effects Panel Model
# Beike de Bok — Utrecht University
# ============================================================

import pandas as pd
import numpy as np
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from linearmodels.panel import PanelOLS
from linearmodels.panel import PooledOLS
from scipy import stats

warnings.filterwarnings('ignore')

DATAFILE = "Thesis Dataset Extended.xlsx"

# -------------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------------
xl = pd.ExcelFile(DATAFILE)
print("Sheets found:", xl.sheet_names)

coc = pd.read_excel(xl, 'Control of Corruption (Gov)')[['Country', 'Year', 'Normalized (0-1)']].rename(
    columns={'Normalized (0-1)': 'corrupt_norm'})

rol = pd.read_excel(xl, 'Rule of Law (Gov)')[['Country', 'Year', 'Normalized (0-1)']].rename(
    columns={'Normalized (0-1)': 'rol_norm'})

vc_raw  = pd.read_excel(xl, 'Venture Capital (F)')
gdp_raw = pd.read_excel(xl, 'GDP (MA)')
pop_raw = pd.read_excel(xl, 'Population (MA)')
hhc_raw = pd.read_excel(xl, 'Household final Consumption (MA')

print("\nVC columns:",     vc_raw.columns.tolist())
print("GDP columns:",     gdp_raw.columns.tolist())
print("Pop columns:",     pop_raw.columns.tolist())
print("HHinCap columns:", hhc_raw.columns.tolist())

# -------------------------------------------------------
# 2. CLEAN DATA
# -------------------------------------------------------
def clean_norm(df, norm_col, new_name):
    df = df.copy()
    df[norm_col] = pd.to_numeric(df[norm_col], errors='coerce')
    df = df.rename(columns={norm_col: new_name})
    return df[['Country', 'Year', new_name]]

coc = clean_norm(coc, 'corrupt_norm', 'corrupt_norm')
rol = clean_norm(rol, 'rol_norm',     'rol_norm')

# VC: pick column by position (Country, Year, vc_total, population, vc_per_cap, vc_norm)
vc_raw.columns = [str(c).strip() for c in vc_raw.columns]
vc_cols = vc_raw.columns.tolist()
if len(vc_cols) >= 5:
    vc = vc_raw.iloc[:, [0, 1, 4]].copy()
elif len(vc_cols) == 4:
    vc = vc_raw.iloc[:, [0, 1, 3]].copy()
else:
    vc = vc_raw.iloc[:, [0, 1, 2]].copy()
vc.columns = ['Country', 'Year', 'vc_per_cap']
vc['vc_per_cap'] = pd.to_numeric(vc['vc_per_cap'], errors='coerce')
vc['Year']       = pd.to_numeric(vc['Year'],       errors='coerce')

# GDP: find value column by keyword
gdp_raw.columns = [str(c).strip() for c in gdp_raw.columns]
gdp_val_col = [c for c in gdp_raw.columns if 'gdp' in c.lower() or 'GDP' in c or 'Value' in c]
gdp = gdp_raw[['Country', 'Year', gdp_val_col[0]]].copy() if gdp_val_col else gdp_raw.iloc[:, [0,1,2]].copy()
gdp.columns = ['Country', 'Year', 'gdp']
gdp['gdp'] = pd.to_numeric(gdp['gdp'], errors='coerce')

# Population
pop_raw.columns = [str(c).strip() for c in pop_raw.columns]
pop_val_col = [c for c in pop_raw.columns if 'pop' in c.lower() or 'Value' in c]
pop = pop_raw[['Country', 'Year', pop_val_col[0]]].copy() if pop_val_col else pop_raw.iloc[:, [0,1,2]].copy()
pop.columns = ['Country', 'Year', 'population']
pop['population'] = pd.to_numeric(pop['population'], errors='coerce')

# Household consumption
hhc_raw.columns  = [str(c).strip() for c in hhc_raw.columns]
hhc_norm_col = [c for c in hhc_raw.columns if 'norm' in c.lower()]
hhc = hhc_raw[['Country', 'Year', hhc_norm_col[0]]].copy() if hhc_norm_col else hhc_raw.iloc[:, [0,1,-1]].copy()
hhc.columns = ['Country', 'Year', 'consumption_norm']
hhc['consumption_norm'] = pd.to_numeric(hhc['consumption_norm'], errors='coerce')

# -------------------------------------------------------
# 3. MERGE INTO PANEL
# -------------------------------------------------------
panel = coc.merge(rol, on=['Country', 'Year'], how='outer')
panel = panel.merge(vc,  on=['Country', 'Year'], how='left')
panel = panel.merge(gdp, on=['Country', 'Year'], how='left')
panel = panel.merge(pop, on=['Country', 'Year'], how='left')
panel = panel.merge(hhc, on=['Country', 'Year'], how='left')
panel['Year'] = pd.to_numeric(panel['Year'], errors='coerce')

# -------------------------------------------------------
# 4. FILTER & TRANSFORM
# -------------------------------------------------------
vc_countries = vc.dropna(subset=['vc_per_cap'])['Country'].unique()

df = panel[
    (panel['Year'] >= 2019) &
    (panel['Year'] <= 2024) &
    (panel['Country'].isin(vc_countries))
].copy()

df['vc_log']  = np.log1p(df['vc_per_cap'])
df['gdp_log'] = np.log(df['gdp'].replace(0, np.nan))
df['pop_log'] = np.log(df['population'].replace(0, np.nan))

df_model = df.dropna(subset=['vc_log', 'corrupt_norm', 'rol_norm', 'gdp_log', 'pop_log']).copy()

print(f"\n✓ Panel ready: {len(df_model)} obs | {df_model['Country'].nunique()} countries")
print(f"  Years: {sorted(df_model['Year'].unique())}")
print(f"  Countries: {sorted(df_model['Country'].unique())}\n")

# -------------------------------------------------------
# 5. DESCRIPTIVE STATS
# -------------------------------------------------------
desc_vars = ['vc_log', 'vc_per_cap', 'rol_norm', 'corrupt_norm', 'gdp_log', 'pop_log', 'consumption_norm']
available = [v for v in desc_vars if v in df_model.columns]
print("=== DESCRIPTIVE STATISTICS ===")
print(df_model[available].describe().round(3))

corr_vars = ['vc_log', 'rol_norm', 'corrupt_norm', 'gdp_log']
if 'consumption_norm' in df_model.columns:
    corr_vars.append('consumption_norm')
print("\n=== CORRELATION MATRIX ===")
print(df_model[corr_vars].corr().round(3))

# -------------------------------------------------------
# 6. VISUALS
# -------------------------------------------------------
# Scatter plots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Governance Indicators vs VC per Capita (log) — Africa 2019–2024", fontsize=13, fontweight='bold')
for ax, xvar, xlabel, color in zip(
    axes,
    ['rol_norm', 'corrupt_norm'],
    ['Rule of Law (normalized 0–1)', 'Control of Corruption (normalized 0–1)'],
    ['steelblue', 'darkorange']
):
    ax.scatter(df_model[xvar], df_model['vc_log'], alpha=0.45, color=color,
               edgecolors='white', linewidths=0.4, s=50)
    m, b, r, p, se = stats.linregress(df_model[xvar].dropna(),
                                       df_model.loc[df_model[xvar].notna(), 'vc_log'])
    x_line = np.linspace(df_model[xvar].min(), df_model[xvar].max(), 100)
    ax.plot(x_line, m*x_line + b, color='red', linewidth=1.8, label=f'r={r:.2f}, p={p:.3f}')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("VC per capita (log)", fontsize=11)
    ax.set_title(xlabel.split('(')[0].strip(), fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figure_sq1_sq2_scatter.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved figure_sq1_sq2_scatter.png")

# Boxplots by tercile
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("VC per Capita (log) by Governance Tercile — Africa 2019–2024", fontsize=13, fontweight='bold')
for ax, xvar, title, color_list in zip(
    axes,
    ['rol_norm', 'corrupt_norm'],
    ['Rule of Law', 'Control of Corruption'],
    [['#c6dbef', '#4292c6', '#08306b'], ['#fdd0a2', '#f16913', '#7f2704']]
):
    df_model[f'{xvar}_tercile'] = pd.qcut(df_model[xvar], q=3, labels=['Low', 'Medium', 'High'])
    groups = [df_model[df_model[f'{xvar}_tercile'] == t]['vc_log'].dropna() for t in ['Low', 'Medium', 'High']]
    bp = ax.boxplot(groups, patch_artist=True, labels=['Low', 'Medium', 'High'])
    for patch, color in zip(bp['boxes'], color_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_xlabel(f"{title} Tercile", fontsize=11)
    ax.set_ylabel("VC per capita (log)", fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("figure_sq1_sq2_boxplot.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved figure_sq1_sq2_boxplot.png")

# Heatmap
fig, ax = plt.subplots(figsize=(7, 5))
corr_matrix = df_model[corr_vars].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            mask=mask, ax=ax, linewidths=0.5, annot_kws={'size': 11})
ax.set_title("Correlation Matrix — Key Variables (2019–2024)", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("figure_sq1_sq2_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved figure_sq1_sq2_heatmap.png")

# -------------------------------------------------------
# 7. FIXED EFFECTS PANEL MODELS
# -------------------------------------------------------
df_fe = df_model.set_index(['Country', 'Year'])

res1 = PanelOLS.from_formula('vc_log ~ rol_norm + gdp_log + pop_log + EntityEffects + TimeEffects', data=df_fe).fit(cov_type='clustered', cluster_entity=True)
res2 = PanelOLS.from_formula('vc_log ~ corrupt_norm + gdp_log + pop_log + EntityEffects + TimeEffects', data=df_fe).fit(cov_type='clustered', cluster_entity=True)
res3 = PanelOLS.from_formula('vc_log ~ rol_norm + corrupt_norm + gdp_log + pop_log + EntityEffects + TimeEffects', data=df_fe).fit(cov_type='clustered', cluster_entity=True)

# -------------------------------------------------------
# 8. POOLED OLS ROBUSTNESS
# -------------------------------------------------------
res4 = PooledOLS.from_formula('vc_log ~ rol_norm + gdp_log + pop_log', data=df_fe).fit(cov_type='robust')
res5 = PooledOLS.from_formula('vc_log ~ corrupt_norm + gdp_log + pop_log', data=df_fe).fit(cov_type='robust')
res6 = PooledOLS.from_formula('vc_log ~ rol_norm + corrupt_norm + gdp_log + pop_log', data=df_fe).fit(cov_type='robust')

# -------------------------------------------------------
# 9. PRINT RESULTS
# -------------------------------------------------------
for label, res in [
    ("MODEL 1 (FE) — Rule of Law → VC  [SQ1]", res1),
    ("MODEL 2 (FE) — Corruption → VC   [SQ2]", res2),
    ("MODEL 3 (FE) — Both → VC         [Baseline]", res3),
    ("MODEL 4 (OLS) — Rule of Law → VC [SQ1 robustness]", res4),
    ("MODEL 5 (OLS) — Corruption → VC  [SQ2 robustness]", res5),
    ("MODEL 6 (OLS) — Both → VC        [Joint robustness]", res6),
]:
    print("\n" + "="*65)
    print(label)
    print("="*65)
    print(res.summary)

# -------------------------------------------------------
# 10. SUMMARY TABLE → CSV
# -------------------------------------------------------
def extract(res, var, label):
    try:
        coef  = res.params[var]
        se    = res.std_errors[var]
        t     = res.tstats[var]
        p     = res.pvalues[var]
        stars = '***' if p<0.01 else ('**' if p<0.05 else ('*' if p<0.1 else ''))
        return {'Variable': label, 'Coef': f"{coef:.3f}{stars}", 'SE': f"({se:.3f})", 't': f"{t:.2f}", 'p': f"{p:.3f}"}
    except:
        return {'Variable': label, 'Coef': 'n/a', 'SE': '', 't': '', 'p': ''}

rows = [
    extract(res1, 'rol_norm',     'Rule of Law (M1 FE)'),
    extract(res2, 'corrupt_norm', 'Corruption Control (M2 FE)'),
    extract(res3, 'rol_norm',     'Rule of Law (M3 FE, joint)'),
    extract(res3, 'corrupt_norm', 'Corruption Control (M3 FE, joint)'),
    extract(res4, 'rol_norm',     'Rule of Law (M4 OLS)'),
    extract(res5, 'corrupt_norm', 'Corruption Control (M5 OLS)'),
    extract(res6, 'rol_norm',     'Rule of Law (M6 OLS, joint)'),
    extract(res6, 'corrupt_norm', 'Corruption Control (M6 OLS, joint)'),
]
summary_df = pd.DataFrame(rows)
print("\n=== SUMMARY TABLE ===")
print(summary_df.to_string(index=False))
summary_df.to_csv("results_sq1_sq2_extended.csv", index=False)
print("\n✓ All done! Files saved: figures (PNG) + results_sq1_sq2_extended.csv")

# -------------------------------------------------------
# 11. LAGGED GOVERNANCE MODELS
# -------------------------------------------------------
# Create 1-year lagged governance variables within each country
df_lag = df_model.sort_values(['Country', 'Year']).copy()
df_lag['rol_lag1']     = df_lag.groupby('Country')['rol_norm'].shift(1)
df_lag['corrupt_lag1'] = df_lag.groupby('Country')['corrupt_norm'].shift(1)

# Drop rows where lag is missing (first year per country)
df_lag_clean = df_lag.dropna(subset=['rol_lag1', 'corrupt_lag1', 'vc_log', 'gdp_log', 'pop_log']).copy()

print(f"\n✓ Lagged panel: {len(df_lag_clean)} obs | {df_lag_clean['Country'].nunique()} countries")
print(f"  Years (after lag): {sorted(df_lag_clean['Year'].unique())}\n")

df_fe_lag = df_lag_clean.set_index(['Country', 'Year'])

# Model 7: Lagged Rule of Law (FE)
res7 = PanelOLS.from_formula(
    'vc_log ~ rol_lag1 + gdp_log + pop_log + EntityEffects + TimeEffects',
    data=df_fe_lag
).fit(cov_type='clustered', cluster_entity=True)

# Model 8: Lagged Corruption Control (FE)
res8 = PanelOLS.from_formula(
    'vc_log ~ corrupt_lag1 + gdp_log + pop_log + EntityEffects + TimeEffects',
    data=df_fe_lag
).fit(cov_type='clustered', cluster_entity=True)

# Model 9: Both lagged (FE)
res9 = PanelOLS.from_formula(
    'vc_log ~ rol_lag1 + corrupt_lag1 + gdp_log + pop_log + EntityEffects + TimeEffects',
    data=df_fe_lag
).fit(cov_type='clustered', cluster_entity=True)

# Pooled OLS versions
res10 = PooledOLS.from_formula('vc_log ~ rol_lag1 + gdp_log + pop_log', data=df_fe_lag).fit(cov_type='robust')
res11 = PooledOLS.from_formula('vc_log ~ corrupt_lag1 + gdp_log + pop_log', data=df_fe_lag).fit(cov_type='robust')

# Print results
for label, res in [
    ("MODEL 7 (FE, lagged) — Rule of Law(t-1) → VC",    res7),
    ("MODEL 8 (FE, lagged) — Corruption(t-1) → VC",     res8),
    ("MODEL 9 (FE, lagged) — Both(t-1) → VC",           res9),
    ("MODEL 10 (OLS, lagged) — Rule of Law(t-1) → VC",  res10),
    ("MODEL 11 (OLS, lagged) — Corruption(t-1) → VC",   res11),
]:
    print("\n" + "="*65)
    print(label)
    print("="*65)
    print(res.summary)

# Summary table for lagged models
lag_rows = [
    extract(res7,  'rol_lag1',     'Rule of Law L1 (M7 FE)'),
    extract(res8,  'corrupt_lag1', 'Corruption L1 (M8 FE)'),
    extract(res9,  'rol_lag1',     'Rule of Law L1 (M9 FE, joint)'),
    extract(res9,  'corrupt_lag1', 'Corruption L1 (M9 FE, joint)'),
    extract(res10, 'rol_lag1',     'Rule of Law L1 (M10 OLS)'),
    extract(res11, 'corrupt_lag1', 'Corruption L1 (M11 OLS)'),
]
lag_df = pd.DataFrame(lag_rows)
print("\n=== LAGGED MODELS SUMMARY TABLE ===")
print(lag_df.to_string(index=False))
lag_df.to_csv("results_lagged_models.csv", index=False)
print("\n✓ Lagged results saved to results_lagged_models.csv")