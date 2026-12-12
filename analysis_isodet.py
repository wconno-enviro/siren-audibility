# %% 1. Imports & File Configuration
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(__file__).resolve().parent

# ---> UPDATE THIS FILENAME if your new 348-row CSV has a different name <---
FULL_DETROIT_CSV = "socioeconomicensus_full.csv"
LOW_AUDIBILITY_CSV = "socioeconomicensus.csv"

full = pd.read_csv(DATA_DIR / FULL_DETROIT_CSV)
low = pd.read_csv(DATA_DIR / LOW_AUDIBILITY_CSV)

# Helper to find the area column regardless of ArcGIS capitalization
def get_area_col(df):
    for col in ["SHAPE_Area", "Shape_Area", "Shape__Are", "ALAND"]:
        if col in df.columns:
            return col
    raise KeyError(f"No area column found. Available columns: {list(df.columns)}")

full_area_col = get_area_col(full)
low_area_col = get_area_col(low)

# %% 2. Merge & Filter to City of Detroit Tracts Only
full_agg = full.groupby("GEOID", as_index=False).agg(
    NAME=("NAME", "first"),
    County=("County", "first"),
    total_area=(full_area_col, "sum"),
    total_pop=("B01001_001", "first"),
    pct_65plus=("PopGTE65P", "first"),
    socecon_score=("SOCECONAve", "first"),
    median_income=("B19049_001", "first"),
    poverty_count=("POVRateLT2", "first"),
    pop_density=("PopDenMiSq", "first"),
)

low_agg = low.groupby("GEOID", as_index=False).agg(
    uncovered_area=(low_area_col, "sum")
)

df = full_agg.merge(low_agg, on="GEOID", how="left")
df["uncovered_area"] = df["uncovered_area"].fillna(0)
df["low_audibility"] = (df["uncovered_area"] > 0).astype(int)

# Ensure numeric types
num_cols = ["total_pop", "pct_65plus", "socecon_score", "median_income", "pop_density"]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Parse 11-digit GEOID: 26 (MI) + 163 (Wayne) + 500100-549999 (City of Detroit)
df["GEOID_str"] = df["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
df["is_wayne"] = df["GEOID_str"].str.startswith("26163")
df["tract_num"] = pd.to_numeric(df["GEOID_str"].str[5:], errors="coerce")
df["is_detroit"] = df["is_wayne"] & df["tract_num"].between(500100, 549999)

# %% 3. Exclusion Audit (For Methods & Verification Appendix)
n_total = len(df)
n_non_wayne = (~df["is_wayne"]).sum()
n_wayne_suburbs = (df["is_wayne"] & ~df["is_detroit"]).sum()
detroit_df = df[df["is_detroit"]].copy()
n_zero_pop = (detroit_df["total_pop"].fillna(0) <= 0).sum()

model_df = detroit_df[detroit_df["total_pop"] > 0].dropna(
    subset=["low_audibility", "pct_65plus", "socecon_score"]
).copy()
n_missing_preds = len(detroit_df) - n_zero_pop - len(model_df)

print("=== EXCLUSION AUDIT (DETROIT-ONLY SAMPLE) ===")
print(f"Total unique tracts in full CSV:           {n_total}")
print(f"  - Excluded (non-Wayne County):           {n_non_wayne}")
print(f"  - Excluded (non-Detroit Wayne County):   {n_wayne_suburbs}")
print(f"  - Excluded (Detroit, 0 population):      {n_zero_pop}")
print(f"  - Excluded (Detroit, missing predictors):{n_missing_preds}")
print(f"Final Detroit analytic sample:             {len(model_df)} tracts")
print(f"  -> Low audibility (<=75 dB / gap):       {model_df['low_audibility'].sum()} ({model_df['low_audibility'].mean()*100:.1f}%)")
print(f"  -> Covered (>75 dB):                     {(model_df['low_audibility'] == 0).sum()} ({(1 - model_df['low_audibility'].mean())*100:.1f}%)")

# %% 4. Descriptive Statistics & Correlations (Detroit Only)
cols = ["low_audibility", "pct_65plus", "socecon_score", "median_income", "pop_density"]
print("\n=== Summary Statistics (Detroit Only) ===")
print(model_df[cols].describe().round(2))

print("\n=== Correlation Matrix (Detroit Only) ===")
print(model_df[cols].corr().round(3))

# %% 5. Binary Logistic Regression (Detroit Only)
X_logit = sm.add_constant(model_df[["pct_65plus", "socecon_score"]])
y_logit = model_df["low_audibility"]

logit_model = sm.Logit(y_logit, X_logit).fit()
print("\n=== Logistic Regression Results (Detroit Only) ===")
print(logit_model.summary())

or_table = pd.DataFrame({
    "Odds Ratio": np.exp(logit_model.params),
    "CI Lower (95%)": np.exp(logit_model.conf_int()[0]),
    "CI Upper (95%)": np.exp(logit_model.conf_int()[1]),
    "p-value": logit_model.pvalues
}).round(4)
print("\n=== Odds Ratios (per 1-unit increase) ===")
print(or_table)

# Multicollinearity (VIF)
vif_data = pd.DataFrame({
    "Variable": X_logit.columns,
    "VIF": [variance_inflation_factor(X_logit.values, i) for i in range(X_logit.shape[1])]
})
print("\n=== Variance Inflation Factors (VIF) ===")
print(vif_data)

# %% 6. Diagnostics & Report Figures (Detroit Only)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

# Box-Tidwell linearity check
bt_df = model_df[(model_df["pct_65plus"] > 0) & (model_df["socecon_score"] > 0)].copy()
bt_df["age_log"] = bt_df["pct_65plus"] * np.log(bt_df["pct_65plus"])
bt_df["soc_log"] = bt_df["socecon_score"] * np.log(bt_df["socecon_score"])
bt_X = sm.add_constant(bt_df[["pct_65plus", "socecon_score", "age_log", "soc_log"]])
bt_model = sm.Logit(bt_df["low_audibility"], bt_X).fit(disp=False)
print("\n=== Box-Tidwell Linearity Check (p > 0.05 = linearity holds) ===")
print(bt_model.pvalues[["age_log", "soc_log"]].round(4))

# Classification performance
model_df["pred_prob"] = logit_model.predict(X_logit)
model_df["pred_class"] = (model_df["pred_prob"] >= 0.5).astype(int)
accuracy = (model_df["pred_class"] == model_df["low_audibility"]).mean()
brier = np.mean((model_df["pred_prob"] - model_df["low_audibility"]) ** 2)
print(f"\nModel Accuracy (0.5 cutoff): {accuracy:.3f} | Brier Score: {brier:.4f}")

# --- FIGURE 1: Group Distributions (Detroit Only) ---
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
plot_df = model_df.copy()
plot_df["Coverage"] = plot_df["low_audibility"].map({0: "Covered (>75 dB)", 1: "Low Audibility (<=75 dB)"})

sns.boxplot(data=plot_df, x="Coverage", y="socecon_score", hue="Coverage", palette=["#4C72B0", "#DD8452"], legend=False, ax=axes[0])
axes[0].set_title("A. Socioeconomic Vulnerability (Detroit)")
axes[0].set_xlabel("")
axes[0].set_ylabel("Socioeconomic Score (Higher = More Vulnerable)")

sns.boxplot(data=plot_df, x="Coverage", y="pct_65plus", hue="Coverage", palette=["#4C72B0", "#DD8452"], legend=False, ax=axes[1])
axes[1].set_title("B. Elderly Population Share (Detroit)")
axes[1].set_xlabel("")
axes[1].set_ylabel("Population Age 65+ (%)")

plt.tight_layout()
plt.savefig(DATA_DIR / "fig1_detroit_distributions.png", dpi=300, bbox_inches="tight")
plt.show()

# --- FIGURE 2: Predicted Probability Curve (Detroit Only) ---
soc_grid = np.linspace(model_df["socecon_score"].min(), model_df["socecon_score"].max(), 100)
mean_age = model_df["pct_65plus"].mean()
X_grid = pd.DataFrame({"const": 1.0, "pct_65plus": mean_age, "socecon_score": soc_grid})

log_odds = X_grid @ logit_model.params
cov = logit_model.cov_params()
se_log_odds = np.sqrt(np.diag(X_grid @ cov @ X_grid.T))
prob = 1 / (1 + np.exp(-log_odds))
ci_low = 1 / (1 + np.exp(-(log_odds - 1.96 * se_log_odds)))
ci_high = 1 / (1 + np.exp(-(log_odds + 1.96 * se_log_odds)))

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(soc_grid, prob * 100, color="#C44E52", linewidth=2.2, label="Predicted Probability")
ax.fill_between(soc_grid, ci_low * 100, ci_high * 100, color="#C44E52", alpha=0.2, label="95% Confidence Interval")
jitter = np.random.default_rng(42).uniform(-2, 2, size=len(model_df))
ax.scatter(model_df["socecon_score"], model_df["low_audibility"] * 100 + jitter,
           alpha=0.35, s=18, color="#333333", label="Observed Detroit Tracts (0% or 100%)")

ax.set_title(f"Predicted Probability of Low Siren Audibility in Detroit\n(Holding % Age 65+ at Mean = {mean_age:.1f}%)")
ax.set_xlabel("Socioeconomic Vulnerability Score")
ax.set_ylabel("Probability of Low Audibility (%)")
ax.set_ylim(-6, 106)
ax.legend(frameon=True, loc="upper left")
plt.tight_layout()
plt.savefig(DATA_DIR / "fig2_detroit_predicted_prob.png", dpi=300, bbox_inches="tight")
plt.show()

# %% 7. Verification Appendix Checks (Detroit Only)
print("\n=== VERIFICATION CHECK 1: CONFOUNDING CHECK (POP. DENSITY) ===")
conf_df = model_df.dropna(subset=["pop_density"])
X_conf = sm.add_constant(conf_df[["pct_65plus", "socecon_score", "pop_density"]])
conf_model = sm.Logit(conf_df["low_audibility"], X_conf).fit(disp=False)
conf_or = pd.DataFrame({
    "Odds Ratio": np.exp(conf_model.params),
    "p-value": conf_model.pvalues
}).round(4)
print(conf_or)

print("\n=== VERIFICATION CHECK 2: 10-ROW HAND-SCALE TRACE ===")
trace_df = model_df[["GEOID", "pct_65plus", "socecon_score", "low_audibility", "pred_prob"]].head(10).copy()
b0, b1, b2 = logit_model.params["const"], logit_model.params["pct_65plus"], logit_model.params["socecon_score"]
trace_df["manual_log_odds"] = b0 + b1 * trace_df["pct_65plus"] + b2 * trace_df["socecon_score"]
trace_df["manual_prob"] = 1 / (1 + np.exp(-trace_df["manual_log_odds"]))
trace_df["sq_error"] = (trace_df["manual_prob"] - trace_df["low_audibility"]) ** 2

print(trace_df.round(4).to_string(index=False))
print(f"\n10-row Brier Score (Manual): {trace_df['sq_error'].mean():.6f}")
print(f"10-row Brier Score (Code):   {np.mean((trace_df['pred_prob'] - trace_df['low_audibility'])**2):.6f}")
# %% 8. Optional Check: Continuous % Uncovered (Sliver Area / Total Tract Area)
model_df["pct_uncovered"] = (model_df["uncovered_area"] / model_df["total_area"] * 100).clip(0, 100)
print(model_df[model_df["low_audibility"] == 1]["pct_uncovered"].describe().round(2))
# %% 9. Robustness Check: Continuous % Uncovered & >=10% Threshold
# 1. Continuous OLS (HC3 robust standard errors)
ols_cont = sm.OLS(model_df["pct_uncovered"], X_logit).fit(cov_type="HC3")
print("=== Robustness 1: OLS on Continuous % Uncovered ===")
print(pd.DataFrame({"coef": ols_cont.params, "p-value": ols_cont.pvalues}).round(4))

# 2. Logistic Regression with >=10% uncovered cutoff (ignores tiny edge slivers)
model_df["gap_10pct"] = (model_df["pct_uncovered"] >= 10).astype(int)
print(f"\nTracts with >=10% uncovered: {model_df['gap_10pct'].sum()} of {len(model_df)}")
logit_10 = sm.Logit(model_df["gap_10pct"], X_logit).fit(disp=False)
print("=== Robustness 2: Logit on >=10% Uncovered ===")
print(pd.DataFrame({"Odds Ratio": np.exp(logit_10.params), "p-value": logit_10.pvalues}).round(4))
# %% 10. Publication-Style "Cooler" Figures
import matplotlib.ticker as mtick

# Ensure pct_uncovered exists
model_df["pct_uncovered"] = (model_df["uncovered_area"] / model_df["total_area"] * 100).clip(0, 100)

# Fit Detroit model with scaled units (+10 pts, +10%, +1,000 people/sq mi)
scaled_df = model_df.copy()
scaled_df["soc_10"] = scaled_df["socecon_score"] / 10.0
scaled_df["age_10"] = scaled_df["pct_65plus"] / 10.0
scaled_df["den_1k"] = scaled_df["pop_density"] / 1000.0

X_det_full = sm.add_constant(scaled_df[["soc_10", "age_10", "den_1k"]])
m_det_full = sm.Logit(scaled_df["low_audibility"], X_det_full).fit(disp=False)

# ==============================================================================
# COOL FIGURE 1: Forest Plot (Multi-City Artifact vs. Detroit-Only Reality)
# ==============================================================================
forest_rows = [
    ("Socioeconomic Score (+10 pts)\n[Initial Multi-City, N=253]", 1.1001**10, 1.0615**10, 1.1401**10, "#999999", "Initial Audit"),
    ("Socioeconomic Score (+10 pts)\n[Detroit Only, N=291]", np.exp(m_det_full.params["soc_10"]),
     np.exp(m_det_full.conf_int().loc["soc_10", 0]), np.exp(m_det_full.conf_int().loc["soc_10", 1]), "#4C72B0", "Detroit Only"),
    ("Age 65+ Share (+10%)\n[Detroit Only, N=291]", np.exp(m_det_full.params["age_10"]),
     np.exp(m_det_full.conf_int().loc["age_10", 0]), np.exp(m_det_full.conf_int().loc["age_10", 1]), "#4C72B0", "Detroit Only"),
    ("Population Density (+1,000/sq mi)\n[Detroit Only, N=291]", np.exp(m_det_full.params["den_1k"]),
     np.exp(m_det_full.conf_int().loc["den_1k", 0]), np.exp(m_det_full.conf_int().loc["den_1k", 1]), "#C44E52", "Significant (p=0.012)"),
]
f_df = pd.DataFrame(forest_rows, columns=["Label", "OR", "Low", "High", "Color", "Group"])

fig, ax = plt.subplots(figsize=(8, 4.3))
y_pos = np.arange(len(f_df))[::-1]

ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1.3, zorder=1)
ax.text(1.02, 3.35, "No Effect (OR = 1.0)", fontsize=9, color="#444444")

for y, row in zip(y_pos, f_df.itertuples()):
    ax.errorbar(row.OR, y, xerr=[[row.OR - row.Low], [row.High - row.OR]],
                fmt="o", color=row.Color, ecolor=row.Color, elinewidth=2.5,
                capsize=5, markersize=8, zorder=3)
    ax.text(row.High + 0.08, y, f"OR = {row.OR:.2f} [{row.Low:.2f}, {row.High:.2f}]",
            va="center", fontsize=9.5, fontweight="bold" if row.Color == "#C44E52" else "normal", color="#222222")

ax.set_yticks(y_pos)
ax.set_yticklabels(f_df["Label"], fontsize=9.5)
ax.set_xlabel("Odds Ratio for Low Siren Audibility (95% Confidence Interval)")
ax.set_title("Boundary Audit & Detroit-Only Predictors of Low Siren Audibility", fontweight="bold", pad=12)
ax.set_xlim(0.4, 4.9)
ax.grid(axis="y", visible=False)
sns.despine(left=True)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_forest_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# COOL FIGURE 2: Side-by-Side Curves (Socioeconomic Flat vs. Density Steep)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
cov_full = m_det_full.cov_params()
mean_soc = scaled_df["soc_10"].mean()
mean_age = scaled_df["age_10"].mean()
mean_den = scaled_df["den_1k"].mean()

def plot_pred_curve(ax, x_raw, x_scaled, col_name, xlabel, title, color):
    grid_s = np.linspace(x_scaled.min(), x_scaled.max(), 100)
    Xg = pd.DataFrame({"const": 1.0, "soc_10": mean_soc, "age_10": mean_age, "den_1k": mean_den}, index=range(100))
    Xg[col_name] = grid_s
    lo = Xg @ m_det_full.params
    se = np.sqrt(np.diag(Xg @ cov_full @ Xg.T))
    p = 1 / (1 + np.exp(-lo)) * 100
    lo_ci = 1 / (1 + np.exp(-(lo - 1.96 * se))) * 100
    hi_ci = 1 / (1 + np.exp(-(lo + 1.96 * se))) * 100

    grid_raw = grid_s * (10.0 if col_name == "soc_10" else 1000.0)
    ax.plot(grid_raw, p, color=color, linewidth=2.5, label="Predicted Probability")
    ax.fill_between(grid_raw, lo_ci, hi_ci, color=color, alpha=0.2, label="95% CI")
    sns.rugplot(x=x_raw[scaled_df["low_audibility"] == 1], ax=ax, color=color, height=0.06, alpha=0.7, label="Gap Tracts (rug)")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylim(0, 55)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

plot_pred_curve(axes[0], scaled_df["socecon_score"], scaled_df["soc_10"], "soc_10",
                "Socioeconomic Vulnerability Score", "A. Socioeconomic Score (Null, p = 0.259)", "#4C72B0")
axes[0].set_ylabel("Predicted Probability of Siren Gap")

plot_pred_curve(axes[1], scaled_df["pop_density"], scaled_df["den_1k"], "den_1k",
                "Population Density (People per sq mi)", "B. Population Density (Significant, p = 0.012)", "#C44E52")

plt.tight_layout()
plt.savefig(DATA_DIR / "fig_socecon_vs_density.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# COOL FIGURE 3: Top 15 Most-Uncovered Detroit Tracts (Lollipop Chart)
# ==============================================================================
top15 = model_df.nlargest(15, "pct_uncovered").sort_values("pct_uncovered")

fig, ax = plt.subplots(figsize=(7.5, 5))
cmap = plt.cm.viridis_r

ax.hlines(y=top15["NAME"], xmin=0, xmax=top15["pct_uncovered"], color="#BBBBBB", linewidth=2, zorder=1)
sc = ax.scatter(top15["pct_uncovered"], top15["NAME"], c=top15["pop_density"], cmap=cmap, s=95, zorder=2, edgecolors="#222222", linewidth=0.6)
for y_idx, (_, r) in enumerate(top15.iterrows()):
    ax.text(r["pct_uncovered"] + 1.3, y_idx, f"{r['pct_uncovered']:.1f}%", va="center", fontsize=8.5, color="#333333")

cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("Population Density (People / sq mi)")
ax.set_xlabel("Share of Census Tract Area with Low Audibility (%)")
ax.set_title("Top 15 Detroit Census Tracts by Siren Coverage Gap Size", fontweight="bold", pad=10)
ax.set_xlim(0, 78)
ax.grid(axis="y", visible=False)
sns.despine(left=True)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_top_gaps_lollipop.png", dpi=300, bbox_inches="tight")
plt.show()
# %% 11. Clean Up Old Figures & Regenerate Forest Plot
# 1. Delete old multi-city charts and the old forest plot
old_files = [
    "fig1_distributions.png",
    "fig2_predicted_prob.png",
    "fig1_distributions_2.png",
    "fig2_predicted_prob_2.png",
    "fig_forest_comparison.png",
    # Uncomment the next two lines if you also want to remove the basic Detroit charts:
    # "fig1_detroit_distributions.png",
    # "fig2_detroit_predicted_prob.png",
]

for fname in old_files:
    fpath = DATA_DIR / fname
    if fpath.exists():
        fpath.unlink()
        print(f"Deleted: {fname}")

# 2. Regenerate Forest Plot with clean spacing
forest_rows = [
    ("Socioeconomic Score (+10 pts)\n[Initial Multi-City, N=253]", 1.1001**10, 1.0615**10, 1.1401**10, "#999999"),
    ("Socioeconomic Score (+10 pts)\n[Detroit Only, N=291]", np.exp(m_det_full.params["soc_10"]),
     np.exp(m_det_full.conf_int().loc["soc_10", 0]), np.exp(m_det_full.conf_int().loc["soc_10", 1]), "#4C72B0"),
    ("Age 65+ Share (+10%)\n[Detroit Only, N=291]", np.exp(m_det_full.params["age_10"]),
     np.exp(m_det_full.conf_int().loc["age_10", 0]), np.exp(m_det_full.conf_int().loc["age_10", 1]), "#4C72B0"),
    ("Population Density (+1,000/sq mi)\n[Detroit Only, N=291]", np.exp(m_det_full.params["den_1k"]),
     np.exp(m_det_full.conf_int().loc["den_1k", 0]), np.exp(m_det_full.conf_int().loc["den_1k", 1]), "#C44E52"),
]
f_df = pd.DataFrame(forest_rows, columns=["Label", "OR", "Low", "High", "Color"])

fig, ax = plt.subplots(figsize=(8.8, 4.8))
y_pos = np.arange(len(f_df))[::-1]

# Reference line with label tucked cleanly at the bottom (away from title)
ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1.3, zorder=1)
ax.text(1.05, -0.58, "No Effect (OR = 1.0)", fontsize=9, color="#444444", va="center")

for y, row in zip(y_pos, f_df.itertuples()):
    ax.errorbar(
        row.OR, y,
        xerr=[[row.OR - row.Low], [row.High - row.OR]],
        fmt="o", color=row.Color, ecolor=row.Color, elinewidth=2.5,
        capsize=5, markersize=8, zorder=3
    )
    ax.text(
        row.High + 0.10, y,
        f"OR = {row.OR:.2f} [{row.Low:.2f}, {row.High:.2f}]",
        va="center", fontsize=9.5,
        fontweight="bold" if row.Color == "#C44E52" else "normal",
        color="#222222"
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(f_df["Label"], fontsize=9.5)
ax.set_xlabel("Odds Ratio for Low Siren Audibility (95% Confidence Interval)", labelpad=8)
ax.set_title("Boundary Audit & Detroit-Only Predictors of Low Siren Audibility", fontweight="bold", pad=16)
ax.set_xlim(0.4, 5.4)
ax.set_ylim(-0.8, 3.55)
ax.grid(axis="y", visible=False)
sns.despine(left=True)

plt.tight_layout()
plt.savefig(DATA_DIR / "fig_forest_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nRemaining PNG files in folder:", [f.name for f in sorted(DATA_DIR.glob("*.png"))])
# %% 12. Standard Standalone Figures (Detroit Only, N = 291)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

# ==============================================================================
# STANDARD FIGURE 1: Predictor Distributions (Histograms + KDE)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

dist_specs = [
    ("socecon_score", "Socioeconomic Vulnerability Score", "#4C72B0"),
    ("pct_65plus", "Population Age 65+ (%)", "#55A868"),
    ("pop_density", "Population Density (per sq mi)", "#C44E52"),
]

for ax, (col, label, color) in zip(axes, dist_specs):
    sns.histplot(model_df[col], kde=True, color=color, alpha=0.55, edgecolor="white", ax=ax)
    mean_val = model_df[col].mean()
    med_val = model_df[col].median()
    ax.axvline(mean_val, color="#222222", linestyle="--", linewidth=1.4, label=f"Mean: {mean_val:,.1f}")
    ax.axvline(med_val, color="#222222", linestyle=":", linewidth=1.4, label=f"Median: {med_val:,.1f}")
    ax.set_xlabel(label)
    ax.set_ylabel("Number of Tracts" if ax == axes[0] else "")
    ax.legend(frameon=True, fontsize=8.5)

fig.suptitle("Distribution of Predictors Across City of Detroit Census Tracts (N = 291)", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_std_distributions.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# STANDARD FIGURE 2: Correlation Matrix Heatmap (Detroit Only)
# ==============================================================================
corr_cols = ["low_audibility", "socecon_score", "pct_65plus", "median_income", "pop_density"]
corr_labels = ["Low Audibility", "Socioeconomic Score", "Age 65+ (%)", "Median Income", "Pop. Density"]
corr_mat = model_df[corr_cols].corr()

mask = np.triu(np.ones_like(corr_mat, dtype=bool))
fig, ax = plt.subplots(figsize=(6.5, 5.2))
sns.heatmap(
    corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
    vmin=-1, vmax=1, center=0, square=True, linewidths=0.8,
    xticklabels=corr_labels, yticklabels=corr_labels,
    cbar_kws={"shrink": 0.8, "label": "Pearson r"}, ax=ax
)
ax.set_title("Correlation Matrix of Detroit Siren & Demographic Variables (N = 291)", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_std_corr_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# STANDARD FIGURE 3: Detroit-Only Group Boxplots (Covered vs. Low Audibility)
# ==============================================================================
plot_df = model_df.copy()
plot_df["Coverage"] = plot_df["low_audibility"].map({0: "Covered\n(>75 dB)", 1: "Low Audibility\n(<=75 dB)"})

fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
box_specs = [
    ("socecon_score", "A. Socioeconomic Score", "Vulnerability Score"),
    ("pct_65plus", "B. Elderly Population Share", "Population Age 65+ (%)"),
    ("pop_density", "C. Population Density", "People per sq mi"),
]

for ax, (col, title, ylabel) in zip(axes, box_specs):
    sns.boxplot(
        data=plot_df, x="Coverage", y=col, hue="Coverage",
        palette=["#4C72B0", "#DD8452"], legend=False, width=0.55, ax=ax
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)

fig.suptitle("Detroit Census Tracts by Siren Coverage Status (N = 291)", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_std_boxplots.png", dpi=300, bbox_inches="tight")
plt.show()