import pyreadr
import pandas as pd

# Charger le fichier .RData
result = pyreadr.read_r(
    "C:/Users/marie/Documents/postdoc_upec/MAMA project/IPD_MMA/data_wvs_11.RData"
)

dat_comp = result["dat_comp"].copy()

# --- conversion en numérique ---
country_col = "B_COUNTRY_ALPHA"

for col in dat_comp.columns:
    if col != country_col:
        dat_comp[col] = pd.to_numeric(dat_comp[col], errors="coerce")

# --- split par pays ---
dfs_by_country = [
    group.reset_index(drop=True).copy()
    for _, group in dat_comp.groupby(country_col)
]

countries = list(dat_comp[country_col].unique())

for country, df in zip(countries, dfs_by_country):
    print(country, df.shape)

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
import pandas as pd
import numpy as np

# =========================
# SETTINGS
# =========================
pdf = PdfPages("diagnostics_positivity.pdf")
covars = ["age", "sex", "religion", "urban", "married", "cwage"]
countries = dat_comp[country_col].dropna().unique()
n_cols = 4
n_rows = (len(countries) + n_cols - 1) // n_cols

THRESHOLD = 0.05
pct_records = []
TITLE_FONTSIZE = 9
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

RF_PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=5, random_state=42, n_jobs=-1)


def get_model(kind):
    if kind == "logit":
        return LogisticRegression(max_iter=2000)
    elif kind == "logit_multi":
        return LogisticRegression(multi_class="multinomial", max_iter=3000)
    elif kind == "rf":
        return RandomForestClassifier(**RF_PARAMS)
    else:
        raise ValueError(kind)


def get_oof_proba(X, y, model_kind):
    """Probabilités out-of-fold (cross_val_predict)"""
    model = get_model(model_kind)
    n_splits = min(5, pd.Series(y).value_counts().min())  # évite erreur si petite classe
    n_splits = max(n_splits, 2)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    classes_ = np.unique(y)
    return probs, classes_


# =========================
# 1) PROPENSITY SCORE P(A | Covariables) — Logit puis RF (out-of-fold)
# =========================
for method_name, model_kind, use_scaler in [("Logit", "logit", True), ("RF", "rf", False)]:
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows), sharey=True, sharex=True)
    axes = axes.flatten()

    for i, c in enumerate(countries):
        ax = axes[i]
        df_c = dat_comp[dat_comp[country_col] == c].copy()

        if df_c["A"].nunique() < 2:
            ax.axis("off")
            continue

        X = StandardScaler().fit_transform(df_c[covars]) if use_scaler else df_c[covars].values
        probs, classes_ = get_oof_proba(X, df_c["A"].values, model_kind)
        pos_idx = list(classes_).index(1) if 1 in classes_ else 1
        df_c["ps_A"] = probs[:, pos_idx]

        pct_low = (df_c["ps_A"] < THRESHOLD).mean() * 100
        pct_records.append({"bloc": f"P(A|Covariables) - {method_name}", "pays": c,
                             "pct_below_0.05": pct_low, "n": len(df_c)})

        sns.kdeplot(
            data=df_c, x="ps_A", hue="urban",
            fill=True, common_norm=False, ax=ax
        )
        ax.axvline(THRESHOLD, color="red", linestyle="--", alpha=0.6)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Covariates")
        ax.set_title(f"{c}: P(A=1|Cov.)\n[{pct_low:.1f}% <0.05]", fontsize=TITLE_FONTSIZE)
        ax.tick_params(labelleft=True, labelbottom=True)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"Propensity score distributions by country ({method_name}, out-of-fold)")
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close()

# =========================
# 2) PROPENSITY SCORE P(Country | Covariables) — Logit puis RF (out-of-fold)
# =========================
df_model_base = dat_comp.dropna(subset=covars + [country_col]).copy()

for method_name, model_kind, use_scaler in [("Logit", "logit_multi", True), ("RF", "rf", False)]:
    df_model = df_model_base.copy()
    X = StandardScaler().fit_transform(df_model[covars]) if use_scaler else df_model[covars].values
    y = df_model[country_col].values

    probs, classes_ = get_oof_proba(X, y, model_kind)

    for i, cls in enumerate(classes_):
        df_model[f"p_C_{cls}"] = probs[:, i]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows), sharey=True, sharex=True)
    axes = axes.flatten()

    for i, c in enumerate(countries):
        ax = axes[i]
        col_name = f"p_C_{c}"
        if col_name not in df_model.columns:
            ax.axis("off")
            continue

        subset = df_model.loc[df_model[country_col] == c, col_name]
        pct_low = (subset < THRESHOLD).mean() * 100
        pct_records.append({"bloc": f"P(Country|Covariables) - {method_name}", "pays": c,
                             "pct_below_0.05": pct_low, "n": len(subset)})

        sns.kdeplot(data=df_model, x=col_name, fill=True, ax=ax)
        ax.axvline(THRESHOLD, color="red", linestyle="--", alpha=0.6)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Covariates")
        ax.set_title(f"{c}: P(Country={c}|Cov.)\n[{pct_low:.1f}% <0.05]", fontsize=TITLE_FONTSIZE)
        ax.tick_params(labelleft=True, labelbottom=True)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"Country propensity scores P(Country | Covariables) ({method_name}, out-of-fold)")
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close()

# =========================
# 3) PROPENSITY SCORE P(M | Covariables) par classe de M — Logit puis RF (out-of-fold)
# =========================
all_classes = sorted(dat_comp["M"].dropna().unique())

for method_name, model_kind, use_scaler in [("Logit", "logit_multi", True), ("RF", "rf", False)]:
    for cls in all_classes:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows), sharey=True, sharex=True)
        axes = axes.flatten()

        for i, c in enumerate(countries):
            ax = axes[i]
            df_c = dat_comp[dat_comp[country_col] == c].copy()
            df_c = df_c.dropna(subset=covars + ["M"])

            if df_c["M"].nunique() < 2:
                ax.axis("off")
                continue

            Xc = StandardScaler().fit_transform(df_c[covars]) if use_scaler else df_c[covars].values

            try:
                probs_m, classes_m = get_oof_proba(Xc, df_c["M"].values, model_kind)
            except ValueError:
                # pas assez d'échantillons dans une classe pour la CV -> skip
                ax.axis("off")
                continue

            if cls in classes_m:
                idx = list(classes_m).index(cls)
                df_c["p_M"] = probs_m[:, idx]

                pct_low = (df_c["p_M"] < THRESHOLD).mean() * 100
                pct_records.append({"bloc": f"P(M={cls}|Covariables) - {method_name}", "pays": c,
                                     "pct_below_0.05": pct_low, "n": len(df_c)})

                sns.kdeplot(data=df_c, x="p_M", fill=True, ax=ax)
                ax.axvline(THRESHOLD, color="red", linestyle="--", alpha=0.6)
                ax.set_xlim(0, 1)
                ax.set_xlabel("Covariates")
                ax.set_title(f"{c}: P(M={cls}|Cov.)\n[{pct_low:.1f}% <0.05]", fontsize=TITLE_FONTSIZE)
            else:
                ax.axis("off")

            ax.tick_params(labelleft=True, labelbottom=True)

        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        plt.suptitle(f"Propensity of M = {cls} by country ({method_name}, out-of-fold)")
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

# =========================
# TABLEAU RÉCAPITULATIF (Logit + RF)
# =========================
pct_summary = pd.DataFrame(pct_records)
pct_summary = pct_summary.sort_values(["bloc", "pct_below_0.05"], ascending=[True, False])
print(pct_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, max(4, 0.25 * len(pct_summary))))
ax.axis("off")
tbl = ax.table(
    cellText=pct_summary.round(1).values,
    colLabels=pct_summary.columns,
    loc="center",
    cellLoc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(7)
tbl.scale(1, 1.1)
plt.title(" % of propensity score < 0.05 by country (Logit vs RF, out-of-fold)")
pdf.savefig(fig)
plt.close()

# =========================
# 4) MEDIATOR M ~ A (split: married) — échelle Y globale
# =========================
m_min, m_max = dat_comp["M"].min(), dat_comp["M"].max()

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows), sharey=True, sharex=True)
axes = axes.flatten()
for i, c in enumerate(countries):
    ax = axes[i]
    df_c = dat_comp[dat_comp[country_col] == c]
    if df_c["M"].dropna().empty:
        ax.axis("off")
        continue
    sns.violinplot(
        data=df_c, x="A", y="M", hue="married",
        split=True, inner="quartile", ax=ax
    )
    ax.set_ylim(m_min, m_max)
    ax.set_title(f"{c}\nM by A (married)", fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelleft=True)
    if ax.get_legend() is not None:
        ax.get_legend().remove()

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.suptitle("Mediator distribution by treatment and marital status")
plt.tight_layout()
pdf.savefig(fig)
plt.close()

# =========================
# 5) AGE ~ A (split: sex) — échelle Y globale
# =========================
age_min, age_max = dat_comp["age"].min(), dat_comp["age"].max()

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows), sharey=True, sharex=True)
axes = axes.flatten()
for i, c in enumerate(countries):
    ax = axes[i]
    df_c = dat_comp[dat_comp[country_col] == c]
    if df_c["age"].dropna().empty:
        ax.axis("off")
        continue
    sns.violinplot(
        data=df_c, x="A", y="age", hue="sex",
        split=True, inner="quartile", ax=ax
    )
    ax.axhline(age_min, linestyle="--", color="red", alpha=0.6)
    ax.axhline(age_max, linestyle="--", color="red", alpha=0.6)
    ax.set_ylim(age_min, age_max)
    ax.set_title(f"{c}\nAge by A (sex)", fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelleft=True)
    if ax.get_legend() is not None:
        ax.get_legend().remove()

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.suptitle("Age distribution by treatment and sex")
plt.tight_layout()
pdf.savefig(fig)
plt.close()

# =========================
# 6) AGE ~ A (split: married) — échelle Y globale
# =========================
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows), sharey=True, sharex=True)
axes = axes.flatten()
for i, c in enumerate(countries):
    ax = axes[i]
    df_c = dat_comp[dat_comp[country_col] == c]
    if df_c["age"].dropna().empty:
        ax.axis("off")
        continue
    sns.violinplot(
        data=df_c, x="A", y="age", hue="married",
        split=True, inner="quartile", ax=ax
    )
    ax.axhline(age_min, linestyle="--", color="red", alpha=0.6)
    ax.axhline(age_max, linestyle="--", color="red", alpha=0.6)
    ax.set_ylim(age_min, age_max)
    ax.set_title(f"{c}\nAge by A (married)", fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelleft=True)
    if ax.get_legend() is not None:
        ax.get_legend().remove()

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.suptitle("Age distribution by treatment and marital status")
plt.tight_layout()
pdf.savefig(fig)
plt.close()

# =========================
# FINALIZE PDF
# =========================
pdf.close()
print("PDF saved as: causal_diagnostics_full.pdf")