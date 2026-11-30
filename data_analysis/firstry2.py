import numpy as np
import pandas as pd

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
print("rrr")
# Charger le fichier .RData
df = pd.read_csv(r'C:\Users\211775\PycharmProjects\IPD-MMA\data_analysis\wvs10_q279_2.csv')
#df = pd.read_csv(r'C:\Users\marie\Documents\postdoc_upec\MAMA project\IPD_MMA\data_analysis\wvs_mediation.csv')
country_col = "B_COUNTRY_ALPHA"

print("Distribution de M avant binarisation :")
print(df["M"].value_counts(dropna=False).sort_index())

df["M_bin"] = (df["M"] > 2).astype("Int64")
df.loc[df["M"].isna(), "M_bin"] = pd.NA

print("\nDistribution de M_bin après binarisation :")
print(df["M_bin"].value_counts(dropna=False).sort_index())

print("\nTable croisée M vs M_bin :")
print(pd.crosstab(df["M"], df["M_bin"], dropna=False))

df["M"] = df["M_bin"]
df = df.drop(columns=["M_bin"])


# Tableau descriptif par pays
excluded = ["ROU", "BRA", "KAZ", "MEX", "TWN", "JPN", "CZE"]
df = df.loc[~df[country_col].isin(excluded)].copy()

def mean_sd(x):
    return f"{x.mean():.2f} ({x.std():.2f})"

def pct(x):
    return f"{100 * x.dropna().eq(1).mean():.2f}"

def missing_pct(x):
    return f"{100 * x.isna().mean():.2f}"

table = {}

print(df.columns)

for country, d in df.groupby(country_col):
    table[country] = {
        "Sample size": len(d),
        "Age, mean (SD)": mean_sd(d["age"]),
        "Female (%)": pct(d["sex"]),
        "Employed (%)": pct(d["cwage"]),
        "Religiosity, mean (SD)": mean_sd(d["religion"]),
        "Urban residence (%)": pct(d["urban"]),
        "Married (%)": pct(d["married"]),
        "Higher education (%)": pct(d["A"]),
        "Good health (%)": pct(d["M"]),
        "Life satisfaction, mean (SD)": mean_sd(d["Y"]),
        "Missing mediator (%)": missing_pct(d["M"]),
        "Missing outcome (%)": missing_pct(d["Y"])
    }

table_desc = pd.DataFrame(table)

# Canada en première colonne
table_desc = table_desc[["CAN"] + [
    c for c in table_desc.columns if c != "CAN"
]]

print(table_desc.to_string())

table_desc.to_csv("descriptive_statistics.csv")

print(table_desc.to_latex(
    "descriptive_statistics.tex",
    escape=True,
    caption="Descriptive statistics across the selected countries.",
    label="tab:case_mix",
    column_format="l" + "c" * len(table_desc.columns)
))



age_bins   = [18, 30, 40, 50, 60, 70, 80, np.inf]
age_labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
df["age_cat"] = pd.cut(df["age"], bins=age_bins, labels=age_labels, right=False)


age_d = pd.get_dummies(df["age_cat"], prefix="age", dtype=float, drop_first=True)

# religion même chose que âge
rel = pd.get_dummies(df["religion"], prefix="rel", dtype=float, drop_first=True)

df = pd.concat([df, age_d, rel], axis=1)

df = df.drop(columns='age_cat')
print(df.shape)
print("len df : "+str(len(df)))
n=len(df)
dfs_by_country = [
    group.reset_index(drop=True).copy()
    for _, group in df.groupby(country_col)
]

countries = list(df[country_col].unique())
countries = [c for c in countries if c not in ["ROU", "BRA", "KAZ", "MEX", "TWN", "JPN", "CZE"]]
print(len(countries))
for country, df in zip(countries, dfs_by_country):
    print(country, df.shape)




import src.nie_estimation as nie

def concat_dict(res_rf, res_linear):
    res_dict = {}
    for key in res_rf.keys():
        res_dict[key + '_rf'] = res_rf[key]
    return res_dict

from src.meta_analysis_stp import heterogeneities,summary_average




res_rf =nie.all_methods_binary(j=1, K=10,K_0=0, a=1, data_all=dfs_by_country, outcome_algo= "honest_rf_regressor",
                                b_algo= "honest_rf_regressor",
                              population_algo="logistic_reg",
                               tau_algo = "logistic_reg",
                               propensity_algo="logistic_reg",
                                rho_algo="logistic_reg", missing_algo="logistic_reg",
                                para=False, RCT=False, binary=False, tmle=True)

#res_rf =nie.all_methods_binary(j=0, K=17,K_0=0, a=1, data_all=dfs_by_country, outcome_algo= "rf_regressor",
#                                b_algo= "rf_regressor",
#                                population_algo="logistic_reg",
#                                tau_algo = "logistic_reg",
#                                propensity_algo="logistic_reg",
#                                rho_algo="logistic_reg", missing_algo="logistic_reg",
#                                para=True, RCT=False, binary=False, tmle=True)




print("ok")

res_dict = res_rf[0]
var_dict =  res_rf[1]


a=pd.DataFrame([heterogeneities(res_rf[0][estimator], 10, 10) for estimator, serie in res_rf[0].items()])
print(a)
b = pd.DataFrame([summary_average(res_rf[0][estimator], res_rf[1]["var_"+estimator], n) for estimator, serie in res_rf[0].items()])

print(b)

data = dict({"res_dict": res_dict, "var_dict": var_dict})

import pickle
file_name = r"C:\Users\211775\PycharmProjects\IPD-MMA\data_analysis\first_try2.pkl"
#file_name = r"C:\Users\marie\Documents\postdoc_upec\MAMA project\IPD_MMA\data_analysis\first_try.pkl"


with open(file_name, "wb") as f:
    pickle.dump(data, f)






import numpy as np
import matplotlib.pyplot as plt
import os

countries = [d["B_COUNTRY_ALPHA"].iloc[0] for d in dfs_by_country]
K = len(countries)
os.makedirs("figures_supp", exist_ok=True)

estimates, errors = {}, {}

# Ordre retenu : k varie plus rapidement que p.
# Après transposition : lignes = outcome (k), colonnes = mediator (p).
for method in ["OS", "TMLE"]:
    key = next(k for k in res_dict if k.upper() == method)
    estimates[method] = np.asarray(res_dict[key]).reshape(K, K).T

    V = np.asarray(var_dict["var_" + key])
    V = np.diag(V) if V.ndim == 2 else V
    errors[method] = np.sqrt(V / n).reshape(K, K).T

xmin = min(np.min(estimates[m] - 1.96 * errors[m]) for m in estimates)
xmax = max(np.max(estimates[m] + 1.96 * errors[m]) for m in estimates)

for component in ["mediator", "outcome"]:

    fig, axes = plt.subplots(2, 5, figsize=(20, 9), sharex=True)
    y = np.arange(K)

    for i, ax in enumerate(axes.flat):
        for method, offset, color in [("OS", -0.12, "steelblue"),
                                      ("TMLE", 0.12, "darkorange")]:

            if component == "mediator":
                est, se = estimates[method][i, :], errors[method][i, :]
                title = f"Outcome source: {countries[i]}"
            else:
                est, se = estimates[method][:, i], errors[method][:, i]
                title = f"Mediator source: {countries[i]}"

            ax.errorbar(est, y + offset, xerr=1.96 * se,
                        fmt="o", color=color, capsize=2,
                        markersize=4, label=method)

        ax.set_title(title, fontsize=11)
        ax.set_yticks(y)
        ax.set_yticklabels(countries)
        ax.invert_yaxis()
        ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xlim(min(0, xmin), max(0, xmax))
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("Standardized indirect effect")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"{component.capitalize()}-related heterogeneity", fontsize=15)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])

    fig.savefig(f"figures_supp/{component}_heterogeneity.png",
                dpi=300, bbox_inches="tight")
    plt.show()



res_cana =nie.all_methods_binary(j=1, K=2,K_0=1, a=1, data_all=dfs_by_country, outcome_algo= "honest_rf_regressor",
                                b_algo= "honest_rf_regressor",
                              population_algo="logistic_reg",
                               tau_algo = "logistic_reg",
                               propensity_algo="logistic_reg",
                                rho_algo="logistic_reg", missing_algo="logistic_reg",
                                para=False, RCT=False, binary=False, tmle=True)
print("res cana")
print(res_cana)