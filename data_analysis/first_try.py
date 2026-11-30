import numpy as np
import pandas as pd

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
print("rrr")
# Charger le fichier .RData
df = pd.read_csv(r'data_analysis/wvs10_q279_2.csv')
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



age_bins   = [18, 30, 40, 50, 60, 70, 80, np.inf]
age_labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
df["age_cat"] = pd.cut(df["age"], bins=age_bins, labels=age_labels, right=False)


age_d = pd.get_dummies(df["age_cat"], prefix="age", dtype=float, drop_first=True)

# religion même chose que âge
rel = pd.get_dummies(df["religion"], prefix="rel", dtype=float, drop_first=True)

df = pd.concat([df, age_d, rel], axis=1)

df = df.drop(columns='age_cat')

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
        res_dict[key + '_linear'] = res_linear[key]
    return res_dict

from src.meta_analysis_stp import heterogeneities,summary_average
print("ok")

res_para =nie.all_methods_binary(j=0, K=10,K_0=0, a=1, data_all=dfs_by_country, outcome_algo= "linear_reg",
                                b_algo= "linear_reg",
                                population_algo="logistic_reg",
                                tau_algo = "logistic_reg",
                                propensity_algo="logistic_reg",
                                rho_algo="logistic_reg", missing_algo="logistic_reg", 
                                para=True, RCT=False, binary=False, tmle=True)

print("ok")


a=pd.DataFrame([heterogeneities(res_para[0][estimator], 10, 10) for estimator, serie in res_para[0].items()])
print(a)

res_rf =nie.all_methods_binary(j=0, K=10,K_0=0, a=1, data_all=dfs_by_country, outcome_algo= "honest_rf_regressor",
                                b_algo= "honest_rf_regressor",
                              population_algo="logistic_reg",
                               tau_algo = "logistic_reg",
                               propensity_algo="logistic_reg",
                                rho_algo="logistic_reg", missing_algo="logistic_reg", 
                                para=True, RCT=False, binary=False, tmle=True)

#res_rf =nie.all_methods_binary(j=0, K=17,K_0=0, a=1, data_all=dfs_by_country, outcome_algo= "rf_regressor",
#                                b_algo= "rf_regressor",
#                                population_algo="logistic_reg",
#                                tau_algo = "logistic_reg",
#                                propensity_algo="logistic_reg",
#                                rho_algo="logistic_reg", missing_algo="logistic_reg", 
#                                para=True, RCT=False, binary=False, tmle=True)




print("ok")

res_dict = concat_dict( res_para[0], res_rf[0] )
var_dict = concat_dict( res_para[1], res_rf[1])






a=pd.DataFrame([heterogeneities(res_rf[0][estimator], 10, 10) for estimator, serie in res_rf[0].items()])
print(a)


data = dict({"res_dict": res_dict, "var_dict": var_dict})

import pickle
file_name = r"C:\Users\marie\Documents\postdoc_upec\MAMA project\IPD_MMA\data_analysis\first_try2.pkl"
#file_name = r"C:\Users\marie\Documents\postdoc_upec\MAMA project\IPD_MMA\data_analysis\first_try.pkl"


with open(file_name, "wb") as f:
    pickle.dump(data, f)