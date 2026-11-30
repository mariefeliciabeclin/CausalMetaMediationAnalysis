import numpy as np
import pandas as pd
import matplotlib.pyplot

from pathlib import Path

import sys
import os


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

file_name = Path("C://Users//marie//Documents//postdoc_upec//MAMA project//MMA//out_.csv")

file_name = Path("C:/Users/211775/PycharmProjects/MMA/out_.csv")

df = pd.read_csv(file_name)
import pickle

import numpy as np
unique_vals = np.unique(df['region'])
mapping = {val: i for i, val in enumerate(unique_vals)}
df['region'] = df['region'].map(mapping)

id_to_region_name = {
    0: "ile de france",
    1: "centre val de loire",
    2: "bourgogne franche comte",
    3: "normandie",
    4: "hauts de france",
    5: "grand est",
    6: "pays de loire",
    7: "bretagne",
    8: "nouvelle aquitaine",
    9: "occitanie",
    10: "auvergne rhone alpes",
    11: "provence alpes cote d azur",
    12: "corse",
    13: "inconnue"
}


len(df[df['mtx'].isna()])
df['bio_pha_grp'].unique()
df['R'] = (df['mtx'].isna()).astype(int)
df = df[(df["bio_pha_grp"] == "il12") | (df["bio_pha_grp"] == "tnf")]

df['mtx_b'] =df['mtx']>0
df['delta']= df['comp_cen']

df = df[(df["bio_pha_grp"] == "il12") | (df["bio_pha_grp"] == "tnf")]
df['tnf'] = df["bio_pha_grp"] == 'tnf'
df['T_tilde'] =df['time']
df['M'] =df['mtx_b']
df['A'] =df['tnf']
df['S'] = df['region']
df['T_tilde_old'] =df['T_tilde']
df['T_tilde'] =df['T_tilde'] //30


df_news = df[['T_tilde','delta', 'M', 'A', 'S', 'R', "bln_cci",	"bln_imm",	"bln_otd",	"bln_med", "sex", "age"]]
data_all = [df_news[df_news['S'] == i] for i in range(0, 13)]

import sys
import os

#sys.path.append(os.path.abspath(".."))  
import src.nie_estimation as nie
import src.nde_estimation as nde
from src.results_tool import concat_dict
from src.meta_analysis_stp import heterogeneities,summary_average


res= nie.all_methods_binary(j=0, K=12, K_0=0, a=1, data_all=data_all, outcome_algo="honest_rf_classifier",
                                b_algo="honest_rf_regressor",population_algo="logistic_reg",tau_algo = "logistic_reg",
                                propensity_algo="logistic_reg", rho_algo="logistic_reg", missing_algo="logistic_reg",
                                para=False,  binary=False, tmle=True)

res_dict = res[0]
var_dict =  res[1]
data=dict({"res_dict": res_dict, "var_dict": var_dict})

current_dir = os.getcwd()
BASE_DIR = Path(current_dir)
file_name = BASE_DIR/"data_analysis_final.pkl"



with open(file_name, "wb") as f:
    pickle.dump(data, f)

N=23332

print(res_dict["os"])
a=pd.DataFrame([heterogeneities(res_dict[estimator], 12, 12) for estimator in ['os', 'tmle']])
b= pd.DataFrame([summary_average(res_dict[estimator], var_dict["var_"+estimator], n=N) for estimator in ['os', 'tmle']]  )

print(a)
print(b)