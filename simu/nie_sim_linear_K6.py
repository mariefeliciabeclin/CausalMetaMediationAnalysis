import pandas as pd
import numpy as np
import sys
import os

import numpy as np
import pandas as pd

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_generation.data_generation_missing_values import simulate
from src.nie_estimation import all_methods_binary
from joblib import Parallel, delayed
import pickle
from pathlib import Path
import os
import time

from scipy.stats import norm

current_dir = os.getcwd()
BASE_DIR = Path(current_dir)


params = dict( { "beta_dict" : dict({"beta_0" : [-0.25, 0.5,0.8, 1], "beta_1" : [-0.25,0.5,0.8, 0.5],
                                     "beta_2" :[-0.25,0.5,0.8, 1.5,], "beta_3" : [-0.25, 0.5,0.8, 1], "beta_4" : [-0.25,0.5,0.8, 0.5],
                                     "beta_5" :[-0.25,0.5,0.8, 1.5]}),

            "omega_dict": dict({"omega_0" : [0.5, 0.8, 0.5, 1.2],
                                "omega_1": [0.5, 0.8,0.5, 1.4],
                                "omega_2" : [0.5, 0.8,0.5, 1.8] ,
                                "omega_3": [0.5, 0.8,0.5, 1.4],
                                "omega_4" : [0.5, 1,0.5, 1.8],
                                "omega_5" : [0.5, 0.8, 0.5, 1.2],}) })

j = 0
K = 6

N=50000
from joblib import cpu_count
a = cpu_count()
print(a)

def true_value_scenario(j,K,a, params, seed=3, nonlinearity='linear'):
    rng = np.random.default_rng(seed)
    res = []
    for p in range(1,K):
        for k in range(1,K):
            true_params_1 = dict({'j':j, 'k':k,"p":p, "a":a, "astar":1})
            true_params_0 = dict({'j': j, 'k': k, "p": p, "a": a, "astar": 0})
            res.append(simulate(10000, **params, seed=3, true_params=true_params_1, nonlinearity=nonlinearity) - simulate(10000, **params, seed=3, true_params=true_params_0, nonlinearity=nonlinearity))
    return res

def concat_dict(res_rf, res_linear):
    res_dict = {}
    for key in res_rf.keys():
        res_dict[key + '_rf'] = res_rf[key]
        res_dict[key + '_linear'] = res_linear[key]
    return res_dict

def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05, n=20000):
    est = np.asarray(res_dict[col_est])          # shape: (n_sim, p) or (p,)
    Sigma = np.asarray(var_dict[col_var])     # shape: (p, p)
    true_value = np.asarray(true_value)
    z = norm.ppf(1 - alpha / 2)
    std_err = [np.sqrt(np.diag(S)) / np.sqrt(n) for S in Sigma]
    lower = [est[i] - z * std_err[i] for i in range(len(est))]
    upper = [est[i] + z * std_err[i] for i in range(len(est))]

    return np.mean((lower <= true_value) & (upper >= true_value), axis=0)


def compute_coverage(res_dict, var_dict, true_value, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    methods = [ "os", 'tmle', ]
    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = coverage(meth, "var_"+meth, res_dict, var_dict, true_value, n=n)
    return coverage_dict



def experiments(nonlinearity, params, seed, n=20000):
    print("experiment : ", seed)
    data_all = simulate(n, **params, seed=seed, nonlinearity=nonlinearity, binary=True)

    res_para = all_methods_binary(
        j=0, K=6, a=1,
        data_all=data_all,
        outcome_algo="logistic_reg",
        b_algo="linear_reg",
        tau_algo='logistic_reg',
        population_algo="logistic_reg",
        propensity_algo="logistic_reg",
        rho_algo="logistic_reg",
        missing_algo='logistic_reg', para=False, tmle=True
    )

    #res_rf = all_methods_binary(
    #    j=0, K=6, a=1,
    #    data_all=data_all,
    #    outcome_algo="rf_classifier",
    #    b_algo="honest_rf_regressor",
    #    population_algo="logistic_reg",
    #    tau_algo='rf_classifier',
    #    propensity_algo="rf_classifier",
    #    rho_algo="rf_classifier",
    #    missing_algo="rf_classifier",
    #    para=False, tmle=True)

    

    #res_dict = concat_dict(res_rf[0], res_para[0])
    #var_dict = concat_dict(res_rf[1], res_para[1])
    #return {"res_dict": res_dict, "var_dict": var_dict}
    return {"res_dict": res_para[0], "var_dict": res_para[1]}

file_name = BASE_DIR/"simu/res/nie_binary_nsim=500_nsample=20000/true_linear_K=6.pkl"

if file_name.exists():
    with open(file_name, "rb") as f:
        data = pickle.load(f)
    true_linear = data["true_linear"]

else:
    true_linear = Parallel(n_jobs=-1)(
        delayed(true_value_scenario)(
            j=0, K=6, a=1, params=params, seed=3)
        for i in range(5)
    )
    true_linear = np.mean(true_linear, axis=0)

    data = {"true_linear": true_linear}

    # Sauvegarder
    file_name.parent.mkdir(parents=True, exist_ok=True)
    with open(file_name, "wb") as f:
        pickle.dump(data, f)

start =time.perf_counter()
results_linear = Parallel(n_jobs=a)(delayed(experiments)(nonlinearity ='linear', params =params, seed=i, n=N) for i in range(200))
end =time.perf_counter()
print(f"{end - start} seconds")


def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")

res, var = all_results_to_dict(results_linear)


data = dict({"res": res, "var": var})

file_name = BASE_DIR/"simu/res/nie_binary_nsim=500_nsample=20000/res_linear_K=6_lessbig.pkl"


if file_name.exists():
    with open(file_name, "rb") as f:
        data_old = pickle.load(f)

    data_new = {}

    # --- res_linear ---
    df_old_res = pd.DataFrame(data_old['res'])
    df_new_res = pd.DataFrame(data['res'])
    data_new['res'] = pd.concat([df_old_res, df_new_res], ignore_index=True)

    # --- var_linear ---
    df_old_var = pd.DataFrame(data_old['var'])
    df_new_var = pd.DataFrame(data['var'])
    data_new['var'] = pd.concat([df_old_var, df_new_var], ignore_index=True)

    # Sauvegarde
    with open(file_name, "wb") as f:
        pickle.dump(data_new, f)

else:
    with open(file_name, "wb") as f:
        pickle.dump(data, f)

coverage_linear = compute_coverage(pd.DataFrame(res), pd.DataFrame(var), true_linear, n=N)

print(coverage_linear)
