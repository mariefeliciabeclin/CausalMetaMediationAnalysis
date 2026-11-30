import pandas as pd
import numpy as np

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.nie_estimation import all_methods_binary
#from src.nie_estimation_cf import all_methods_binary
from joblib import Parallel, delayed
import pickle
from pathlib import Path
import os
import time

import warnings

warnings.filterwarnings("ignore")
warnings.filterwarnings("error", message="overflow encountered in exp", category=RuntimeWarning)
import warnings
from scipy.optimize import OptimizeWarning

warnings.filterwarnings(
    "ignore",
    message="Unknown solver options: iprint",
    category=OptimizeWarning,
)

import sys

# PATCH CRITIQUE POUR PICKLE ANCIEN
sys.modules['numpy._core'] = np.core
sys.modules['numpy._core.multiarray'] = np.core.multiarray
sys.modules['numpy._core.numeric'] = np.core.numeric
print("ok")

from scipy.stats import norm

current_dir = os.getcwd()
BASE_DIR = Path(current_dir)

params = dict({"beta_dict": dict({"beta_0": [-0.25, 0.5, 0.8, 0.1], "beta_1": [-0.25, 0.5, 0.8, 0.2],
                                  "beta_2": [-0.25, 0.5, 0.8, 0.5, ], "beta_3": [-0.25, 0.5, 0.8, 0.1],
                                  "beta_4": [-0.25, 0.5, 0.8, 0.5],
                                  "beta_5": [-0.25, 0.5, 0.8, 0.2]}),

               "omega_dict": dict({"omega_0": [0.5, 0.8, 0.5, 1.2],
                                   "omega_1": [0.5, 0.8, 0.5, 1.4],
                                   "omega_2": [0.5, 0.8, 0.5, 0.8],
                                   "omega_3": [0.5, 0.8, 0.5, 1.4],
                                   "omega_4": [0.5, 0.8, 0.5, 0.8],
                                   "omega_5": [0.5, 0.8, 0.5, 1.2], })})

j = 0
K = 6

from joblib import cpu_count

a = cpu_count()
print(a)


def true_value_scenario(j, K, a, params, seed=3, nonlinearity='mis2'):
    from data_generation.data_generation import simulate
    rng = np.random.default_rng(seed)
    res = []
    print(seed)
    for p in range(1, K):
        for k in range(1, K):
            true_params_1 = dict({'j': j, 'k': k, "p": p, "a": a, "astar": 1})
            true_params_0 = dict({'j': j, 'k': k, "p": p, "a": a, "astar": 0})
            res.append(
                simulate(100000, **params, seed=seed, true_params=true_params_1, nonlinearity=nonlinearity) - simulate(
                    100000, **params, seed=seed, true_params=true_params_0, nonlinearity=nonlinearity))
    return res


def concat_dict(res_rf, res_linear):
    res_dict = {}
    for key in res_rf.keys():
        res_dict[key + '_rf'] = res_rf[key]
        res_dict[key + '_linear'] = res_linear[key]
        # res_dict[key + '_splines'] = res_splines[key]
    return res_dict


def experiments_missing(nonlinearity, params, seed, n=100000):
    from data_generation.data_generation_missing_values_2 import simulate
    print("experiment : ", seed)
    data_all = simulate(n, **params, seed=seed, nonlinearity='mis2', binary=True)

    res_rf = all_methods_binary(
        j=0, K=6, a=1,
        data_all=data_all,
        outcome_algo="honest_rf_classifier",
        b_algo="honest_rf_regressor",
        population_algo="logistic_reg",
        tau_algo='honest_rf_classifier',
        propensity_algo="honest_rf_classifier",
        rho_algo="honest_rf_classifier",
        missing_algo="honest_rf_classifier", binary=True, RCT=True,
        para=False, tmle=True)

    res_para = all_methods_binary(
        j=0, K=6, a=1,
        data_all=data_all,
        outcome_algo="logistic_reg",
        b_algo="linear_reg",
        tau_algo='logistic_reg',
        population_algo="logistic_reg",
        propensity_algo="logistic_reg",
        missing_algo="logistic_reg",
        rho_algo="logistic_reg", para=True, tmle=True, binary=True, RCT=True
    )

    # res_splines = all_methods_binary(
    #    j=0, K=6, a=1,
    #    data_all=data_all,
    #    outcome_algo="spline_classifier",
    #    b_algo="spline_regressor",
    #    population_algo="spline_classifier",
    #    tau_algo="spline_classifier",
    #    propensity_algo="spline_classifier",
    #    rho_algo="spline_classifier",
    #    missing_algo="spline_classifier",binary=True,RCT=True,
    #    para=False, tmle=True)

    res_dict = concat_dict(res_rf[0], res_para[0])
    var_dict = concat_dict(res_rf[1], res_para[1])
    return {"res_dict": res_dict, "var_dict": var_dict}


def experiments(nonlinearity, params, seed, n=100000):
    from data_generation.data_generation import simulate
    print("experiment : ", seed)
    data_all = simulate(n, **params, seed=seed, nonlinearity='mis2', binary=True)
    res_rf = all_methods_binary(
        j=0, K=6, a=1,
        data_all=data_all,
        outcome_algo="honest_rf_classifier",
        b_algo="honest_rf_regressor",
        population_algo="logistic_reg",
        tau_algo='honest_rf_classifier',
        propensity_algo="honest_rf_classifier",
        rho_algo="honest_rf_classifier",
        missing_algo="honest_rf_classifier", binary=True, RCT=True,
        para=False, tmle=True)

    res_para = all_methods_binary(
        j=0, K=6, a=1,
        data_all=data_all,
        outcome_algo="logistic_reg",
        b_algo="linear_reg",
        tau_algo='logistic_reg',
        population_algo="logistic_reg",
        propensity_algo="logistic_reg",
        missing_algo="logistic_reg",
        rho_algo="logistic_reg", para=True, tmle=True, binary=True, RCT=True
    )

    # res_splines = all_methods_binary(
    #    j=0, K=6, a=1,
    #    data_all=data_all,
    #    outcome_algo="spline_classifier",
    #    b_algo="spline_regressor",
    #    population_algo="spline_classifier",
    #    tau_algo="spline_classifier",
    #    propensity_algo="spline_classifier",
    #    rho_algo="spline_classifier",
    #    missing_algo="spline_classifier",binary=True,RCT=True,
    #    para=False, tmle=True)

    res_dict = concat_dict(res_rf[0], res_para[0])
    var_dict = concat_dict(res_rf[1], res_para[1])
    return {"res_dict": res_dict, "var_dict": var_dict}


file_name = BASE_DIR/"simu/res/true_nonlinear_my_K=6_big2.pkl"
if file_name.exists():
    with open(file_name, "rb") as f:
        data = pickle.load(f)
    true_low = data["true_nonlinear"]
else:
    print("ok")
    true_low = Parallel(n_jobs=-1)(
        delayed(true_value_scenario)(
            j=0, K=6, a=1, params=params, seed=3, nonlinearity='mis2')
        for i in range(100))
    true_linear = np.mean(true_low, axis=0)
    data = {"true_nonlinear": true_low}
    # Sauvegarder
    file_name.parent.mkdir(parents=True, exist_ok=True)
    with open(file_name, "wb") as f:
        pickle.dump(data, f)



def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")



N=100000


file_name = BASE_DIR/"res/version2.0/res_nonlinear_my_K=6_100000.pkl"
for k in range(40):
    print("round :"+str(k))
    start =time.perf_counter()
    results_linear = Parallel(n_jobs=a)(delayed(experiments)(nonlinearity ='mis2', params =params, seed=25*k+i, n=N) for i in range(25))
    end =time.perf_counter()
    print(f"{end - start} seconds")
    res, var = all_results_to_dict(results_linear)
    data = dict({"res": res, "var": var})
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



file_name = BASE_DIR / "res/version2.0/res_nonlinear_my_K=6_missing_100000.pkl"
for k in range(20):
    print("round :" + str(k))
    start = time.perf_counter()
    results_linear = Parallel(n_jobs=a)(
        delayed(experiments_missing)(nonlinearity='mis2', params=params, seed=25 * k + i, n=N) for i in range(25))
    end = time.perf_counter()
    print(f"{end - start} seconds")
    res, var = all_results_to_dict(results_linear)
    data = dict({"res": res, "var": var})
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



file_name = BASE_DIR/"res/version2.0/res_nonlinear_my_K=6_100000.pkl"
for k in range(40):
    print("round :"+str(k))
    start =time.perf_counter()
    results_linear = Parallel(n_jobs=a)(delayed(experiments)(nonlinearity ='mis2', params =params, seed=25*k+i, n=N) for i in range(25))
    end =time.perf_counter()
    print(f"{end - start} seconds")
    res, var = all_results_to_dict(results_linear)
    data = dict({"res": res, "var": var})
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



file_name = BASE_DIR / "res/version2.0/res_nonlinear_my_K=6_missing_100000.pkl"
for k in range(20):
    print("round :" + str(k))
    start = time.perf_counter()
    results_linear = Parallel(n_jobs=a)(
        delayed(experiments_missing)(nonlinearity='mis2', params=params, seed=25 * k + i, n=N) for i in range(25))
    end = time.perf_counter()
    print(f"{end - start} seconds")
    res, var = all_results_to_dict(results_linear)
    data = dict({"res": res, "var": var})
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
