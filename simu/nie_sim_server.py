
print("let's start")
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



import pickle
from scipy.stats import norm

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05,n=100000):
    est = np.asarray(res_dict[col_est])          # shape: (n_sim, p) or (p,)
    Sigma = np.asarray(var_dict[col_var])        # shape: (p, p)
    true_value = np.asarray(true_value)
    z = norm.ppf(1 - alpha / 2)

    if "var_plugin" in col_var:
        print(col_var)
        std_err = [np.sqrt(np.diag(S)) for S in Sigma]
    elif "var_ipw" in col_var:
        std_err = [np.sqrt(np.diag(S)) for S in Sigma]
    else:
        std_err = [np.sqrt(np.diag(S)) / np.sqrt(n) for S in Sigma]

    lower = [est[i] - z * std_err[i] for i in range(len(est))]
    upper = [est[i] + z * std_err[i] for i in range(len(est))]

    return np.mean((lower <= (true_value )) & (upper >= (true_value )), axis=0)


from scipy.stats import chi2, f


def coverage_ellipse(col_est, col_var, res_dict, var_dict,
                     true_value, alpha=0.05, n=100000):
    """
    Coverage d'une ellipse de confiance (Wald multivarié)
    """

    est = np.stack(res_dict[col_est].values)     # (n_sim, p)
    Sigma = np.stack(var_dict[col_var].values)   # (n_sim, p, p) ou (p, p)
    true_value = np.asarray(true_value)

    n_sim, p = est.shape

    q = f.ppf(1 - alpha, p, n - p)
    print(q)

    stat = np.empty(n_sim)
    for i in range(n_sim):
        Sigma_inv = np.linalg.inv(Sigma[i] + 0.001 * np.eye(p))
        Sigma_inv = np.linalg.inv(Sigma[i])
        diff = est[i] - true_value
        eigvals, eigvecs = np.linalg.eigh(Sigma[i])
        print(f"Simulation {i+1}, max lambda =", np.max(eigvals))
        stat[i] = n * diff @ Sigma_inv @ diff
    return np.mean(stat <= q)




def compute_coverage(res_dict, var_dict, true_value,n=100000):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf',
               'ipw_linear', 'ipw_2_linear', "plugin_linear"]
    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = coverage(
            meth, "var_" + meth, res_dict, var_dict, true_value, n=n)
    return coverage_dict


def bias(col_est, res_dict, true_value):
    est = np.asarray(res_dict[col_est])
    true_value = np.asarray(true_value)
    bias = [est[i] - true_value for i in range(len(est))]
    return bias

def variance( col_var, var_dict, n=100000):
    Sigma = np.asarray(var_dict[col_var])
    if "var_plugin" in col_var:
        print(col_var)
        var_estimations = [np.diag(S) for S in Sigma]
    elif "var_ipw" in col_var:
        var_estimations= [np.diag(S) for S in Sigma]
    else:
        var_estimations = [np.diag(S) / n for S in Sigma]
    return np.mean(var_estimations, axis=0)

def compute_variance(var_dict,n=
                     100000):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf',
               'ipw_linear', 'ipw_2_linear', "plugin_linear"]
    variance_dict = dict({})
    for meth in methods:
        variance_dict[meth] = variance(
             "var_" + meth,var_dict,n)
    return variance_dict


def variance_obs( col_est, res_dict):
    est = np.asarray(res_dict[col_est])
    est = np.array([e for e in est])
    print(est.shape)
    var_obs = np.var(est, axis=0)
    print("variance obs =", var_obs)
    return var_obs

def compute_variance_obs(res_dict,n=100000):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf',
               'ipw_linear', 'ipw_2_linear', "plugin_linear"]
    variance_dict = dict({})
    for meth in methods:
        variance_dict[meth] = variance_obs(
              meth,res_dict)
    return variance_dict


def compute_bias(res_dict, true_value):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf',
               'ipw_linear', 'ipw_2_linear', "plugin_linear"]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] = bias(meth, res_dict, true_value)
    return bias_dict


def bias_mean(col_est, res_dict, true_value):
    est = np.asarray(res_dict[col_est])
    true_value = np.asarray(true_value)
    bias = np.mean([((est[i] - true_value)/true_value)*100 for i in range(len(est))], axis=0)
    return bias

def compute_bias_mean(res_dict, true_value):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf',
               'ipw_linear', 'ipw_2_linear', "plugin_linear"]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] = abs(bias_mean(meth, res_dict, true_value))
    return bias_dict


def coverage_ma(summa, zeta):

    z = norm.ppf(1 - 0.05 / 2)
    lower = [summa["Zeta"][i] - z * np.sqrt(summa["V"][i]) for i in range(len(summa))]
    upper = [summa["Zeta"][i] + z * np.sqrt(summa["V"][i])  for i in range(len(summa))]

    return np.mean((lower <= (zeta )) & (upper >= (zeta )), axis=0)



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
        outcome_algo="rf_classifier",
        b_algo="rf_regressor",
        population_algo="logistic_reg",
        tau_algo='rf_classifier',
        propensity_algo="rf_classifier",
        rho_algo="rf_classifier",
        missing_algo="rf_classifier", binary=True, RCT=True,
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
        outcome_algo="rf_classifier",
        b_algo="rf_regressor",
        population_algo="logistic_reg",
        tau_algo='rf_classifier',
        propensity_algo="rf_classifier",
        rho_algo="rf_classifier",
        missing_algo="rf_classifier", binary=True, RCT=True,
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
    print("ok")
    with open(file_name, "rb") as f:
        data = pickle.load(f)
    true = data["true_nonlinear"]
else:
    print("ok")
    true= Parallel(n_jobs=-1)(
        delayed(true_value_scenario)(
            j=0, K=6, a=1, params=params, seed=3, nonlinearity='mis2')
        for i in range(100))
    true_linear = np.mean(true, axis=0)
    data = {"true_nonlinear": true}
    # Sauvegarder
    file_name.parent.mkdir(parents=True, exist_ok=True)
    with open(file_name, "wb") as f:
        pickle.dump(data, f)


zeta0=np.mean(true['true_nonlinear'])
print(zeta0)

def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")



N=100000



print("let's start")

file_name = BASE_DIR / "res/version2.0/res_nonlinear_my_K=6_missing_100000.pkl"
for k in range(80):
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


df = pd.DataFrame(data['res'])
df_var = pd.DataFrame(data['var'])
zeta0=np.mean(true['true_nonlinear'])

from src.meta_analysis_stp import heterogeneities,summary_average
res =dict({})
res_m =dict({})
summary = dict({})
cover = dict({})

for estimator, serie in df.items():
    a=pd.DataFrame([heterogeneities(s, 5,5) for s in serie])
    am=a.median()
    res_m[estimator] = am
    res[estimator] = a
    summary[estimator] = pd.DataFrame([summary_average(s, df_var["var_"+estimator].iloc[i], n=100000) for i,s in enumerate(serie)])
    cover[estimator] =coverage_ma(summary[estimator] , zeta0)
print(res_m['tmle_rf']["eta^2"])
res_summary =dict({})
res_summary['coverage']= cover
res_summary['bias'] = {  estimator: 100*abs((np.mean(summary[estimator]['Zeta']) - zeta0)/zeta0)    for estimator, serie in df.items() if "splines" not in estimator   }
res_summary["eta^2"] = {estimator : res_m[estimator]["eta^2"] for estimator, serie in df.items() }
res_summary["xi^2"]= {estimator : res_m[estimator]["xi^2"] for estimator, serie in df.items() }
res_summary["interaction"] = {estimator : res_m[estimator]["interaction"]for estimator, serie in df.items()  }
res_summary['V'] = { estimator: np.mean(summary[estimator]['V']) for estimator, serie in df.items() if "splines" not in estimator   }

res= pd.DataFrame(res_summary)

print('missing')

print(res)

file_name = BASE_DIR/"res/version2.0/res_nonlinear_my_K=6_100000.pkl"
for k in range(80):
    print("round :"+str(k))
    start =time.perf_counter()
    results_linear = Parallel(n_jobs=a)(delayed(experiments)(nonlinearity ='mis2', params =params, seed=20*k+i, n=N) for i in range(25))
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


df = pd.DataFrame(data['res'])
df_var = pd.DataFrame(data['var'])
zeta0=np.mean(true['true_nonlinear'])

from src.meta_analysis_stp import heterogeneities,summary_average
res =dict({})
res_m =dict({})
summary = dict({})
cover = dict({})

for estimator, serie in df.items():
    a=pd.DataFrame([heterogeneities(s, 5,5) for s in serie])
    am=a.median()
    res_m[estimator] = am
    res[estimator] = a
    summary[estimator] = pd.DataFrame([summary_average(s, df_var["var_"+estimator].iloc[i], n=100000) for i,s in enumerate(serie)])
    cover[estimator] =coverage_ma(summary[estimator] , zeta0)
print(res_m['tmle_rf']["eta^2"])
res_summary =dict({})
res_summary['coverage']= cover
res_summary['bias'] = {  estimator: 100*abs((np.mean(summary[estimator]['Zeta']) - zeta0)/zeta0)    for estimator, serie in df.items() if "splines" not in estimator   }
res_summary["eta^2"] = {estimator : res_m[estimator]["eta^2"] for estimator, serie in df.items() }
res_summary["xi^2"]= {estimator : res_m[estimator]["xi^2"] for estimator, serie in df.items() }
res_summary["interaction"] = {estimator : res_m[estimator]["interaction"]for estimator, serie in df.items()  }
res_summary['V'] = { estimator: np.mean(summary[estimator]['V']) for estimator, serie in df.items() if "splines" not in estimator   }

res= pd.DataFrame(res_summary)

print('no_missing')

print(res)