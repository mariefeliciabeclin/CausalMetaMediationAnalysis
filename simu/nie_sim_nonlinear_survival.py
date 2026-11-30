import pandas as pd
import numpy as np
import warnings


import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.nie_estimation import all_methods_binary

from pathlib import Path
import os
import pickle

import sys
# PATCH CRITIQUE POUR PICKLE ANCIEN
sys.modules['numpy._core'] = np.core
sys.modules['numpy._core.multiarray'] = np.core.multiarray
sys.modules['numpy._core.numeric'] = np.core.numeric
print("ok")

from scipy.stats import norm
current_dir = os.getcwd()
BASE_DIR = Path(current_dir)


print(BASE_DIR)


from joblib import Parallel, delayed
from data_generation.data_generation_survival import simulate


warnings.filterwarnings("ignore")

print("ok")

current_dir = os.getcwd()
BASE_DIR = Path(current_dir)

params = dict({
    "beta_dict": dict({
        "beta_0": [-0.25, 0.5, 0.8, 0.1],
        "beta_1": [-0.25, 0.5, 0.8, 0.2],
        "beta_2": [-0.25, 0.5, 0.8, 0.5],
        "beta_3": [-0.25, 0.5, 0.8, 0.1],
        "beta_4": [-0.25, 0.5, 0.8, 0.5],
        "beta_5": [-0.25, 0.5, 0.8, 0.2],
    }),
    "omega_dict": dict({
        "omega_0": [0.5, 0.8, 0.5, 1.2],
        "omega_1": [0.5, 0.8, 0.5, 1.4],
        "omega_2": [0.5, 0.8, 0.5, 0.8],
        "omega_3": [0.5, 0.8, 0.5, 1.4],
        "omega_4": [0.5, 0.8, 0.5, 0.8],
        "omega_5": [0.5, 0.8, 0.5, 1.2],
    })
})


def expit(x):
    return 1 / (1 + np.exp(-x))


def concat_dict(res_rf, res_linear):
    res_dict = {}
    for key in res_rf.keys():
        res_dict[key + '_rf'] = res_rf[key]
        res_dict[key + '_linear'] = res_linear[key]
    return res_dict

from joblib import cpu_count
a = cpu_count()

def true_value_scenario(j,K,a, params, seed, nonlinearity='mis2'):
    rng = np.random.default_rng(seed)
    res = []
    for p in range(1,K):
        for k in range(1,K):
            true_params_1 = dict({'j':j, 'k':k,"p":p, "a":a, "astar":1})
            true_params_0 = dict({'j': j, 'k': k, "p": p, "a": a, "astar": 0})
            res.append(simulate(100000, **params, seed=seed, true_params=true_params_1, nonlinearity=nonlinearity) - simulate(100000, **params, seed=seed, true_params=true_params_0, nonlinearity=nonlinearity))
    return res


#d =  Parallel(n_jobs=a)(delayed(true_value_scenario)(0,6,1, params=params, seed=i, nonlinearity="mis2") for i in range(100))
#d = pd.DataFrame(d).mean()
#d = np.array(d)
#print('array true', d)

d = [0.07636593, 0.07627651, 0.07674841, 0.07526113 ,0.0747389,  0.04292757,
 0.04283407, 0.04344142, 0.0419394,  0.04190351, 0.07637765, 0.07607092,
 0.07619364, 0.07519628, 0.0750656,  0.04324631, 0.04341876, 0.04296334,
 0.04203065, 0.04196325, 0.06529086, 0.06555156, 0.06543548, 0.06422083,
 0.06429804]



n=60000
print("true value", d)
print("********************************************")
def experiments(seed, n):
    print(seed)
    #res =all_methods_binary(0, K=6, a=1, data_all=simulate(n, **params, seed=2, nonlinearity="linear"),
    #                  outcome_algo="honest_rf_classifier", pt_algo=  "honest_rf_classifier", b_algo=  "honest_rf_regressor", population_algo=  "logistic_reg", propensity_algo=  "honest_rf_classifier", rho_algo=  "honest_rf_classifier", tau_algo=  "honest_rf_classifier", tmle=False)

    res_para = all_methods_binary(0, K=6, a=1, data_all=simulate(n=n, **params, seed=seed, nonlinearity="mis2"),
                                  outcome_algo="logistic_reg", pt_algo="logistic_reg",
                                  b_algo="linear_reg", population_algo="logistic_reg",
                                  propensity_algo="logistic_reg", rho_algo="logistic_reg",
                                  tau_algo= "logistic_reg", tmle=True, para=True)

    res_rf = all_methods_binary(0, K=6, a=1, data_all=simulate(n=n, **params, seed=seed, nonlinearity="mis2"),
                             outcome_algo="honest_rf_classifier", pt_algo="honest_rf_classifier",
                             b_algo="honest_rf_regressor", population_algo="logistic_reg",
                             propensity_algo="honest_rf_classifier", rho_algo="honest_rf_classifier",
                             tau_algo="honest_rf_classifier", tmle=True, para=False)

    res_dict = concat_dict(res_rf[0], res_para[0])
    var_dict = concat_dict(res_rf[1], res_para[1])
    #bias_dict = concat_dict(res_rf[2], res_para[2])

    #return {"res_dict": res_rf[0], "var_dict": res_rf[1], "eif_dict": res_rf[2]}
    #return {"res_dict": res_dict, "var_dict": var_dict, "eif_dict": bias_dict}
    return {"res_dict": res_dict, "var_dict": var_dict}


results = Parallel(n_jobs=a)(delayed(experiments)(n=n,seed=i) for i in range(300))

#def result_to_dict(results, dict_to_extract):
#    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

#def all_results_to_dict(results):
#    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict"),  result_to_dict(results,"eif_dict")

#res, var, eif= all_results_to_dict(results)


def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")

res, var= all_results_to_dict(results)


def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05, n=20000):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    Sigma =var_dict[col_var]
    Sigma =np.array(list(Sigma.values()))
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    if col_var=="var_plugin":
        print(Sigma)
    z = norm.ppf(1 - alpha / 2)
    if "var_plugin" in col_var:
        std_err = [np.sqrt(np.diag(S[0]))  for S in Sigma]
    elif "var_ipw" in col_var:
        std_err = [np.sqrt(np.diag(S))  for S in Sigma]
    else :
        std_err = [np.sqrt(np.diag(S)) / np.sqrt(n) for S in Sigma]
    lower = [est[i] - z * std_err[i] for i in range(len(est))]
    upper = [est[i] + z * std_err[i] for i in range(len(est))]
    return np.mean((lower <= true_value) & (upper >= true_value), axis=0)

def bias(col_est, res_dict,  true_value):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    lower = [est[i] - true_value for i in range(len(est))]
    return np.mean(lower , axis=0)

def eifm(col_est, eif_dict ):
    est = eif_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    return np.mean(est , axis=0)

def compute_coverage(res_dict, var_dict, true_value, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [ "os_rf","os_bis_rf", "tmle_rf", "os_linear","os_bis_linear", "tmle_linear","plugin_linear"]
    #methods = [ "os_rf","os_bis_rf","tmle_rf","tmle_linear", "os_linear","os_bis_linear"]
    methods = ["os_rf",  "tmle_rf", "tmle_linear", "os_linear", ]
    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = coverage(meth, "var_"+meth, res_dict, var_dict, true_value, n=n)
    return coverage_dict

def compute_bias(res_dict,  true_value,):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [  "os_rf","os_bis_rf", "os_linear","os_bis_linear"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] =bias(meth, res_dict, true_value)
    return bias_dict

def compute_eifm(eif_dict, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    methods = [  "os_rf","os_bis_rf", "os_linear"]
    #methods = ["os", "os_bis"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]

    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = eifm("eif_"+meth, eif_dict)
    return coverage_dict

#data= dict({"res": res, "var": var, "eif": eif})
data= dict({"res": res, "var": var})
file_name = BASE_DIR/"res/res_survival_nonlinear_rf.pkl"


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

    #df_old_eif = pd.DataFrame(data_old['eif'])
    #df_new_eif = pd.DataFrame(data['eif'])
    #data_new['eif'] = pd.concat([df_old_eif, df_new_eif], ignore_index=True)

    with open(file_name, "wb") as f:
        pickle.dump(data_new, f)

else:
    with open(file_name, "wb") as f:
        pickle.dump(data, f)
cover = pd.DataFrame(compute_coverage(res_dict=res,var_dict= var, true_value=d, n=n))

cover_mean = cover.mean()

print(cover)
print("*****************************")

print(cover_mean)

bias_results = pd.DataFrame(compute_bias(res_dict=res, true_value=d))
print("****************************")

print(bias_results)





results = Parallel(n_jobs=a)(delayed(experiments)(n=n,seed=600+i) for i in range(300))

#def result_to_dict(results, dict_to_extract):
#    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

#def all_results_to_dict(results):
#    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict"),  result_to_dict(results,"eif_dict")

#res, var, eif= all_results_to_dict(results)


def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")

res, var= all_results_to_dict(results)


def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05, n=20000):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    Sigma =var_dict[col_var]
    Sigma =np.array(list(Sigma.values()))
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    if col_var=="var_plugin":
        print(Sigma)
    z = norm.ppf(1 - alpha / 2)
    if "var_plugin" in col_var:
        std_err = [np.sqrt(np.diag(S[0]))  for S in Sigma]
    elif "var_ipw" in col_var:
        std_err = [np.sqrt(np.diag(S))  for S in Sigma]
    else :
        std_err = [np.sqrt(np.diag(S)) / np.sqrt(n) for S in Sigma]
    lower = [est[i] - z * std_err[i] for i in range(len(est))]
    upper = [est[i] + z * std_err[i] for i in range(len(est))]
    return np.mean((lower <= true_value) & (upper >= true_value), axis=0)

def bias(col_est, res_dict,  true_value):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    lower = [est[i] - true_value for i in range(len(est))]
    return np.mean(lower , axis=0)

def eifm(col_est, eif_dict ):
    est = eif_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    return np.mean(est , axis=0)

def compute_coverage(res_dict, var_dict, true_value, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [ "os_rf","os_bis_rf", "tmle_rf", "os_linear","os_bis_linear", "tmle_linear","plugin_linear"]
    #methods = [ "os_rf","os_bis_rf","tmle_rf","tmle_linear", "os_linear","os_bis_linear"]
    methods = ["os_rf",  "tmle_rf", "tmle_linear", "os_linear", ]
    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = coverage(meth, "var_"+meth, res_dict, var_dict, true_value, n=n)
    return coverage_dict

def compute_bias(res_dict,  true_value,):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [  "os_rf","os_bis_rf", "os_linear","os_bis_linear"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] =bias(meth, res_dict, true_value)
    return bias_dict

def compute_eifm(eif_dict, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    methods = [  "os_rf","os_bis_rf", "os_linear"]
    #methods = ["os", "os_bis"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]

    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = eifm("eif_"+meth, eif_dict)
    return coverage_dict

#data= dict({"res": res, "var": var, "eif": eif})
data= dict({"res": res, "var": var})
file_name = BASE_DIR/"res/res_survival_nonlinear_rf.pkl"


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

    #df_old_eif = pd.DataFrame(data_old['eif'])
    #df_new_eif = pd.DataFrame(data['eif'])
    #data_new['eif'] = pd.concat([df_old_eif, df_new_eif], ignore_index=True)

    with open(file_name, "wb") as f:
        pickle.dump(data_new, f)

else:
    with open(file_name, "wb") as f:
        pickle.dump(data, f)
cover = pd.DataFrame(compute_coverage(res_dict=res,var_dict= var, true_value=d, n=n))

cover_mean = cover.mean()

print(cover)
print("*****************************")

print(cover_mean)

bias_results = pd.DataFrame(compute_bias(res_dict=res, true_value=d))
print("****************************")

print(bias_results)


results = Parallel(n_jobs=a)(delayed(experiments)(n=n,seed=900+i) for i in range(300))

#def result_to_dict(results, dict_to_extract):
#    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

#def all_results_to_dict(results):
#    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict"),  result_to_dict(results,"eif_dict")

#res, var, eif= all_results_to_dict(results)


def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")

res, var= all_results_to_dict(results)


def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05, n=20000):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    Sigma =var_dict[col_var]
    Sigma =np.array(list(Sigma.values()))
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    if col_var=="var_plugin":
        print(Sigma)
    z = norm.ppf(1 - alpha / 2)
    if "var_plugin" in col_var:
        std_err = [np.sqrt(np.diag(S[0]))  for S in Sigma]
    elif "var_ipw" in col_var:
        std_err = [np.sqrt(np.diag(S))  for S in Sigma]
    else :
        std_err = [np.sqrt(np.diag(S)) / np.sqrt(n) for S in Sigma]
    lower = [est[i] - z * std_err[i] for i in range(len(est))]
    upper = [est[i] + z * std_err[i] for i in range(len(est))]
    return np.mean((lower <= true_value) & (upper >= true_value), axis=0)

def bias(col_est, res_dict,  true_value):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    lower = [est[i] - true_value for i in range(len(est))]
    return np.mean(lower , axis=0)

def eifm(col_est, eif_dict ):
    est = eif_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    return np.mean(est , axis=0)

def compute_coverage(res_dict, var_dict, true_value, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [ "os_rf","os_bis_rf", "tmle_rf", "os_linear","os_bis_linear", "tmle_linear","plugin_linear"]
    #methods = [ "os_rf","os_bis_rf","tmle_rf","tmle_linear", "os_linear","os_bis_linear"]
    methods = ["os_rf",  "tmle_rf", "tmle_linear", "os_linear", ]
    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = coverage(meth, "var_"+meth, res_dict, var_dict, true_value, n=n)
    return coverage_dict

def compute_bias(res_dict,  true_value,):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [  "os_rf","os_bis_rf", "os_linear","os_bis_linear"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] =bias(meth, res_dict, true_value)
    return bias_dict

def compute_eifm(eif_dict, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    methods = [  "os_rf","os_bis_rf", "os_linear"]
    #methods = ["os", "os_bis"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]

    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = eifm("eif_"+meth, eif_dict)
    return coverage_dict

#data= dict({"res": res, "var": var, "eif": eif})
data= dict({"res": res, "var": var})
file_name = BASE_DIR/"res/res_survival_nonlinear_rf.pkl"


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

    #df_old_eif = pd.DataFrame(data_old['eif'])
    #df_new_eif = pd.DataFrame(data['eif'])
    #data_new['eif'] = pd.concat([df_old_eif, df_new_eif], ignore_index=True)

    with open(file_name, "wb") as f:
        pickle.dump(data_new, f)

else:
    with open(file_name, "wb") as f:
        pickle.dump(data, f)
cover = pd.DataFrame(compute_coverage(res_dict=res,var_dict= var, true_value=d, n=n))

cover_mean = cover.mean()

print(cover)
print("*****************************")

print(cover_mean)

bias_results = pd.DataFrame(compute_bias(res_dict=res, true_value=d))
print("****************************")

print(bias_results)






#def result_to_dict(results, dict_to_extract):
#    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

#def all_results_to_dict(results):
#    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict"),  result_to_dict(results,"eif_dict")

#res, var, eif= all_results_to_dict(results)


def result_to_dict(results, dict_to_extract):
    return pd.DataFrame([r[dict_to_extract] for r in results]).to_dict()

def all_results_to_dict(results):
    return result_to_dict(results,"res_dict"), result_to_dict(results,"var_dict")




def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05, n=20000):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    Sigma =var_dict[col_var]
    Sigma =np.array(list(Sigma.values()))
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    if col_var=="var_plugin":
        print(Sigma)
    z = norm.ppf(1 - alpha / 2)
    if "var_plugin" in col_var:
        std_err = [np.sqrt(np.diag(S[0]))  for S in Sigma]
    elif "var_ipw" in col_var:
        std_err = [np.sqrt(np.diag(S))  for S in Sigma]
    else :
        std_err = [np.sqrt(np.diag(S)) / np.sqrt(n) for S in Sigma]
    lower = [est[i] - z * std_err[i] for i in range(len(est))]
    upper = [est[i] + z * std_err[i] for i in range(len(est))]
    return np.mean((lower <= true_value) & (upper >= true_value), axis=0)

def bias(col_est, res_dict,  true_value):
    est = res_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    true_value = np.asarray(true_value)
    lower = [est[i] - true_value for i in range(len(est))]
    return np.mean(lower , axis=0)

def eifm(col_est, eif_dict ):
    est = eif_dict[col_est]          # shape: (n_sim, p) or (p,)
    est = np.array(list(est.values()))
    return np.mean(est , axis=0)

def compute_coverage(res_dict, var_dict, true_value, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [ "os_rf","os_bis_rf", "tmle_rf", "os_linear","os_bis_linear", "tmle_linear","plugin_linear"]
    #methods = [ "os_rf","os_bis_rf","tmle_rf","tmle_linear", "os_linear","os_bis_linear"]
    methods = ["os_rf",  "tmle_rf", "tmle_linear", "os_linear", ]
    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = coverage(meth, "var_"+meth, res_dict, var_dict, true_value, n=n)
    return coverage_dict

def compute_bias(res_dict,  true_value,):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    #methods = [  "os_rf","os_bis_rf", "os_linear","os_bis_linear"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] =bias(meth, res_dict, true_value)
    return bias_dict

def compute_eifm(eif_dict, n=20000):
    #methods = ['os_rf', 'os_linear', 'tmle_rf', 'tmle_linear', "plugin_linear", "ipw_linear", "ipw_2_linear"]
    methods = [  "os_rf","os_bis_rf", "os_linear"]
    #methods = ["os", "os_bis"]
    methods = [ "os_rf","tmle_rf","tmle_linear", "os_linear"]

    coverage_dict = dict({})
    for meth in methods:
        coverage_dict[meth] = eifm("eif_"+meth, eif_dict)
    return coverage_dict

#data= dict({"res": res, "var": var, "eif": eif})



for k in range(10):
    results = Parallel(n_jobs=a)(delayed(experiments)(n=n,seed=1000+1000*k+i) for i in range(200))
    data= dict({"res": res, "var": var})
    res, var= all_results_to_dict(results)

    file_name = BASE_DIR/"res/res_survival_nonlinear_rf.pkl"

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

        #df_old_eif = pd.DataFrame(data_old['eif'])
        #df_new_eif = pd.DataFrame(data['eif'])
        #data_new['eif'] = pd.concat([df_old_eif, df_new_eif], ignore_index=True)
        with open(file_name, "wb") as f:
            pickle.dump(data_new, f)
    else:
        with open(file_name, "wb") as f:
            pickle.dump(data, f)








