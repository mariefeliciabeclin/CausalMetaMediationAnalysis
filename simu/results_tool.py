import pickle



from pathlib import Path
import os

current_dir = os.getcwd()
BASE_DIR = Path(current_dir)

import pickle
from scipy.stats import norm

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def concat_dict(res_rf, res_linear):
    res_dict = {}
    for key in res_rf.keys():
        res_dict[key + '_rf'] = res_rf[key]
        res_dict[key + '_linear'] = res_linear[key]
    return res_dict


def coverage(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05,n=20000):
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


def coverage_MC(col_est, col_var, res_dict, var_dict, true_value, alpha=0.05,n=40000):
    est = np.asarray(res_dict[col_est])          # shape: (n_sim, p) or (p,)
    Sigma = np.asarray(var_dict[col_var])        # shape: (p, p)
    true_value = np.asarray(true_value)
    z = norm.ppf(1 - alpha / 2)

    std_err =  np.std(np.array([(est[i] - true_value) for i in range(len(est))] ),axis =0)
    print("std_err", len(std_err))
    lower = [est[i] - z * std_err for i in range(len(est))]
    upper = [est[i] + z * std_err for i in range(len(est))]

    return np.mean((lower <= (true_value )) & (upper >= (true_value )), axis=0)

from scipy.stats import chi2, f


def coverage_ellipse(col_est, col_var, res_dict, var_dict,
                     true_value, alpha=0.05,n=40000):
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

def coverage_MC(col_est, res_dict,true_value, alpha=0.05,n=20000):
    est = np.asarray(res_dict[col_est])          # shape: (n_sim, p) or (p,)
    z = norm.ppf(1 - alpha / 2)
    std_err =  np.std(np.array([(est[i] - true_value) for i in range(len(est))] ),axis =0)
    print("std_err", len(std_err))
    lower = [est[i] - z * std_err for i in range(len(est))]
    upper = [est[i] + z * std_err for i in range(len(est))]

    return np.mean((lower <= (true_value )) & (upper >= (true_value )), axis=0)


def compute_coverage(res_dict, var_dict, true_value,n=20000, MC=False):
    #methods = ['os', 'tmle', 'plugin', 'ipw_2','ipw']
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf']
    if MC: 
        methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear', 'ipw_linear', 'plugin_rf', 'ipw_2_rf', 'ipw_rf' ]
    coverage_dict = dict({})
    for meth in methods:
        if MC:
            coverage_dict[meth] = coverage_MC(
                meth, res_dict,  true_value, n=n
        )
        else:
            coverage_dict[meth] = coverage(
                meth, "var_" + meth, res_dict, var_dict, true_value, n=n
        )
    return coverage_dict


def bias(col_est, res_dict, true_value):
    est = np.asarray(res_dict[col_est])
    true_value = np.asarray(true_value)
    bias = [((est[i] - true_value)/true_value)*100 for i in range(len(est))]
    return bias


def compute_bias(res_dict, true_value):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear']
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear', 'ipw_linear', 'plugin_rf', 'ipw_2_rf', 'ipw_rf' ]

    #methods = ['os', 'tmle', 'plugin', 'ipw_2','ipw']
    #methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf']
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
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear']
    #methods = ['os', 'tmle', 'plugin', 'ipw_2','ipw']
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear', 'ipw_linear', 'plugin_rf', 'ipw_2_rf', 'ipw_rf' ]
    bias_dict = dict({})
    for meth in methods:
        bias_dict[meth] = abs(bias_mean(meth, res_dict, true_value))
    return bias_dict

def variance( col_var, var_dict, n=40000):
    Sigma = np.asarray(var_dict[col_var])
    if "var_plugin" in col_var:
        print(col_var)
        var_estimations = [np.diag(S) for S in Sigma]
    elif "var_ipw" in col_var:
        var_estimations= [np.diag(S) for S in Sigma]
    else:
        var_estimations = [np.diag(S) / n for S in Sigma]
    return np.mean(var_estimations, axis=0)

def compute_variance(var_dict,n=40000):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear']
    #methods = ['os', 'tmle', 'plugin', 'ipw_2','ipw']
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf']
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

def compute_variance_obs(res_dict,n=40000):
    methods = ['os_rf', 'os_linear', 'tmle_linear', 'tmle_rf', 'plugin_linear', 'ipw_2_linear', 'ipw_linear', 'plugin_rf', 'ipw_2_rf', 'ipw_rf' ]

    variance_dict = dict({})
    for meth in methods:
        variance_dict[meth] = variance_obs(
              meth,res_dict)
    return variance_dict


from scipy.stats import norm
import numpy as np
import pandas as pd


def inference(est_key, var_key, res_dict, var_dict, alpha=0.05, n=10000):
    """
    Compute confidence intervals and p-values for one estimator.
    """
    est = np.asarray(res_dict[est_key])
    sigma = np.asarray(var_dict[var_key])

    z = norm.ppf(1 - alpha / 2)

    if var_key in {"var_plugin", "var_ipw", "var_ipw_2"}:
        std_err = np.sqrt(np.diag(sigma))
    else:
        std_err = np.sqrt(np.diag(sigma)) / np.sqrt(n)

    lower = est - z * std_err
    upper = est + z * std_err

    z_stat = est / std_err
    pvalue = 2 * (1 - norm.cdf(np.abs(z_stat)))

    return {
        "estimate": est,
        "std_err": std_err,
        "lower": lower,
        "upper": upper,
        "z_stat": z_stat,
        "pvalue": pvalue,
    }


def inference_all(res_dict, var_dict, alpha=0.05, n=10000):
    """
    Run inference for all available estimators.
    """
    estimator_map = {
        "os": "var_os",
        "ipw": "var_ipw",
        "ipw_2": "var_ipw_2",
        "plugin": "var_plugin",
        "tmle": "var_tmle",
    }

    rows = []

    for est_key, var_key in estimator_map.items():
        if res_dict.get(est_key) is None or var_dict.get(var_key) is None:
            continue

        var = var_dict[var_key]
        if np.ndim(var) == 0 and np.isnan(var):
            continue

        result = inference(
            est_key=est_key,
            var_key=var_key,
            res_dict=res_dict,
            var_dict=var_dict,
            alpha=alpha,
            n=n,
        )

        for i in range(len(result["estimate"])):
            rows.append({
                "estimator": est_key,
                "param": i,
                "estimate": result["estimate"][i],
                "std_err": result["std_err"][i],
                "lower": result["lower"][i],
                "upper": result["upper"][i],
                "z_stat": result["z_stat"][i],
                "pvalue": result["pvalue"][i],
                "significant": result["pvalue"][i] < alpha,
            })

    return pd.DataFrame(rows)