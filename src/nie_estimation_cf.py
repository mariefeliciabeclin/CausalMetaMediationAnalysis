import pandas as pd
import numpy as np
from scipy.optimize import root_scalar
from src.tools import get_X, expit, clip01, get_model, create_missing_ind_all, make_S
from scipy.special import logit
import copy

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import warnings
from scipy.optimize import OptimizeWarning

warnings.filterwarnings(
    "ignore",
    message="Unknown solver options: iprint",
    category=OptimizeWarning,
)

from econml.grf import RegressionForest
from src.config import FEATURES, FEATURES_XM, EPSILON, KSURVIVAL, KBINARY, TSIZE
from src.models import (
    outcome_model, rho_model, tau_model,
    population_model, propensity_model,
    find_bracket, b_model_binary, b_model,
    missing_model_m, missing_model_y, lamb,
    g_censur)


# =========================================================
# IPW
# =========================================================

def IPW(j, K, a, data_all, K_0=1,
        population_algo="logistic_reg",
        rho_algo="logistic_reg",
        propensity_algo="logistic_reg",
        tau_algo="logistic_reg",
        missing_algo=None,
        RCT=False,
        ):
    data_all = create_missing_ind_all(data_all)
    res = []

    tau_hat = tau_model(data_all=data_all, tau_algo=tau_algo)
    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    rho_hat = [rho_model(k=k, data_all=data_all, rho_algo=rho_algo) for k in range(K_0, K)]
    pi_hat = [propensity_model(k=k, data_all=data_all, propensity_algo=propensity_algo, RCT=RCT) for k in range(K_0, K)]

    miss_y = [missing_model_y(a=a, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(K_0, K)]
    miss_m_1 = [missing_model_m(a=1, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(K_0, K)]
    miss_m_0 = [missing_model_m(a=0, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(K_0, K)]

    X = [get_X(df) for df in data_all]
    XM = [get_X(df, features=FEATURES_XM) for df in data_all]
    M = [df["M"].to_numpy() for df in data_all]
    A = [df["A"].to_numpy() for df in data_all]
    R = [df["R"].to_numpy() for df in data_all]
    R_star = [df["R_star"].to_numpy() for df in data_all]
    Y = [df["Y"].to_numpy() for df in data_all]

    nj = len(data_all[j])

    for p in range(K_0, K):
        for k in range(K_0, K):

            Xk = X[k]
            Mk = M[k]
            XMk = XM[k]
            Ak = A[k]
            Rk = R[k]
            Rsk = R_star[k]
            Yk = Y[k]

            mask = (Ak == a) & (Rk == 0) & (Rsk == 0)

            if not np.any(mask):
                res.append(0.0)
                continue

            Xk_m = Xk[mask]
            Mk_m = Mk[mask]
            XMk_m = XMk[mask]

            rho_p_0 = rho_hat[p - 1](XMk_m, 0)
            rho_p_1 = rho_hat[p - 1](XMk_m, 1)
            rho_k = rho_hat[k - 1](XMk_m, a)

            tau_p = tau_hat(XMk_m, k=p)
            tau_k = tau_hat(XMk_m, k=k)

            pj = p_hat(Xk_m, k=j)
            pp = p_hat(Xk_m, k=p)

            pi_p1 = pi_hat[p - 1](Xk_m, 1)
            pi_p0 = pi_hat[p - 1](Xk_m, 0)

            missy = miss_y[k - 1](XMk_m)
            missm1 = miss_m_1[p - 1](Xk_m)
            missm0 = miss_m_0[p - 1](Xk_m)

            num1 = rho_p_1 * tau_p * pj
            den1 = rho_k * tau_k * pi_p1 * missy * missm1 * pp

            num0 = rho_p_0 * tau_p * pj
            den0 = rho_k * tau_k * pi_p0 * missy * missm0 * pp

            val = ((num1 / den1) - (num0 / den0)) * Yk[mask]

            res.append(val.sum() / nj)

    return res


def IPW_survival(j, K, a, data_all, K_0=1,
                 population_algo="logistic_reg",
                 rho_algo="logistic_reg",
                 propensity_algo="logistic_reg",
                 tau_algo="logistic_reg",
                 pt_algo="logistic_reg",
                 outcome_algo="logistic_reg",
                 missing_algo=None,
                 RCT=False):
    data_all = create_missing_ind_all(data_all)
    res = []

    nj = len(data_all[j])

    tau_hat = tau_model(data_all=data_all, tau_algo=tau_algo)
    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    rho_hat = [rho_model(k=k, data_all=data_all, rho_algo=rho_algo) for k in range(K_0, K)]
    pi_hat = [propensity_model(k=k, data_all=data_all, propensity_algo=propensity_algo, RCT=RCT)
              for k in range(K_0, K)]

    miss_y = [missing_model_y(a=a, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(K_0, K)]
    miss_m_1 = [missing_model_m(a=1, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(K_0, K)]
    miss_m_0 = [missing_model_m(a=0, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(K_0, K)]

    X = [get_X(df) for df in data_all]
    XM = [get_X(df, features=FEATURES_XM) for df in data_all]
    A = [df["A"].to_numpy() for df in data_all]
    R = [df["R"].to_numpy() for df in data_all]
    R_star = [df["R_star"].to_numpy() for df in data_all]

    # ---- modèles de censure / hasard pour les populations "survie" ----
    cens_ = dict({})
    lamb_ = dict({})
    S_censure = dict({})
    for l in KSURVIVAL:
        lamb_[l] = [lamb(data_all[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        cens_[l] = [g_censur(data_all[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        S_censure[l] = make_S(cens_[l], TSIZE[l])

    for p in range(K_0, K):
        for k in range(K_0, K):

            Xk = X[k]
            XMk = XM[k]
            Ak = A[k]
            Rk = R[k]
            Rsk = R_star[k]

            mask = (Ak == a) & (Rk == 0) & (Rsk == 0)

            if not np.any(mask):
                res.append(0.0)
                continue

            Xk_m = Xk[mask]
            XMk_m = XMk[mask]

            rho_p_0 = rho_hat[p - 1](XMk_m, 0)
            rho_p_1 = rho_hat[p - 1](XMk_m, 1)
            rho_k = rho_hat[k - 1](XMk_m, a)

            tau_p = tau_hat(XMk_m, k=p)
            tau_k = tau_hat(XMk_m, k=k)

            pj = p_hat(Xk_m, k=j)
            pp = p_hat(Xk_m, k=p)

            pi_p1 = pi_hat[p - 1](Xk_m, 1)
            pi_p0 = pi_hat[p - 1](Xk_m, 0)

            missy = miss_y[k - 1](XMk_m)
            missm1 = miss_m_1[p - 1](Xk_m)
            missm0 = miss_m_0[p - 1](Xk_m)

            w1 = (rho_p_1 * tau_p * pj) / (rho_k * tau_k * pi_p1 * missy * missm1 * pp)
            w0 = (rho_p_0 * tau_p * pj) / (rho_k * tau_k * pi_p0 * missy * missm0 * pp)

            if k in KBINARY:
                Yk_m = data_all[k]["Y"].to_numpy()[mask]
                val = (w1 - w0) * Yk_m
            else:
                T_k = data_all[k]["T_tilde"].to_numpy()[mask]
                indicator = (T_k > TSIZE[k])
                val = ((w1 - w0) / S_censure[k](XMk_m)) * indicator

            res.append(val.sum() / nj)

    return res


# =========================================================
# IPW 2
# =========================================================

def IPW_2(j, K, a, data_all, K_0=1,
          population_algo="logistic_reg",
          propensity_algo="logistic_reg",
          outcome_algo="logistic_reg",
          pt_algo="logistic_reg",
          binary=False,
          missing_algo=None,
          RCT=False):
    res = []
    nj = len(data_all[j])

    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    cens_ = dict({})
    lamb_ = dict({})
    Q = dict({})
    S_censure = dict({})
    for l in KSURVIVAL:
        lamb_[l] = [lamb(data_all[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        cens_[l] = [g_censur(data_all[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        Q[l] = make_S(lamb_[l], TSIZE[l])
        S_censure[l] = make_S(cens_[l], TSIZE[l])

    for l in KBINARY:
        Q[l] = outcome_model(k=l, a=a, data_all=data_all, outcome_algo=outcome_algo, binary=binary)

    pi_hat = [propensity_model(k=k, data_all=data_all,
                               propensity_algo=propensity_algo, RCT=RCT)
              for k in range(K_0, K)]

    miss_m_1 = [missing_model_m(k=k, a=1, data_all=data_all,
                                missing_algo=missing_algo)
                for k in range(K_0, K)]

    miss_m_0 = [missing_model_m(k=k, a=0, data_all=data_all,
                                missing_algo=missing_algo)
                for k in range(K_0, K)]

    for p in range(K_0, K):

        df_p = data_all[p]
        X = get_X(df_p)
        XM = get_X(df_p, features=FEATURES_XM)
        M = df_p["M"].to_numpy()
        A = df_p["A"].to_numpy()
        R = df_p["R"].to_numpy()

        for k in range(K_0, K):
            Q_hat = Q[k]
            pi_p = pi_hat[p - 1]

            mask1 = (A == 1) & (R == 0)
            mask0 = (A == 0) & (R == 0)

            X0, M0, XM0 = X[mask0], M[mask0], XM[mask0]
            X1, M1, XM1 = X[mask1], M[mask1], XM[mask1]

            num1 = Q_hat(XM1) * (
                    p_hat(X1, k=j) /
                    (p_hat(X1, k=p) * pi_p(X1, 1) * miss_m_1[p - 1](X1))
            )

            num0 = Q_hat(XM0) * (
                    p_hat(X0, k=j) /
                    (p_hat(X0, k=p) * pi_p(X0, 0) * miss_m_0[p - 1](X0))
            )

            res.append((num1.sum() - num0.sum()) / nj)

    return res


# =========================================================
# G-FORMULA
# =========================================================


def Gformula(j, K, a, data_all, K_0=1, outcome_algo="logistic_reg",
             b_algo="linear_reg", pt_algo="logistic_reg", RCT=False, binary=False):
    data_all = create_missing_ind_all(data_all)
    res = []

    Xj = get_X(data_all[j])
    XMj = get_X(data_all[j], features=FEATURES_XM)
    Mj = data_all[j]["M"].to_numpy()

    Xj = get_X(data_all[j])
    cens_ = dict({})
    lamb_ = dict({})
    Q = dict({})
    S_censure = dict({})
    for l in KSURVIVAL:
        lamb_[l] = [lamb(data_all[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        cens_[l] = [g_censur(data_all[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        Q[l] = make_S(lamb_[l], TSIZE[l])
        S_censure[l] = make_S(cens_[l], TSIZE[l])

    for l in KBINARY:
        Q[l] = outcome_model(k=l, a=a, data_all=data_all, outcome_algo=outcome_algo, binary=binary)

    res = [None] * ((K - K_0) * (K - K_0))
    for p in range(K_0, K):
        for k in range(K_0, K):
            if k in KSURVIVAL:
                b_hat_1 = b_model(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo, out_model=Q[k])
                b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo, out_model=Q[k])
            else:
                if outcome_algo == "logistic_reg":
                    b_hat_1 = b_model_binary(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                             outcome_algo=outcome_algo)
                    b_hat_0 = b_model_binary(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                             outcome_algo=outcome_algo)
                else:
                    b_hat_1 = b_model(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                      outcome_algo=outcome_algo, binary=binary, out_model=Q[k])
                    b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                      outcome_algo=outcome_algo, binary=binary, out_model=Q[k])

            plugin = np.mean(b_hat_1(Xj) - b_hat_0(Xj))
            res[(k - 1) + (p - 1) * (K - K_0)] = plugin
    return res


def bootstrap_para(j, K, a, data_all, K_0=1,
                   outcome_algo="logistic_reg",
                   b_algo="linear_reg",
                   population_algo="logistic_reg",
                   tau_algo="logistic_reg",
                   propensity_algo="logistic_reg",
                   rho_algo="logistic_reg", binary=True,
                   missing_algo=None, RCT=False, n=1000):
    g = []
    ipw = []
    ipw_2 = []
    for i in range(200):
        data_complete = pd.concat([data.assign(population=i) for i, data in enumerate(data_all)], axis=0)
        d = data_complete.sample(n=n, replace=True, random_state=i)
        d_all = [d[d["population"] == i] for i in range(K)]
        g.append(
            Gformula(j=j, K=K, a=a, K_0=K_0, data_all=d_all, b_algo=b_algo, outcome_algo=outcome_algo, binary=binary))
        ipw.append(IPW_survival(j=j, K=K, a=a, K_0=K_0, data_all=d_all, population_algo=population_algo,
                                propensity_algo=propensity_algo, rho_algo=rho_algo, missing_algo=missing_algo,
                                tau_algo=tau_algo, RCT=RCT))
        ipw_2.append(IPW_2(j=j, K=K, a=a, K_0=K_0, data_all=d_all, population_algo=population_algo,
                           propensity_algo=propensity_algo, outcome_algo=outcome_algo, missing_algo=missing_algo,
                           RCT=RCT, binary=binary))

    cov_g = np.cov(np.array(g).T)

    cov_ipw = np.cov(np.array(ipw).T)

    cov_ipw_2 = np.cov(np.array(ipw_2).T)

    # return cov_g, cov_ipw, cov_ipw_2
    return cov_g, cov_ipw, cov_ipw_2


# =========================================================
# MAIN FUNCTION
# =========================================================


def all_methods_binary(
        j, K, a, data_all, K_0=1,
        outcome_algo="logistic_reg",
        b_algo="linear_reg",
        population_algo="logistic_reg",
        propensity_algo="logistic_reg",
        rho_algo="logistic_reg",
        tau_algo="logistic_reg",
        pt_algo="logistic_reg",
        binary=True,
        missing_algo=None,
        para=False, tmle=False, RCT=False,
        crossfit_folds=2, crossfit_seed=42, _data_fit=None, _return_phi=False):
    # Cross-fitting de tous les modèles de nuisance (y compris survie).
    if crossfit_folds > 1 and _data_fit is None:
        return _all_methods_binary_crossfit(
            j=j, K=K, a=a, data_all=data_all, K_0=K_0,
            outcome_algo=outcome_algo, b_algo=b_algo,
            population_algo=population_algo, propensity_algo=propensity_algo,
            rho_algo=rho_algo, tau_algo=tau_algo, pt_algo=pt_algo,
            binary=binary, missing_algo=missing_algo, para=para,
            tmle=tmle, RCT=RCT, crossfit_folds=crossfit_folds,
            crossfit_seed=crossfit_seed
        )
    data_all = create_missing_ind_all(data_all)
    data_fit = data_all if _data_fit is None else _data_fit
    data_complete = pd.concat([df.assign(population=i) for i, df in enumerate(data_all)],axis=0)

    n = len(data_complete)
    A_full = data_complete['A']
    R_full = data_complete['R']
    pop_full = data_complete['population']
    R_star_full = data_complete['R_star']

    nj = len(data_all[j])

    # ---------------- outputs ----------------
    res_ipw, res_ipw_2, res_os, res_plugin, res_tmle = [], [], [], [], []

    phi_os = np.zeros((n, (K - K_0) ** 2))
    phi_tmle_ = np.zeros((n, (K - K_0) ** 2))

    # ---------------- arrays ----------------
    X = [get_X(df) for df in data_all]
    XM = [get_X(df, features=FEATURES_XM) for df in data_all]
    A = [df["A"].to_numpy() for df in data_all]
    # Y = [df["Y"].to_numpy() for df in data_all]
    # T = [df["T_tilde"].to_numpy() for df in data_all]
    # D = [df["delta"].to_numpy() for df in data_all]

    R = [df["R"].to_numpy() for df in data_all]
    R_star = [df["R_star"].to_numpy() for df in data_all]
    M = [df["M"].to_numpy() for df in data_all]
    pop = [df["population"].to_numpy() for df in [df.assign(population=i) for i, df in enumerate(data_all)]]

    X_j = X[j]

    # ---------------- models ----------------
    tau_hat = tau_model(data_fit, tau_algo)
    p_hat = population_model(data_fit, population_algo)

    cens_ = dict({})
    lamb_ = dict({})
    Q = dict({})
    S_censure = dict({})

    for l in KSURVIVAL:
        lamb_[l] = [lamb(data_fit[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        cens_[l] = [g_censur(data_fit[l], a=a, t=t, pt_algo=pt_algo) for t in range(1, TSIZE[l] + 1)]
        Q[l] = make_S(lamb_[l], TSIZE[l])
        S_censure[l] = make_S(cens_[l], TSIZE[l])

    for l in KBINARY:
        Q[l] = outcome_model(k=l, a=a, data_all=data_fit, outcome_algo=outcome_algo, binary=binary)

    lamb_new_ = copy.deepcopy(lamb_)

    rho_hat = [rho_model(k=k, data_all=data_fit, rho_algo=rho_algo)
               for k in range(K_0, K)]

    pi_hat = [propensity_model(k=k, data_all=data_fit,
                               propensity_algo=propensity_algo, RCT=RCT)
              for k in range(K_0, K)]

    miss_y = [missing_model_y(a=a, k=k, data_all=data_fit, missing_algo=missing_algo)
              for k in range(K_0, K)]

    miss_m_1 = [missing_model_m(a=1, k=k, data_all=data_fit, missing_algo=missing_algo)
                for k in range(K_0, K)]

    miss_m_0 = [missing_model_m(a=0, k=k, data_all=data_fit, missing_algo=missing_algo)
                for k in range(K_0, K)]

    # =========================================================
    # LOOP OVER POPULATIONS
    # =========================================================
    for p in range(K_0, K):
        X_p = X[p]
        XM_p = XM[p]
        M_p = M[p]
        A_p = A[p]
        R_p = R[p]
        mask_pop_p = (R_p == 0)
        mask_p_A1 = mask_pop_p & (A_p == 1)
        mask_p_A0 = mask_pop_p & (A_p == 0)

        XM_p_A0 = XM_p[mask_p_A0]
        XM_p_A1 = XM_p[mask_p_A1]
        X_p_A0 = X_p[mask_p_A0]
        X_p_A1 = X_p[mask_p_A1]

        pi_p = pi_hat[p - 1]
        rho_p_hat = rho_hat[p - 1]

        miss_m_1_p = miss_m_1[p - 1]
        miss_m_0_p = miss_m_0[p - 1]

        num_p = p_hat(X_p, k=j)
        den_p = p_hat(X_p, k=p)

        w_A1 = num_p[mask_p_A1] / (
                den_p[mask_p_A1] * pi_p(X_p_A1, 1) * miss_m_1_p(X_p_A1)
        )

        w_A0 = num_p[mask_p_A0] / (
                den_p[mask_p_A0] * pi_p(X_p_A0, 0) * miss_m_0_p(X_p_A0)
        )

        for k in range(K_0, K):
            print(k)
            Q_hat = Q[k]
            rho_k_hat = rho_hat[k - 1]
            A_k = A[k]
            R_star_k = R_star[k]
            R_k = R[k]
            mask_k = (A_k == a) & (R_k == 0) & (R_star_k == 0)

            X_k = X[k][mask_k]
            XM_k = XM[k][mask_k]
            if k in KBINARY:
                Y_k = data_all[k]['Y'].to_numpy()[mask_k]
            else:
                T_k = data_all[k]['T_tilde'].to_numpy()[mask_k]
                D_k = data_all[k]['delta'].to_numpy()[mask_k]
            M_k = M[k][mask_k]

            # ---------------- plugin ----------------
            if outcome_algo == "logistic_reg":
                b_hat_1 = b_model_binary(p=p, k=k, a=a, astar=1, data_all=data_fit, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model=Q_hat)
                b_hat_0 = b_model_binary(p=p, k=k, a=a, astar=0, data_all=data_fit, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model=Q_hat)
            else:
                b_hat_1 = b_model(p=p, k=k, a=a, astar=1, data_all=data_fit, b_algo=b_algo,
                                  outcome_algo=outcome_algo, out_model=Q_hat, binary=binary)
                b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_fit, b_algo=b_algo,
                                  outcome_algo=outcome_algo, out_model=Q_hat, binary=binary)

            res_plugin.append(np.mean(b_hat_1(X_j) - b_hat_0(X_j)))

            # ---------------- IPW / OS ----------------
            q_k = Q_hat(XM_k)

            q_A1 = Q_hat(XM_p_A1).ravel()
            q_A0 = Q_hat(XM_p_A0).ravel()

            diff_A1 = q_A1 - b_hat_1(X_p_A1).ravel()
            diff_A0 = q_A0 - b_hat_0(X_p_A0).ravel()

            res_os_2 = np.sum(w_A1 * diff_A1) - np.sum(w_A0 * diff_A0)
            res_ipw_2_ = np.sum(w_A1 * q_A1) - np.sum(w_A0 * q_A0)

            pj = p_hat(X_k, k=j)
            pp = p_hat(X_k, k=p)
            tau_p = tau_hat(XM_k, k=p)
            tau_k = tau_hat(XM_k, k=k)
            rho_k = rho_k_hat(XM_k, a=a)
            miss_y_k = miss_y[k - 1]
            rho_miss_m_0_p = miss_m_0_p(X_k)
            rho_miss_m_1_p = miss_m_1_p(X_k)
            rho_miss_y_k = miss_y_k(XM_k)

            num1 = rho_p_hat(XM_k, a=1) * tau_p * pj
            den1 = rho_k * tau_k * pi_p(X_k, a=1) * pp * rho_miss_y_k * rho_miss_m_1_p
            num0 = rho_p_hat(XM_k, a=0) * tau_p * pj
            den0 = rho_k * tau_k * pi_p(X_k, a=0) * pp * rho_miss_y_k * rho_miss_m_0_p

            w1 = num1 / den1
            w0 = num0 / den0

            if k in KBINARY:
                res_os_1 = np.sum(w1 * (Y_k - q_k) - w0 * (Y_k - q_k))
                res_ipw_ = np.sum((w1 - w0) * Y_k)
            else:
                # lam = lamb_[k]
                # g = cens_[k]

                def future(t, lam, xm, x=None):
                    xm = np.atleast_1d(xm)
                    f = np.ones(len(xm))
                    for time in range(t + 1, TSIZE[k] + 1):
                        f = f * (1 - lam[time - 1](xm, x))
                    return f

                def past(t, g, xm):
                    xm = np.atleast_1d(xm)
                    f = np.ones(len(xm))
                    for time in range(1, t):
                        f = f * (1 - g[time - 1](xm))
                    return f

                weigt = np.zeros(len(X_k))
                for t in range(1, TSIZE[k] + 1):
                    G = future(t, lam=lamb_[k], xm=XM_k) / past(t, cens_[k], xm=XM_k)
                    I_l = (T_k == t)
                    I_geq = (T_k >= t)
                    weigt += I_geq * G * (I_l * D_k - lamb_[k][t - 1](XM_k))

                phi_k = weigt * (w0 - w1)
                res = np.sum(phi_k)
                res_os_1 = np.sum(weigt * (w0 - w1))
                res_ipw_ = np.sum(((w1 - w0) / S_censure[k](XM_k)) * (T_k > TSIZE[k]))

            plugin_j = np.mean(b_hat_1(X_j) - b_hat_0(X_j))

            phi_j = b_hat_1(X_j).ravel() - b_hat_0(X_j).ravel() - plugin_j

            # ---------- Combine phi_os ----------
            phi_os_idx = (k - 1) + (p - 1) * (K - K_0)

            w_A1 = w_A1.ravel()
            diff_A1 = diff_A1.ravel()
            w_A0 = w_A0.ravel()
            diff_A0 = diff_A0.ravel()
            # create full phi array
            phi_full = np.zeros(n)

            pop_p_A0 = (A_full == 0) & (R_full == 0) & (pop_full == p)
            pop_p_A1 = (A_full == 1) & (R_full == 0) & (pop_full == p)
            pop_k_a = (A_full == a) & (R_full == 0) & (R_star_full == 0) & (pop_full == k)
            pop_j = (pop_full == j)

            phi_full[pop_p_A1] += w_A1 * diff_A1
            phi_full[pop_p_A0] -= w_A0 * diff_A0

            if k in KBINARY:
                phi_full[pop_k_a] += w1 * (Y_k - q_k) - w0 * (Y_k - q_k)
            else:
                phi_full[pop_k_a] += phi_k

            phi_full[pop_j] += phi_j
            phi_os[:, phi_os_idx] = phi_full * (n / nj)

            # Append results
            res_os.append(plugin_j + res_os_1 / nj + res_os_2 / nj)
            res_ipw.append(res_ipw_ / nj)
            res_ipw_2.append(res_ipw_2_ / nj)

            if tmle == True:
                if k in KBINARY:
                    H = w1 - w0

                    def score_alpha(alpha):
                        if binary:
                            Q_star = expit(logit(q_k) + alpha * H)
                        else:
                            Q_star = q_k + alpha * H
                        return np.sum((Y_k - Q_star) * H)

                    # print(np.mean(logit(q_k)), np.min(logit(q_k)), np.max(logit(q_k)))

                    bracket = find_bracket(score_alpha, start=-10, end=10, step=1)
                    res = root_scalar(score_alpha, bracket=bracket, method='brentq')
                    alpha_mle = res.root

                    def Q1_hat(xm, x, p=p, k=k, j=j, a=a, alpha_mle=alpha_mle):

                        xm = np.atleast_1d(xm)
                        rho_p1 = np.atleast_1d(rho_p_hat(xm, 1))
                        rho_p0 = np.atleast_1d(rho_p_hat(xm, 0))
                        rho_k = np.atleast_1d(rho_k_hat(xm, a))

                        tau_p = np.atleast_1d(tau_hat(xm, k=p))
                        tau_k = np.atleast_1d(tau_hat(xm, k=k))

                        p_j = np.atleast_1d(p_hat(x, k=j))
                        p_p = np.atleast_1d(p_hat(x, k=p))

                        pi_p1 = np.atleast_1d(pi_p(x, a=1))
                        pi_p0 = np.atleast_1d(pi_p(x, a=0))

                        rho_miss_m_0_p = np.atleast_1d(miss_m_0_p(x))
                        rho_miss_m_1_p = np.atleast_1d(miss_m_1_p(x))
                        rho_miss_y_k = np.atleast_1d(miss_y_k(xm))

                        # ==============================
                        # CLIP probabilités
                        # ==============================
                        rho_p1 = np.clip(rho_p1, EPSILON, 1 - EPSILON)
                        rho_p0 = np.clip(rho_p0, EPSILON, 1 - EPSILON)
                        rho_k = np.clip(rho_k, EPSILON, 1 - EPSILON)

                        tau_p = np.clip(tau_p, EPSILON, 1 - EPSILON)
                        tau_k = np.clip(tau_k, EPSILON, 1 - EPSILON)

                        p_j = np.clip(p_j, EPSILON, 1 - EPSILON)
                        p_p = np.clip(p_p, EPSILON, 1 - EPSILON)

                        pi_p1 = np.clip(pi_p1, EPSILON, 1 - EPSILON)
                        pi_p0 = np.clip(pi_p0, EPSILON, 1 - EPSILON)

                        rho_miss_m_0_p = np.clip(rho_miss_m_0_p, EPSILON, 1 - EPSILON)
                        rho_miss_m_1_p = np.clip(rho_miss_m_1_p, EPSILON, 1 - EPSILON)
                        rho_miss_y_k = np.clip(rho_miss_y_k, EPSILON, 1 - EPSILON)

                        numerator_1 = rho_p1 * tau_p * p_j
                        numerator_0 = rho_p0 * tau_p * p_j

                        denominator_1 = (
                                rho_k * tau_k * pi_p1 * p_p *
                                rho_miss_y_k * rho_miss_m_1_p
                        )

                        denominator_0 = (
                                rho_k * tau_k * pi_p0 * p_p *
                                rho_miss_y_k * rho_miss_m_0_p
                        )

                        denominator_1 = np.clip(denominator_1, EPSILON, None)
                        denominator_0 = np.clip(denominator_0, EPSILON, None)

                        delta_term = (
                                numerator_1 / denominator_1
                                - numerator_0 / denominator_0
                        )

                        delta_term = np.clip(delta_term, -100, 100)

                        # ---------- Q_hat ----------
                        Q_vals = np.atleast_1d(Q_hat(xm).ravel())

                        # ---------- Fluctuation ----------
                        if binary:
                            Q_adj = expit(
                                logit(Q_vals) + alpha_mle * delta_term
                            )
                            Q_adj = np.clip(Q_adj, EPSILON, 1 - EPSILON)
                        else:
                            Q_adj = Q_vals + alpha_mle * delta_term

                        return Q_adj.ravel()

                    q1 = Q1_hat(XM_k, X_k).ravel()
                    phi_k = w1 * (Y_k - q1) - w0 * (Y_k - q1)
                else:
                    lamb_new_[k] = copy.deepcopy(lamb_[k])
                    alpha_mle = np.zeros(TSIZE[k])

                    def lam1_hat(lam_old, lam_new, g, t, alpha_mle, p=p, k=k, j=j, a=a):
                        def new_lam(xm, x):
                            xm = np.atleast_1d(xm)
                            x = np.atleast_1d(x)
                            rho_p1 = np.atleast_1d(rho_p_hat(xm, 1))
                            rho_p0 = np.atleast_1d(rho_p_hat(xm, 0))
                            rho_k = np.atleast_1d(rho_k_hat(xm, a))

                            tau_p = np.atleast_1d(tau_hat(xm, k=p))
                            tau_k = np.atleast_1d(tau_hat(xm, k=k))

                            p_j = np.atleast_1d(p_hat(x, k=j))
                            p_p = np.atleast_1d(p_hat(x, k=p))

                            pi_p1 = np.atleast_1d(pi_p(x, a=1))
                            pi_p0 = np.atleast_1d(pi_p(x, a=0))

                            rho_miss_m_0_p = np.atleast_1d(miss_m_0_p(x))
                            rho_miss_m_1_p = np.atleast_1d(miss_m_1_p(x))
                            rho_miss_y_k = np.atleast_1d(miss_y_k(xm))
                            rho_p1 = np.clip(rho_p1, EPSILON, 1 - EPSILON)
                            rho_p0 = np.clip(rho_p0, EPSILON, 1 - EPSILON)
                            rho_k = np.clip(rho_k, EPSILON, 1 - EPSILON)
                            tau_p = np.clip(tau_p, EPSILON, 1 - EPSILON)
                            tau_k = np.clip(tau_k, EPSILON, 1 - EPSILON)
                            p_j = np.clip(p_j, EPSILON, 1 - EPSILON)
                            p_p = np.clip(p_p, EPSILON, 1 - EPSILON)
                            pi_p1 = np.clip(pi_p1, EPSILON, 1 - EPSILON)
                            pi_p0 = np.clip(pi_p0, EPSILON, 1 - EPSILON)

                            rho_miss_m_0_p = np.clip(rho_miss_m_0_p, EPSILON, 1 - EPSILON)
                            rho_miss_m_1_p = np.clip(rho_miss_m_1_p, EPSILON, 1 - EPSILON)
                            rho_miss_y_k = np.clip(rho_miss_y_k, EPSILON, 1 - EPSILON)
                            numerator_1 = rho_p1 * tau_p * p_j
                            numerator_0 = rho_p0 * tau_p * p_j

                            denominator_1 = (
                                    rho_k * tau_k * pi_p1 * p_p *
                                    rho_miss_y_k * rho_miss_m_1_p
                            )

                            denominator_0 = (
                                    rho_k * tau_k * pi_p0 * p_p *
                                    rho_miss_y_k * rho_miss_m_0_p
                            )

                            denominator_1 = np.clip(denominator_1, EPSILON, None)
                            denominator_0 = np.clip(denominator_0, EPSILON, None)

                            g_w = future(t, lam=lam_new[k], xm=xm, x=x) / past(t, g=g, xm=xm)

                            delta_term = (
                                                 numerator_0 / denominator_0
                                                 - numerator_1 / denominator_1
                                         ) * g_w
                            lam_vals = np.atleast_1d(lam_old[k][t - 1](xm).ravel())
                            lam_adj = expit(
                                logit(lam_vals) + alpha_mle * delta_term)
                            return lam_adj

                        return new_lam

                    H = w0 - w1
                    for t in range(TSIZE[k], 0, -1):
                        G = future(t, lam=lamb_new_[k], xm=XM_k, x=X_k) / past(t, cens_[k], xm=XM_k)
                        I_l = (T_k == t)
                        I_geq = (T_k >= t)
                        weight = I_geq * G * H

                        def score_alpha(alpha):
                            Q_star = expit(
                                logit(lamb_[k][t - 1](XM_k)) + alpha * weight)  # α multiplié par le vecteur H
                            return np.sum((I_l * D_k - Q_star) * weight)

                        if score_alpha(0) < 1e-3:
                            alpha_mle[t - 1] = 0
                        else:
                            bracket = find_bracket(score_alpha, start=-10, end=10, step=1)
                            res = root_scalar(score_alpha, bracket=bracket, method='brentq')
                            alpha_mle[t - 1] = res.root
                        lamb_new_[k][t - 1] = lam1_hat(lam_old=lamb_, lam_new=lamb_new_, g=cens_[k], t=t,
                                                       alpha_mle=alpha_mle[t - 1], p=p, k=k, j=j, a=a)
                        # print(score_alpha(0))

                    Q1_hat = make_S(lamb_i=lamb_new_[k], tsize=TSIZE[k])
                    q1 = Q1_hat(XM_k, X_k).ravel()
                    # print(Q1_hat(XM_k, X_k).ravel() - Q[k](XM_k))

                    weigt_tmle = np.zeros(len(X_k))
                    for t in range(1, TSIZE[k] + 1):
                        G = future(t, lam=lamb_new_[k], xm=XM_k, x=X_k) / past(t, cens_[k], xm=XM_k)
                        I_l = (T_k == t)
                        I_geq = (T_k >= t)
                        weigt_tmle += I_geq * G * (I_l * D_k - lamb_new_[k][t - 1](XM_k, X_k))
                    phi_k = weigt_tmle * (w0 - w1)

                def b1(p, data_all, astar, b_algo="linear_reg"):
                    df_sub = data_all[p][(data_all[p]["A"] == astar) & (data_all[p]["R"] == 0)]
                    X_sub = get_X(df_sub)
                    XM_sub = get_X(df_sub, features=FEATURES_XM)

                    Q_vals = Q1_hat(XM_sub, X_sub).ravel()
                    X_train = X_sub

                    if binary:
                        if b_algo == "linear_reg":
                            Q_logit = logit(np.clip(Q_vals, EPSILON, 1 - EPSILON))

                            model = get_model(b_algo)
                            model.fit(X_train, Q_logit.ravel())

                            def f(X):
                                pred = model.predict(X)
                                return expit(pred) if pred.size > 1 else expit(pred[0])

                            return f
                        else:
                            model = get_model(b_algo)
                            model.fit(X_train, Q_vals.ravel())

                            def f(X):
                                pred = model.predict(X)
                                return expit(pred) if pred.size > 1 else expit(pred[0])

                            return f
                    else:
                        model = get_model(b_algo)
                        model.fit(X_train, Q_vals.ravel())

                        def f(X):
                            pred = model.predict(X)
                            return pred

                        return f

                b1_hat_1 = b1(p=p, astar=1, data_all=data_fit, b_algo=b_algo)
                b1_hat_0 = b1(p=p, astar=0, data_all=data_fit, b_algo=b_algo)

                ### b astar=1
                num = p_hat(X_p_A1, k=j)
                den = p_hat(X_p_A1, k=p) * pi_p(X_p_A1, a=1) * miss_m_1_p(X_p_A1)

                w = num / den
                q1_mask = Q1_hat(XM_p_A1, X_p_A1).ravel()
                b1_mask = b1_hat_1(X_p_A1).ravel()

                h2square_1 = np.sum(w ** 2)

                ### b astar=0

                num_0 = p_hat(X_p_A0, k=j)
                den_0 = p_hat(X_p_A0, k=p) * pi_p(X_p_A0, a=0) * miss_m_0_p(X_p_A0)

                w_0 = num_0 / den_0
                q1_mask_0 = Q1_hat(XM_p_A0, X_p_A0).ravel()
                b0_mask_0 = b1_hat_0(X_p_A0).ravel()
                h2square_0 = np.sum(w_0 ** 2)

                if outcome_algo == "logistic_reg":
                    res_2stps = np.sum(w_0 * (logit(q1_mask_0) - logit(b0_mask_0)))
                    delta_mle_0 = res_2stps / h2square_0
                    res_2stps = np.sum(w * (logit(q1_mask) - logit(b1_mask)))
                    delta_mle_1 = res_2stps / h2square_1

                    def b2_hat_1(x):
                        # pop = np.full_like(c, pop)
                        # astate = np.full_like(c, astate)

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=1) * miss_m_1_p(x)

                        out = b1_hat_1(x).ravel()

                        # mask = (pop == p) & (astate == 1)

                        out = expit(logit(out.clip(EPSILON, 1 - EPSILON)) + delta_mle_1 * (numerator / denominator))
                        # if np.any(mask):
                        #    out[mask] = expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_1 * (numerator[mask] / denominator[mask]))
                        return out

                    def b2_hat_0(x):

                        # pop = np.full_like(c, pop)
                        # astate = np.full_like(c, astate)

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=0) * miss_m_0_p(x)

                        out = b1_hat_0(x).ravel()

                        # mask = (pop == p) & (astate == 0)  # maintenant mask est de la bonne longueur
                        # if np.any(mask):
                        #    #print(out[mask] - expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_0 * (numerator[mask] / denominator[mask])))
                        #    out[mask] = expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_0 * (numerator[mask] / denominator[mask]))

                        out = expit(logit(out.clip(EPSILON, 1 - EPSILON)) + delta_mle_0 * (numerator / denominator))

                        return out

                else:
                    res_2stps = np.sum(w_0 * ((q1_mask_0) - (b0_mask_0)))
                    delta_mle_0 = res_2stps / h2square_0

                    res_2stps = np.sum(w * ((q1_mask) - (b1_mask)))
                    delta_mle_1 = res_2stps / h2square_1

                    def b2_hat_1(x):
                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=1) * miss_m_1_p(x)

                        out = b1_hat_1(x).ravel()

                        out = out + delta_mle_1 * (numerator / denominator)
                        return out

                    def b2_hat_0(x):

                        # pop = np.full_like(c, pop)
                        # astate = np.full_like(c, astate)

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=0) * miss_m_0_p(x)

                        out = b1_hat_0(x).ravel()

                        # mask = (pop == p) & (astate == 0)  # maintenant mask est de la bonne longueur
                        # if np.any(mask):
                        #    #print(out[mask] - expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_0 * (numerator[mask] / denominator[mask])))
                        #    out[mask] = expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_0 * (numerator[mask] / denominator[mask]))

                        out = out + delta_mle_0 * (numerator / denominator)

                        return out

                res_tmle_kp = np.mean(b2_hat_1(X_j).ravel() - b2_hat_0(X_j).ravel())
                # print(f"alpha_mle = {alpha_mle}")
                # print(f"Q original  : mean={Q[k](XM_k).mean():.6f}")
                # print(f"Q1_hat      : mean={Q1_hat(XM_k, X_k).mean():.6f}")
                # print(f"diff Q1-Q0  : mean={np.mean(Q1_hat(XM_k, X_k) - Q[k](XM_k)):.6f}")
                # print(f"res_tmle_kp : {res_tmle_kp:.6f}")
                # print(f"plugin_j    : {plugin_j:.6f}")
                # print(f"b1_hat_1 mean : {b1_hat_1(X_j).mean():.6f}")
                # print(f"b2_hat_1 mean : {b2_hat_1(X_j).mean():.6f}")
                # print(f"diff b2-b1    : {np.mean(b2_hat_1(X_j) - b1_hat_1(X_j)):.6f}")
                res_tmle.append(res_tmle_kp)

                phi_p_A1 = w_A1 * (
                        Q1_hat(XM_p_A1, X_p_A1).ravel() - b2_hat_1(X_p_A1).ravel())
                phi_p_A0 = w_A0 * (
                        Q1_hat(XM_p_A0, X_p_A0).ravel() - b2_hat_0(X_p_A0).ravel())

                phi_j = b2_hat_1(X_j).ravel() - b2_hat_0(X_j).ravel() - res_tmle_kp

                # ---------- combine ----------
                phi_full = np.zeros(n)

                phi_full[pop_p_A1] += phi_p_A1
                phi_full[pop_p_A0] += phi_p_A0
                phi_full[pop_k_a] += phi_k
                phi_full[pop_j] += phi_j
                phi_tmle_[:, phi_os_idx] = phi_full * (n / nj)

    cov_os = np.cov(phi_os.T, bias=True)

    # Contributions individuelles nécessaires pour recoller les folds.
    if _return_phi:
        return (
            {"os": res_os, "ipw": res_ipw, "ipw_2": res_ipw_2,
             "plugin": res_plugin, "tmle": res_tmle if tmle else None},
            phi_os, phi_tmle_
        )

    if para:
        cov_g, cov_ipw, cov_ipw_2 = bootstrap_para(
            j=j, K=K, a=a, data_all=data_all,
            outcome_algo=outcome_algo,
            b_algo=b_algo,
            tau_algo=tau_algo,
            population_algo=population_algo,
            propensity_algo=propensity_algo,
            rho_algo=rho_algo,
            missing_algo=missing_algo, binary=binary,
            n=n, RCT=RCT,
        )
        return (
            {
                "os": res_os,
                "ipw": res_ipw,
                "ipw_2": res_ipw_2,
                "plugin": res_plugin,
                "tmle": res_tmle if tmle else None
            },
            {
                "var_plugin": cov_g,
                "var_ipw": cov_ipw,
                "var_ipw_2": cov_ipw_2,
                "var_os": cov_os,
                "var_tmle": np.cov(phi_tmle_.T, bias=True) if tmle else None
            }
        )

    return (
        {
            "os": res_os,
            "ipw": res_ipw,
            "ipw_2": res_ipw_2,
            "plugin": res_plugin,
            "tmle": res_tmle if tmle else None
        },
        {
            "var_plugin": np.nan,
            "var_ipw": np.nan,
            "var_ipw_2": np.nan,
            "var_os": cov_os,
            "var_tmle": np.cov(phi_tmle_.T, bias=True) if tmle else None
        }
    )


# =========================================================
# CROSS-FITTING (K folds) - all_methods_binary
# =========================================================

def _all_methods_binary_crossfit(
        j, K, a, data_all, K_0, outcome_algo, b_algo,
        population_algo, propensity_algo, rho_algo, tau_algo, pt_algo,
        binary, missing_algo, para, tmle, RCT, crossfit_folds, crossfit_seed
):
    if not isinstance(crossfit_folds, int) or crossfit_folds < 2:
        raise ValueError("crossfit_folds doit être un entier >= 2 (ou 1 sans cross-fitting).")

    # Construire une fois les indicateurs de missingness sur les données complètes.
    data_all = create_missing_ind_all(data_all)
    sizes = [len(df) for df in data_all]
    N = sum(sizes)


    rng = np.random.default_rng(crossfit_seed)

    fold_id_global = np.empty(N, dtype=int)
    fold_id_global[rng.permutation(N)] = (
            np.arange(N) % crossfit_folds
    )
    offsets = np.r_[0, np.cumsum(sizes)]
    n, nj = int(offsets[-1]), sizes[j]
    # Récupérer les identifiants de fold de chaque population.
    folds = [
        fold_id_global[offsets[i]:offsets[i + 1]]
        for i in range(len(sizes))
    ]





    d = (K - K_0) ** 2
    res_cf = {key: np.zeros(d) for key in ("os", "ipw", "ipw_2", "plugin", "tmle")}
    phi_os_cf = np.zeros((n, d))
    phi_tmle_cf = np.zeros((n, d)) if tmle else None

    model_kwargs = dict(
        K_0=K_0, outcome_algo=outcome_algo, b_algo=b_algo,
        population_algo=population_algo, propensity_algo=propensity_algo,
        rho_algo=rho_algo, tau_algo=tau_algo, pt_algo=pt_algo,
        binary=binary, missing_algo=missing_algo, tmle=tmle, RCT=RCT
    )

    for fold in range(crossfit_folds):
        # Indiquer les individus appartenant au fold courant.
        valid = [fold_ids == fold for fold_ids in folds]

        # Données utilisées pour entraîner les modèles.
        data_fit = [
            df.iloc[~mask].copy()
            for df, mask in zip(data_all, valid)
        ]

        # Données utilisées pour calculer les estimations.
        data_test = [
            df.iloc[mask].copy()
            for df, mask in zip(data_all, valid)
        ]


        estimates, phi_os_fold, phi_tmle_fold = all_methods_binary(
            j=j, K=K, a=a, data_all=data_test, **model_kwargs,
            para=False, crossfit_folds=1, _data_fit=data_fit, _return_phi=True
        )

        # Chaque estimateur du fold est normalisé par le nombre d'observations j.
        nj_fold = len(data_test[j])
        for key in res_cf:
            if key != "tmle" or tmle:
                res_cf[key] += (nj_fold / nj) * np.asarray(estimates[key])

        # La fonction d'influence finale doit être ramenée à n/n_j,
        # pas à n_fold/n_j_fold. On conserve l'ordre initial des observations.
        index = np.concatenate([
            np.arange(offsets[i], offsets[i + 1])[mask]
            for i, mask in enumerate(valid)
        ])
        n_fold = len(index)
        factor = (n / nj) / (n_fold / nj_fold)
        phi_os_cf[index, :] = phi_os_fold * factor
        if tmle:
            phi_tmle_cf[index, :] = phi_tmle_fold * factor

    cov_os = np.cov(phi_os_cf.T, bias=True)
    cov_tmle = np.cov(phi_tmle_cf.T, bias=True) if tmle else None
    if para:
        cov_g, cov_ipw, cov_ipw_2 = bootstrap_para(
            j=j, K=K, a=a, data_all=data_all, outcome_algo=outcome_algo,
            b_algo=b_algo, tau_algo=tau_algo, population_algo=population_algo,
            propensity_algo=propensity_algo, rho_algo=rho_algo,
            missing_algo=missing_algo, binary=binary, n=n, RCT=RCT
        )
    else:
        cov_g = cov_ipw = cov_ipw_2 = np.nan

    return (
        {key: res_cf[key].tolist() if key != "tmle" or tmle else None for key in res_cf},
        {"var_plugin": cov_g, "var_ipw": cov_ipw,
         "var_ipw_2": cov_ipw_2, "var_os": cov_os, "var_tmle": cov_tmle}
    )
