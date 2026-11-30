import pandas as pd
import numpy as np
from scipy.optimize import root_scalar
from src.tools import  get_X, expit, clip01, get_model
from scipy.special import logit

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from econml.grf import RegressionForest
from src.config import FEATURES, FEATURES_XM, EPSILON
from src.models import (
    outcome_model, rho_model, tau_model,
    population_model, propensity_model,
    find_bracket, b_model_binary, b_model,
    missing_model_m, missing_model_y
)

# =========================================================
# IPW
# =========================================================

def IPW(j, K, a, data_all,
        population_algo, rho_algo, propensity_algo,
        tau_algo, missing_algo):

    res = []

    tau_hat = tau_model(data_all=data_all, tau_algo=tau_algo)
    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    rho_hat = [rho_model(k=k, data_all=data_all, rho_algo=rho_algo) for k in range(1, K)]
    pi_hat = [propensity_model(k=k, data_all=data_all, propensity_algo=propensity_algo) for k in range(1, K)]

    miss_y = [missing_model_y(a=1, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(1, K)]
    miss_m_1 = [missing_model_m(a=1, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(1, K)]
    miss_m_0 = [missing_model_m(a=0, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(1, K)]

    X = [get_X(df) for df in data_all]
    XM = [get_X(df, features=FEATURES_XM) for df in data_all]
    M = [df["M"].to_numpy() for df in data_all]
    A = [df["A"].to_numpy() for df in data_all]
    R = [df["R"].to_numpy() for df in data_all]
    R_star = [df["R_star"].to_numpy() for df in data_all]
    Y = [df["Y"].to_numpy() for df in data_all]

    nj = len(data_all[j])

    for p in range(1, K):
        for k in range(1, K):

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

            num1 = rho_p_0 * tau_p * pj
            den1 = rho_k * tau_k * pi_p1 * missy * missm1*pp

            num0 = rho_p_1 * tau_p * pj
            den0 = rho_k * tau_k * pi_p0 * pp * missy * missm0 *pp

            val = ((num1 / den1) - (num0 / den0)) * Yk[mask]

            res.append(val.sum() / nj)

    return res

# =========================================================
# IPW 2
# =========================================================

def IPW_2(j, K, a, data_all,
          population_algo, propensity_algo,
          outcome_algo, missing_algo):

    res = []
    nj = len(data_all[j])

    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    Q = [outcome_model(k=k, a=a, data_all=data_all,
                       outcome_algo=outcome_algo, binary=True)
         for k in range(1, K)]

    pi_hat = [propensity_model(k=k, data_all=data_all,
                               propensity_algo=propensity_algo)
              for k in range(1, K)]

    miss_m_1 = [missing_model_m(k=k, a=1, data_all=data_all,
                                missing_algo=missing_algo)
                for k in range(1, K)]

    miss_m_0 = [missing_model_m(k=k, a=0, data_all=data_all,
                                missing_algo=missing_algo)
                for k in range(1, K)]

    for p in range(1, K):

        df_p = data_all[p]
        X = get_X(df_p)
        XM = get_X(df_p,features=FEATURES_XM)
        M = df_p["M"].to_numpy()
        A = df_p["A"].to_numpy()
        R = df_p["R"].to_numpy()

        for k in range(1, K):

            Q_hat = Q[k - 1]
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

def Gformula(j, K, a, data_all,
             outcome_algo, b_algo, binary):

    res = []

    Xj = get_X(data_all[j])
    XMj = get_X(data_all[j], features=FEATURES_XM)
    Mj = data_all[j]["M"].to_numpy()
    
    for p in range(1, K):
        for k in range(1, K):

            if outcome_algo == "logistic_reg":
                b_hat_1 = b_model_binary(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo)
                b_hat_0 = b_model_binary(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo)
            else:
                b_hat_1 = b_model(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo)
                b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo)

            res.append(np.mean(b_hat_1(Xj) - b_hat_0(Xj)))

    return res

def Gformula_survival(j, K, a, data_all,
             outcome_algo, b_algo, binary):
    res = []
    Xj = get_X(data_all[j])
    XMj = get_X(data_all[j], features=FEATURES_XM)
    Mj = data_all[j]["M"].to_numpy()
    
    for p in range(1, K):
        for k in range(1, K):
            if outcome_algo == "logistic_reg":
                b_hat_1 = b_model_binary(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo)
                b_hat_0 = b_model_binary(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo)
            else:
                b_hat_1 = b_model(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo)
                b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo)
            res.append(np.mean(b_hat_1(Xj) - b_hat_0(Xj)))
    return res


def bootstrap_para(j, K, a, data_all, outcome_algo, b_algo, population_algo,tau_algo , propensity_algo, rho_algo,missing_algo, n):
    g = []
    ipw = []
    ipw_2 = []
    for i in range(200):
        data_complete = pd.concat([data.assign(population=i) for i, data in enumerate(data_all)], axis=0)
        d = data_complete.sample(n=n, replace=True, random_state=i)
        d_all = [d[d["population"] == i] for i in range(K)]
        g.append(Gformula(j=j, K=K, a=a, data_all=d_all, b_algo=b_algo, outcome_algo=outcome_algo,
                          binary=False))
        ipw.append(IPW(j=j, K=K, a=a, data_all=d_all, population_algo=population_algo,
                       propensity_algo=propensity_algo, rho_algo=rho_algo, missing_algo=missing_algo,  tau_algo = tau_algo))
        ipw_2.append(IPW_2(j=j, K=K, a=a, data_all=d_all, population_algo=population_algo,
                           propensity_algo=propensity_algo,  outcome_algo=outcome_algo, missing_algo=missing_algo))

    cov_g = np.cov(np.array(g).T)
    cov_ipw = np.cov(np.array(ipw).T)
    cov_ipw_2 = np.cov(np.array(ipw_2).T)

    return cov_g, cov_ipw, cov_ipw_2


# =========================================================
# MAIN FUNCTION
# =========================================================



def all_methods_binary(
    j, K, a, data_all,
    outcome_algo, b_algo,
    population_algo, propensity_algo,
    rho_algo, tau_algo, missing_algo,
    para=False, tmle=False
):

    data_complete = pd.concat(
        [df.assign(population=i) for i, df in enumerate(data_all)],
        axis=0
    )

    n = len(data_complete)
    A_full = data_complete['A']
    R_full = data_complete['R']
    pop_full = data_complete['population']
    R_star_full = data_complete['R_star']

    nj = len(data_all[j])

    # ---------------- outputs ----------------
    res_ipw, res_ipw_2, res_os, res_plugin, res_tmle = [], [], [], [], []

    phi_os = np.zeros((n, (K - 1) ** 2))
    phi_tmle_ = np.zeros((n, (K - 1) ** 2))

    # ---------------- arrays ----------------
    X = [get_X(df) for df in data_all]
    XM = [get_X(df, features=FEATURES_XM) for df in data_all]
    A = [df["A"].to_numpy() for df in data_all]
    Y = [df["Y"].to_numpy() for df in data_all]
    R = [df["R"].to_numpy() for df in data_all]
    R_star = [df["R_star"].to_numpy() for df in data_all]
    M = [df["M"].to_numpy() for df in data_all]
    pop = [df["population"].to_numpy() for df in [df.assign(population=i) for i, df in enumerate(data_all)]]


    X_j = X[j]


    # ---------------- models ----------------
    tau_hat = tau_model(data_all, tau_algo)
    p_hat = population_model(data_all, population_algo)

    Q = [outcome_model(k=k, a=a, data_all=data_all,
                       outcome_algo=outcome_algo, binary=True)
         for k in range(1, K)]

    rho_hat = [rho_model(k=k, data_all=data_all, rho_algo=rho_algo)
               for k in range(1, K)]

    pi_hat = [propensity_model(k=k, data_all=data_all,
                               propensity_algo=propensity_algo)
              for k in range(1, K)]

    miss_y = [missing_model_y(a=a, k=k, data_all=data_all, missing_algo=missing_algo)
              for k in range(1, K)]

    miss_m_1 = [missing_model_m(a=1, k=k, data_all=data_all, missing_algo=missing_algo)
                for k in range(1, K)]

    miss_m_0 = [missing_model_m(a=0, k=k, data_all=data_all, missing_algo=missing_algo)
                for k in range(1, K)]


    # =========================================================
    # LOOP OVER POPULATIONS
    # =========================================================
    for p in range(1, K):
        X_p = X[p]
        XM_p = XM[p]
        M_p = M[p]
        A_p = A[p]
        R_p = R[p]
        mask_pop_p =  (R_p == 0)
        mask_p_A1 = mask_pop_p & (A_p == 1)
        mask_p_A0 = mask_pop_p & (A_p == 0)


        XM_p_A0 = XM_p[mask_p_A0]
        XM_p_A1 = XM_p[mask_p_A1]
        X_p_A0 = X_p[mask_p_A0]
        X_p_A1 = X_p[mask_p_A1]


        pi_p = pi_hat[p - 1]
        rho_p_hat = rho_hat[p - 1]

        miss_m_1_p = miss_m_1[p-1]
        miss_m_0_p = miss_m_0[p-1]

        num_p = p_hat(X_p, k=j)
        den_p = p_hat(X_p, k=p)

        w_A1 = num_p[mask_p_A1] / (
            den_p[mask_p_A1] * pi_p(X_p_A1, 1) * miss_m_1_p(X_p_A1)
        )

        w_A0 = num_p[mask_p_A0] / (
            den_p[mask_p_A0] * pi_p(X_p_A0, 0) *miss_m_0_p(X_p_A0)
        )


        for k in range(1, K):

            Q_hat = Q[k - 1]
            rho_k_hat =rho_hat[k-1]
            A_k = A[k]
            R_star_k = R_star[k] 
            R_k = R[k] 
            mask_k =  (A_k == a) & (R_k == 0) & (R_star_k== 0)
            
            X_k = X[k][mask_k]
            XM_k = XM[k][mask_k]
            Y_k = Y[k][mask_k]
            M_k = M[k][mask_k]
            
            # ---------------- plugin ----------------
            if outcome_algo == "logistic_reg":
                b_hat_1 = b_model_binary(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model=Q_hat)
                b_hat_0 = b_model_binary(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model=Q_hat)
            else:
                b_hat_1 = b_model(p=p, k=k, a=a, astar=1, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo, out_model=Q_hat)
                b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo, out_model=Q_hat)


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
            miss_y_k = miss_y[k-1]
            rho_miss_m_0_p = miss_m_0_p(X_k )
            rho_miss_m_1_p = miss_m_1_p(X_k)
            rho_miss_y_k =  miss_y_k(XM_k)

            num1 = rho_p_hat(XM_k, a=1) * tau_p * pj
            den1 = rho_k * tau_k * pi_p(X_k, a=1) * pp * rho_miss_y_k* rho_miss_m_1_p
            num0 = rho_p_hat(XM_k, a=0) * tau_p * pj
            den0 = rho_k * tau_k * pi_p(X_k, a=0) * pp * rho_miss_y_k* rho_miss_m_0_p

            w1 = num1 / den1
            w0 = num0 / den0

            res_os_1 = np.sum(w1 * (Y_k - q_k) - w0 * (Y_k - q_k))
            res_ipw_ = np.sum((w1 - w0) * Y_k)

            # ---------- population j ----------

            plugin_j = np.mean(b_hat_1(X_j) - b_hat_0(X_j))

            phi_j = b_hat_1(X_j).ravel() - b_hat_0(X_j).ravel() - plugin_j

            # ---------- Combine phi_os ----------
            phi_os_idx = (k - 1) + (p - 1) * (K - 1)

            w_A1 = w_A1.ravel()
            diff_A1 = diff_A1.ravel()
            w_A0 = w_A0.ravel()
            diff_A0 = diff_A0.ravel()
            # create full phi array
            phi_full = np.zeros(n)

            pop_p_A0 = (A_full ==0)&(R_full ==0)&(pop_full ==p)
            pop_p_A1 = (A_full ==1)&(R_full ==0)&(pop_full ==p)
            pop_k_a =  (A_full ==a)&(R_full ==0)&(R_star_full ==0)&(pop_full ==k)
            pop_j = (pop_full ==j)

            phi_full[pop_p_A1] += w_A1 * diff_A1
            phi_full[pop_p_A0] -= w_A0 * diff_A0
            phi_full[pop_k_a] += w1 * (Y_k - q_k) - w0 * (Y_k - q_k)
            phi_full[pop_j] += phi_j
            phi_os[:, phi_os_idx] = phi_full * (n / nj)

            # Append results
            res_os.append(plugin_j + res_os_1 / nj + res_os_2 / nj)
            res_ipw.append(res_ipw_ / nj)
            res_ipw_2.append(res_ipw_2_ / nj)


            # =====================================================
            # TMLE (simplifié proprement)
            # =====================================================
            if tmle == True:
                # Score H vectorisé
                H = w1 - w0

                # Fonction score_alpha vectorisée

                def score_alpha(alpha):
                    Q_star = expit(logit(q_k) + alpha * H)  # α multiplié par le vecteur H
                    return np.sum((Y_k - Q_star) * H)

                bracket = find_bracket(score_alpha, start=-10, end=10, step=1)
                res = root_scalar(score_alpha, bracket=bracket, method='brentq')
                alpha_mle = res.root

                ##print("alpha_mle",alpha_mle)

                def Q1_hat(xm,x, p=p, k=k, j=j, a=a, alpha_mle=alpha_mle):
                    """
                    Calcul de Q1_hat avec diffusion correcte pour scalaires ou vecteurs.
                    """
                    # Assurer que tout est tableau 1D
                    xm = np.atleast_1d(xm)
                 
                    # ---------- Calcul vectorisé des numérateurs et dénominateurs ----------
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

                    numerator_1 = rho_p1 * tau_p * p_j
                    denominator_1 = rho_k * tau_k * pi_p1 * rho_miss_y_k * rho_miss_m_1_p
                    numerator_0 = rho_p0 * tau_p * p_j
                    denominator_0 = rho_k * tau_k * pi_p0* rho_miss_y_k * rho_miss_m_0_p
                    delta_term = numerator_1 / denominator_1 - numerator_0 / denominator_0

                    # ---------- Q_hat ----------
                    Q_vals = np.atleast_1d(Q_hat(xm).ravel())
                    Q_vals = np.clip(Q_vals, EPSILON, 1 - EPSILON)

                    # ---------- Appliquer alpha seulement pour pop==k et astate==a ----------
                    # mask = (pop == k) & (astate == a)
                    # Q_adj = Q_vals.copy()
                    Q_adj = expit(logit(Q_vals) + alpha_mle * delta_term)
                    # if np.any(mask):
                    #    Q_adj[mask] = expit(logit(Q_vals[mask]) + alpha_mle * delta_term[mask])

                    return Q_adj.ravel()

                def b1(p, data_all, astar, b_algo="linear_reg"):
                    df_sub = data_all[p][(data_all[p]["A"] == astar) & (data_all[p]["R"] == 0)]
                    X_sub = get_X(df_sub)
                    XM_sub = get_X(df_sub, features=FEATURES_XM)

                    Q_vals = Q1_hat(XM_sub, X_sub).ravel()
                    X_train = X_sub

                    if b_algo == "linear_reg":
                        Q_logit = logit(np.clip(Q_vals, EPSILON, 1 -EPSILON))
                        model = get_model(b_algo)
                        model.fit(X_train, Q_logit.ravel())

                        def f(X):
                            pred = model.predict(X)
                            return expit(pred) if pred.size > 1 else expit(pred[0])
                        return f
                    else :
                        model = get_model(b_algo)
                        model.fit(X_train, Q_vals.ravel())
                        def f(X):
                            pred = model.predict(X)
                            return expit(pred) if pred.size > 1 else expit(pred[0])
                        return f

                b1_hat_1 = b1(p=p, astar=1, data_all=data_all, b_algo=b_algo)
                b1_hat_0 = b1(p=p, astar=0, data_all=data_all, b_algo=b_algo)

                ### b astar=1
                num = p_hat(X_p_A1, k=j)
                den = p_hat(X_p_A1, k=p) * pi_p(X_p_A1, a=1) * miss_m_1_p(X_p_A1)

                w = num / den
                q1_mask = Q1_hat(XM_p_A1, X_p_A1).ravel()
                b1_mask = np.clip(b1_hat_1(X_p_A1).ravel(), EPSILON, 1 - EPSILON)

                h2square_1 = np.sum(w ** 2)

                ### b astar=0

                num_0 = p_hat(X_p_A0, k=j)
                den_0 = p_hat(X_p_A0, k=p) * pi_p(X_p_A0, a=0) * miss_m_0_p(X_p_A0)

                w_0 = num_0 / den_0
                q1_mask_0 = Q1_hat(XM_p_A0,X_p_A0).ravel()
                b0_mask_0 = np.clip(b1_hat_0(X_p_A0).ravel(), EPSILON, 1 - EPSILON)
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
                        denominator = p_hat(x, k=p) * pi_p(x, a=1)* miss_m_1_p(x)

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
                        denominator = p_hat(x, k=p) * pi_p(x, a=0)* miss_m_0_p(x)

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
                        denominator = p_hat(x, k=p) * pi_p(x, a=1)* miss_m_1_p(x)

                        out = b1_hat_1(x).ravel()

                        out = out + delta_mle_1 * (numerator / denominator)
                        return out

                    def b2_hat_0(x):

                        # pop = np.full_like(c, pop)
                        # astate = np.full_like(c, astate)

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=0)* miss_m_0_p(x)

                        out = b1_hat_0(x).ravel()

                        # mask = (pop == p) & (astate == 0)  # maintenant mask est de la bonne longueur
                        # if np.any(mask):
                        #    #print(out[mask] - expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_0 * (numerator[mask] / denominator[mask])))
                        #    out[mask] = expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_0 * (numerator[mask] / denominator[mask]))

                        out = out + delta_mle_0 * (numerator / denominator)

                        return out


                res_tmle_kp = np.mean(b2_hat_1(X_j).ravel()  - b2_hat_0(X_j).ravel() )
                res_tmle.append(res_tmle_kp)

                phi_p_A1 = w_A1 * (
                        Q1_hat(XM_p_A1,X_p_A1).ravel() - b2_hat_1(X_p_A1).ravel() )
                phi_p_A0 = w_A0 * (
                        Q1_hat(XM_p_A0,X_p_A0).ravel()  - b2_hat_0(X_p_A0).ravel() )

               
                pj = p_hat(X_k, k=j)
                pp = p_hat(X_k, k=p)
                tau_p = tau_hat(XM_k, k=p)
                tau_k = tau_hat(XM_k, k=k)
                rho_k = rho_k_hat(XM_k, a=a)

                num1 = rho_p_hat(XM_k, a=1) * tau_p * pj
                den1 = rho_k * tau_k * pi_p(X_k, a=1) * pp* rho_miss_y_k* rho_miss_m_1_p
                num0 = rho_p_hat(XM_k, a=0) * tau_p * pj
                den0 = rho_k * tau_k * pi_p(X_k, a=0) * pp* rho_miss_y_k* rho_miss_m_0_p

                q1 = Q1_hat(XM_k, X_k).ravel()
                phi_k = (num1 / den1) * (Y_k - q1) - (num0 / den0) * (Y_k - q1)
                phi_j = b2_hat_1(X_j).ravel()  - b2_hat_0(X_j).ravel()  - res_tmle_kp

                # ---------- combine ----------
                phi_full = np.zeros(n)

                 
                phi_full[pop_p_A1] += phi_p_A1
                phi_full[pop_p_A0] += phi_p_A0
                phi_full[pop_k_a] += phi_k
                phi_full[pop_j] += phi_j
                phi_tmle_[:, phi_os_idx] = phi_full * (n / nj)

    cov_os = np.cov(phi_os.T, bias=True)
    # =========================================================
    # VARIANCES
    # =========================================================


    if para:
        cov_g, cov_ipw, cov_ipw_2 = bootstrap_para(
            j=j, K=K, a=a, data_all=data_all,
            outcome_algo=outcome_algo,
            b_algo=b_algo,
            tau_algo=tau_algo,
            population_algo=population_algo,
            propensity_algo=propensity_algo,
            rho_algo=rho_algo,
            missing_algo=missing_algo,
            n=n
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
                "var_tmle" : np.cov(phi_tmle_.T, bias=True) if tmle else None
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
            "var_tmle" : np.cov(phi_tmle_.T, bias=True) if tmle else None
        }
    )
