import pandas as pd
import numpy as np
from scipy.optimize import root_scalar
from src.tools import  get_X, expit, clip01, get_model, create_missing_ind_all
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

def IPW(j, K, astar, data_all,
        population_algo="logistic_reg", rho_algo="logistic_reg", propensity_algo= "logistic_reg",
        tau_algo="logistic_reg", missing_algo=None, binary=False):
    data_all = create_missing_ind_all(data_all)
    res = []

    tau_hat = tau_model(data_all=data_all, tau_algo=tau_algo)
    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    rho_hat = [rho_model(k=k, data_all=data_all, rho_algo=rho_algo) for k in range(1, K)]
    pi_hat = [propensity_model(k=k, data_all=data_all, propensity_algo=propensity_algo) for k in range(1, K)]

    miss_y_1 = [missing_model_y(a=1, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(1, K)]
    miss_y_0 = [missing_model_y(a=0, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(1, K)]
    miss_m = [missing_model_m(a= astar, k=k, data_all=data_all, missing_algo=missing_algo) for k in range(1, K)]
    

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
            mask =  (Rk == 0) & (Rsk == 0)
            mask1 = (Ak[mask] == 1)
            mask0 = (Ak[mask]== 0) 
            if not np.any(mask1):
                res.append(0.0)
                continue

            Xk_m = Xk[mask]
            XMk_m = XMk[mask]


            rho_p= rho_hat[p - 1](XMk_m, astar)
            
            rho_k_1 = rho_hat[k - 1](XMk_m, 1)
            rho_k_0 = rho_hat[k - 1](XMk_m, 0)

            tau_p = tau_hat(XMk_m, k=p)
            tau_k = tau_hat(XMk_m, k=k)

            pj = p_hat(Xk_m, k=j)
            pp = p_hat(Xk_m, k=p)

            pi_p = pi_hat[p - 1](Xk_m, astar)

            missy_1 = miss_y_1[k - 1](XMk_m)
            missy_0 = miss_y_0[k - 1](XMk_m)
            missm = miss_m[p - 1](Xk_m)
           

            num= rho_p * tau_p * pj
            den =  tau_k * pi_p * missm*pp


            val = np.sum((num[mask1] / den[mask1])  * (Yk[mask1]) *((1/(missy_1[mask1]*rho_k_1[mask1])))) - np.sum((num[mask0] / den[mask0])  * (Yk[mask0]) *((1/(missy_0[mask0]*rho_k_0[mask0]))))

            res.append(val / nj)
    return res

# =========================================================
# IPW 2
# =========================================================

def IPW_2(j, K, astar, data_all,
          population_algo="logistic_reg",
          propensity_algo="logistic_reg",
          outcome_algo="logistic_reg",
          missing_algo= None,
          binary=False):
    data_all = create_missing_ind_all(data_all)
    res = []
    nj = len(data_all[j])

    p_hat = population_model(data_all=data_all, population_algo=population_algo)

    Q_1 = [outcome_model(k=k, a=1, data_all=data_all,
                       outcome_algo=outcome_algo, binary=binary)
         for k in range(1, K)]

    Q_0 = [outcome_model(k=k, a=0, data_all=data_all,
                       outcome_algo=outcome_algo, binary=binary)
         for k in range(1, K)]
    
    pi_hat = [propensity_model(k=k, data_all=data_all,
                               propensity_algo=propensity_algo)
              for k in range(1, K)]

    miss_m = [missing_model_m(k=k, a=astar, data_all=data_all,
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

            Q_hat_1 = Q_1[k - 1] 
            Q_hat_0  = Q_0[k - 1]
            pi_p = pi_hat[p - 1]

            mask= (A == astar) & (R == 0)
    

       
            X0, M0, XM0 = X[mask], M[mask], XM[mask]
       

            num1 = Q_hat_0(XM0) * (
                p_hat(X0, k=j) /
                (p_hat(X0, k=p) * pi_p(X0, astar) * miss_m[p - 1](X0))
            )

            num0 = Q_hat_1(XM0) * (
                p_hat(X0, k=j) /
                (p_hat(X0, k=p) * pi_p(X0, astar) * miss_m[p - 1](X0))
            )

            res.append((num1.sum() - num0.sum()) / nj)

    return res

# =========================================================
# G-FORMULA
# =========================================================

def Gformula(j, K, astar, data_all,
             outcome_algo, b_algo="linear_reg", binary=False, missing_algo=None):
    data_all = create_missing_ind_all(data_all)
    res = []

    Xj = get_X(data_all[j])
    XMj = get_X(data_all[j], features=FEATURES_XM)
    Mj = data_all[j]["M"].to_numpy()
    
    for p in range(1, K):
        for k in range(1, K):

            if outcome_algo == "logistic_reg":
                b_hat_1 = b_model_binary(p=p, k=k, a=1, astar=astar, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo)
                b_hat_0 = b_model_binary(p=p, k=k, a=0, astar=astar, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo)
            else:
                b_hat_1 = b_model(p=p, k=k, a=1, astar=astar, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo, binary=binary)
                b_hat_0 = b_model(p=p, k=k, a=0, astar=astar, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo,binary=binary)

            res.append(np.mean(b_hat_1(Xj) - b_hat_0(Xj)))

    return res

def Gformula_survival(j, K, a, data_all,
             outcome_algo, b_algo, binary):
    data_all = create_missing_ind_all(data_all)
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
                                  outcome_algo=outcome_algo, binary=binary)
                b_hat_0 = b_model(p=p, k=k, a=a, astar=0, data_all=data_all, b_algo=b_algo,
                                  outcome_algo=outcome_algo, binary=binary)
            res.append(np.mean(b_hat_1(Xj) - b_hat_0(Xj)))
    return res


def bootstrap_para(j, K, astar, data_all,
                   outcome_algo="logistic_reg",
                   b_algo="linear_reg",
                   population_algo="logistic_reg",
                   tau_algo="logistic_reg",
                   propensity_algo="logistic_reg",
                   rho_algo="logistic_reg",
                   missing_algo=None,binary=False,
                   n=1000):
    g = []
    ipw = []
    ipw_2 = []
    for i in range(200):
        data_complete = pd.concat([data.assign(population=i) for i, data in enumerate(data_all)], axis=0)
        d = data_complete.sample(n=n, replace=True, random_state=i)
        d_all = [d[d["population"] == i] for i in range(K)]
        g.append(Gformula(j=j, K=K, astar=astar, data_all=d_all, b_algo=b_algo, outcome_algo=outcome_algo,  binary=binary))
        ipw.append(IPW(j=j, K=K, astar=astar, data_all=d_all, population_algo=population_algo,
                       propensity_algo=propensity_algo, rho_algo=rho_algo, missing_algo=missing_algo,  tau_algo = tau_algo,  binary=binary))
        ipw_2.append(IPW_2(j=j, K=K, astar=astar, data_all=d_all, population_algo=population_algo,
                           propensity_algo=propensity_algo,  outcome_algo=outcome_algo, missing_algo=missing_algo, binary=binary))

    cov_g = np.cov(np.array(g).T)
    cov_ipw = np.cov(np.array(ipw).T)
    cov_ipw_2 = np.cov(np.array(ipw_2).T)

    return cov_g, cov_ipw, cov_ipw_2


# =========================================================
# MAIN FUNCTION
# =========================================================



def all_methods_binary(
    j, K, astar, data_all,
    outcome_algo="logistic_reg",
    b_algo ="linear_reg",
    population_algo="logistic_reg",
    propensity_algo="logistic_reg",
    rho_algo="logistic_reg",
    tau_algo="logistic_reg",
        missing_algo= None,
    para=False, tmle=False,
    binary=False
):
    data_all = create_missing_ind_all(data_all)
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

    Q_A1 = [outcome_model(k=k, a=1, data_all=data_all,
                       outcome_algo=outcome_algo,  binary=binary)
         for k in range(1, K)]
    Q_A0 = [outcome_model(k=k, a=0, data_all=data_all,
                       outcome_algo=outcome_algo, binary=binary)
         for k in range(1, K)]

    rho_hat = [rho_model(k=k, data_all=data_all, rho_algo=rho_algo)
               for k in range(1, K)]

    pi_hat = [propensity_model(k=k, data_all=data_all,
                               propensity_algo=propensity_algo)
              for k in range(1, K)]

    miss_y_1 = [missing_model_y(a=1, k=k, data_all=data_all, missing_algo=missing_algo)
              for k in range(1, K)]
    miss_y_0 = [missing_model_y(a=0, k=k, data_all=data_all, missing_algo=missing_algo)
              for k in range(1, K)]

    miss_m = [missing_model_m(a=astar, k=k, data_all=data_all, missing_algo=missing_algo)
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
        mask_p_A =(R_p == 0) & (A_p == astar)
    

        XM_p_A= XM_p[mask_p_A]
        X_p_A = X_p[mask_p_A]
    


        pi_p = pi_hat[p - 1]
        rho_p_hat = rho_hat[p - 1]

        miss_m_p = miss_m[p-1]
        num_p = p_hat(X_p, k=j)
        den_p = p_hat(X_p, k=p)

        w_A = num_p[mask_p_A] / (
            den_p[mask_p_A] * pi_p(X_p_A, astar) * miss_m_p(X_p_A))


        for k in range(1, K):

            Q_A1_hat = Q_A1[k - 1]
            Q_A0_hat = Q_A0[k - 1]
            rho_k_hat =rho_hat[k-1]
            A_k = A[k]
            R_star_k = R_star[k] 
            R_k = R[k] 


            mask_k=  (R_k == 0) & (R_star_k== 0)

            mask1 =  (A_k[mask_k] == 1) 
            mask0 =  (A_k[mask_k] == 0) 
            
            X_k = X[k][mask_k]
            XM_k = XM[k][mask_k]
            Y_k = Y[k][mask_k]
            M_k = M[k][mask_k]

            if outcome_algo == "logistic_reg":
                b_hat_1 = b_model_binary(p=p, k=k, a=1, astar=astar, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model= Q_A1_hat)
                b_hat_0 = b_model_binary(p=p, k=k, a=0, astar=astar, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model= Q_A0_hat)
            else:
                b_hat_1 = b_model(p=p, k=k, a=1, astar=astar, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model= Q_A1_hat,  binary=binary)
                b_hat_0 = b_model(p=p, k=k, a=0, astar=astar, data_all=data_all, b_algo=b_algo,
                                         outcome_algo=outcome_algo, out_model= Q_A0_hat,  binary=binary)


            res_plugin.append(np.mean(b_hat_1(X_j) - b_hat_0(X_j)))

            q_k_A1 = Q_A1_hat(XM_k).ravel()
            q_k_A0 = Q_A0_hat(XM_k).ravel()

            q_p_A1 =  Q_A1_hat(XM_p_A).ravel()
            q_p_A0 =  Q_A0_hat(XM_p_A).ravel()
            diff_A1 = q_p_A1 - b_hat_1(X_p_A).ravel()
            diff_A0 = q_p_A0 - b_hat_0(X_p_A).ravel()

            res_os_2 = np.sum(w_A * diff_A1) - np.sum(w_A * diff_A0)
            res_ipw_2_ = np.sum(w_A* q_p_A1) - np.sum(w_A*q_p_A0)

            pj = p_hat(X_k, k=j)
            pp = p_hat(X_k, k=p)
            tau_p = tau_hat(XM_k, k=p)
            tau_k = tau_hat(XM_k, k=k)
            rho_k_1 = rho_k_hat(XM_k, a=1)
            rho_k_0 = rho_k_hat(XM_k, a=0)
            rho_miss_m_p = miss_m_p(X_k)
            rho_miss_y_k_1 =  miss_y_1[k-1](XM_k)
            rho_miss_y_k_0 =  miss_y_0[k-1](XM_k)

            num = rho_p_hat(XM_k, a=astar) * tau_p * pj
            den = tau_k * pi_p(X_k, a=astar) * pp * rho_miss_m_p
            

            w = num / den
          

            res_os_1 = np.sum( w[mask1] * (Y_k[mask1] - q_k_A1[mask1]) *(1/(rho_miss_y_k_1[mask1]*rho_k_1[mask1]) ) ) -  np.sum(w[mask0] * (Y_k[mask0] - q_k_A0[mask0]) *(1/(rho_miss_y_k_0[mask0]*rho_k_0[mask0]) ))
            res_ipw_ =  np.sum(w[mask1] * Y_k[mask1]*( (1/(rho_miss_y_k_1[mask1]*rho_k_1[mask1])))) - np.sum(w[mask0] * Y_k[mask0]*( (1/(rho_miss_y_k_0[mask0]*rho_k_0[mask0]))))


            plugin_j = np.mean(b_hat_1(X_j) - b_hat_0(X_j))

            phi_j = b_hat_1(X_j).ravel() - b_hat_0(X_j).ravel() - plugin_j

            phi_os_idx = (k - 1) + (p - 1) * (K - 1)

            
            diff_A1 = diff_A1.ravel()
            diff_A0 = diff_A0.ravel()


            # create full phi array


            phi_full = np.zeros(n)
            pop_p_A = (A_full ==astar) & (R_full ==0) & (pop_full ==p)
            pop_k_1 =  (A_full ==1) & (R_full ==0) & (R_star_full ==0) & (pop_full ==k)
            pop_k_0 =  (A_full ==0) & (R_full ==0) & (R_star_full ==0) & (pop_full ==k)
            pop_j = (pop_full ==j)

            phi_full[pop_p_A] +=  w_A * (diff_A1 - diff_A0)
        
            phi_full[pop_k_1] += w[mask1] * (1/(rho_miss_y_k_1[mask1]*rho_k_1[mask1])) * (Y_k[mask1] - q_k_A1[mask1])
            phi_full[pop_k_0] += - w[mask0] * (1/(rho_miss_y_k_0[mask0]*rho_k_0[mask0])) * (Y_k[mask0] - q_k_A0[mask0])
            

            phi_full[pop_j] += phi_j
            phi_os[:, phi_os_idx] = phi_full * (n / nj)

            # Append results
            res_os.append(plugin_j + res_os_1 / nj + res_os_2 / nj)
            res_ipw.append(res_ipw_ / nj)
            res_ipw_2.append(res_ipw_2_ / nj)

            if tmle == True:
                # Score H vectorisé
                H0 = w[mask0] * (1/(rho_miss_y_k_0[mask0]*rho_k_0[mask0]))
                H1 = w[mask1] * (1/(rho_miss_y_k_1[mask1]*rho_k_1[mask1]))

                # Fonction score_alpha vectorisée

                def score_alpha(alpha):
                    Q_star = expit(logit(q_k_A1[mask1]) + alpha * H1)  # α multiplié par le vecteur H
                    return np.sum((Y_k[mask1] - Q_star) * H1)

                bracket = find_bracket(score_alpha, start=-10, end=10, step=1)
                res = root_scalar(score_alpha, bracket=bracket, method='brentq')
                alpha_mle = res.root

                ##print("alpha_mle",alpha_mle)

                def Q1_A1_hat(xm,x, p=p, k=k, j=j, astar=astar, alpha_mle=alpha_mle):
                    """
                    Calcul de Q1_hat avec diffusion correcte pour scalaires ou vecteurs.
                    """
                    # Assurer que tout est tableau 1D
                    xm = np.atleast_1d(xm)
                 
                    # ---------- Calcul vectorisé des numérateurs et dénominateurs ----------
                    rho_p = np.atleast_1d(rho_p_hat(xm, astar))
                    rho_k_1 = np.atleast_1d(rho_k_hat(xm, 1))
                    tau_p = np.atleast_1d(tau_hat(xm, k=p))
                    tau_k = np.atleast_1d(tau_hat(xm, k=k))
                    p_j = np.atleast_1d(p_hat(x, k=j))
                    p_p = np.atleast_1d(p_hat(x, k=p))
                    pi_p1 = np.atleast_1d(pi_p(x, a=1))
                    pi_p0 = np.atleast_1d(pi_p(x, a=0))

                    rho_miss_m = np.atleast_1d(miss_m_p(x))
                    rho_miss_y_k_1 = np.atleast_1d(miss_y_1[k - 1](xm))

                    numerator = rho_p * tau_p * p_j
                    denominator = rho_k_1 * tau_k * pi_p1 * rho_miss_y_k_1 * rho_miss_m
            
                    delta_term = numerator/denominator
                
                    # ---------- Q_hat ----------
                    Q_vals = np.atleast_1d(Q_A1_hat(xm).ravel())
                    Q_vals = np.clip(Q_vals, EPSILON, 1 - EPSILON)

                    # ---------- Appliquer alpha seulement pour pop==k et astate==a ----------
                    # mask = (pop == k) & (astate == a)
                    # Q_adj = Q_vals.copy()
                    Q_adj = expit(logit(Q_vals) + alpha_mle * delta_term)
                    # if np.any(mask):
                    #    Q_adj[mask] = expit(logit(Q_vals[mask]) + alpha_mle * delta_term[mask])

                    return Q_adj.ravel()
                


                def score_alpha(alpha):
                    Q_star = expit(logit(q_k_A0[mask0]) + alpha * H0)  # α multiplié par le vecteur H
                    return np.sum((Y_k[mask0] - Q_star) * H0)

                bracket = find_bracket(score_alpha, start=-10, end=10, step=1)
                res = root_scalar(score_alpha, bracket=bracket, method='brentq')
                alpha_mle = res.root

                ##print("alpha_mle",alpha_mle)

                def Q1_A0_hat(xm,x, p=p, k=k, j=j, astar=astar, alpha_mle=alpha_mle):
                    """
                    Calcul de Q1_hat avec diffusion correcte pour scalaires ou vecteurs.
                    """
                    # Assurer que tout est tableau 1D
                    xm = np.atleast_1d(xm)
                 
                    # ---------- Calcul vectorisé des numérateurs et dénominateurs ----------
                    rho_p = np.atleast_1d(rho_p_hat(xm, astar))
                    rho_k_0 = np.atleast_1d(rho_k_hat(xm, 0))
                    tau_p = np.atleast_1d(tau_hat(xm, k=p))
                    tau_k = np.atleast_1d(tau_hat(xm, k=k))
                    p_j = np.atleast_1d(p_hat(x, k=j))
                    p_p = np.atleast_1d(p_hat(x, k=p))
                    pi_p1 = np.atleast_1d(pi_p(x, a=1))
                    pi_p0 = np.atleast_1d(pi_p(x, a=0))

                    rho_miss_m = np.atleast_1d(miss_m_p(x))
                    rho_miss_y_k_0 = np.atleast_1d(miss_y_0[k - 1](xm))

                    numerator = rho_p * tau_p * p_j
                    denominator = rho_k_0 * tau_k * pi_p1 * rho_miss_y_k_0 * rho_miss_m
            
                    delta_term = numerator/denominator
                
                    # ---------- Q_hat ----------
                    Q_vals = np.atleast_1d(Q_A0_hat(xm).ravel())
                    Q_vals = np.clip(Q_vals, EPSILON, 1 - EPSILON)

                    # ---------- Appliquer alpha seulement pour pop==k et astate==a ----------
                    # mask = (pop == k) & (astate == a)
                    # Q_adj = Q_vals.copy()
                    Q_adj = expit(logit(Q_vals) + alpha_mle * delta_term)
                    # if np.any(mask):
                    #    Q_adj[mask] = expit(logit(Q_vals[mask]) + alpha_mle * delta_term[mask])

                    return Q_adj.ravel()
                


                def b1(p,a, data_all, astar, b_algo="linear_reg"):
                    df_sub = data_all[p][(data_all[p]["A"] == astar) & (data_all[p]["R"] == 0)]
                    X_sub = get_X(df_sub)
                    XM_sub = get_X(df_sub, features=FEATURES_XM)

                    if a==1:
                        Q_vals = Q1_A1_hat(XM_sub, X_sub).ravel()
                    else :
                         Q_vals = Q1_A0_hat(XM_sub, X_sub).ravel()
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

                b1_hat_1 = b1(p=p,a=1, astar=astar, data_all=data_all, b_algo=b_algo)
                b1_hat_0 = b1(p=p,a=0, astar=astar, data_all=data_all, b_algo=b_algo)

                ### b astar=1
                num = p_hat(X_p_A, k=j)
                den = p_hat(X_p_A, k=p) * pi_p(X_p_A, a=astar) * miss_m_p(X_p_A)

                w_A = num / den
                q1_p_A1 = Q1_A1_hat(XM_p_A, X_p_A).ravel()
                q1_p_A0 = Q1_A0_hat(XM_p_A, X_p_A).ravel()
                h2square_1 = np.sum(w_A  ** 2)
                b1_hat_1_p = b1_hat_1(X_p_A)
                b1_hat_0_p = b1_hat_0(X_p_A)
      
                h2square = np.sum(w_A ** 2)

                if outcome_algo == "logistic_reg":

                    res_2stps = np.sum(w_A  * (logit(q1_p_A0) - logit(b1_hat_0_p)))
                    delta_mle_0 = res_2stps / h2square

                    res_2stps = np.sum(w_A  * (logit(q1_p_A1) - logit(b1_hat_1_p)))
                    delta_mle_1 = res_2stps / h2square

                    def b2_hat_1(x):
                        # pop = np.full_like(c, pop)
                        # astate = np.full_like(c, astate)

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=1)* miss_m_p(x)

                        out = b1_hat_1(x).ravel()
                        out = expit(logit(out.clip(EPSILON, 1 - EPSILON)) + delta_mle_1 * (numerator / denominator))
                        # if np.any(mask):
                        #    out[mask] = expit(logit(out[mask].clip(1e-4, 1 - 1e-4)) +
                        #                      delta_mle_1 * (numerator[mask] / denominator[mask]))
                        return out

                    def b2_hat_0(x):
                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=0)* miss_m_p(x)
                        out = b1_hat_0(x).ravel()
                        out = expit(logit(out.clip(EPSILON, 1 - EPSILON)) + delta_mle_0 * (numerator / denominator))

                        return out

                else:

                    res_2stps = np.sum(w_A * (q1_p_A0 - b1_hat_0_p))
                    delta_mle_0 = res_2stps / h2square

                    res_2stps = np.sum(w_A  * (q1_p_A1 - b1_hat_1_p))
                    delta_mle_1 = res_2stps / h2square

                    
                    def b2_hat_1(x):

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=1)* miss_m_p(x)

                        out = b1_hat_1(x).ravel()

                        out = out + delta_mle_1 * (numerator / denominator)
                        return out

                    def b2_hat_0(x):

                        # pop = np.full_like(c, pop)
                        # astate = np.full_like(c, astate)

                        numerator = p_hat(x, k=j)
                        denominator = p_hat(x, k=p) * pi_p(x, a=0)* miss_m_p(x)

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

                phi_p_A1 = w_A  * (
                        Q1_A1_hat(XM_p_A,X_p_A).ravel() - b2_hat_1(X_p_A).ravel() )
                phi_p_A0 = w_A  * (
                        Q1_A0_hat(XM_p_A,X_p_A).ravel()  - b2_hat_0(X_p_A).ravel() )

                q1_k_A1 = Q1_A1_hat(XM_k, X_k).ravel()
                q1_k_A0 = Q1_A0_hat(XM_k, X_k).ravel()
                
                phi_full = np.zeros(n)

                pop_p_A = (A_full ==astar)&(R_full ==0)&(pop_full ==p)
                pop_k_1 =  (A_full ==1)&(R_full ==0)&(R_star_full ==0)&(pop_full ==k)
                pop_k_0 =  (A_full ==0)&(R_full ==0)&(R_star_full ==0)&(pop_full ==k)
                pop_j = (pop_full ==j)

                phi_j = b2_hat_1(X_j).ravel()  - b2_hat_0(X_j).ravel()  - res_tmle_kp

                # ---------- combine ----------
        
                print(len( w[mask1]* (1/(rho_miss_y_k_1[mask1]*rho_k_1[mask1]) )* (Y_k[mask1] - q1_k_A1[mask1]) ))
                phi_full[pop_p_A] += phi_p_A1 - phi_p_A0
                phi_full[pop_k_1] += w[mask1]* (1/(rho_miss_y_k_1[mask1]*rho_k_1[mask1]) )* (Y_k[mask1] - q1_k_A1[mask1]) 
                phi_full[pop_k_0] += - w[mask0]* (1/(rho_miss_y_k_0[mask0]*rho_k_0[mask0]) )* (Y_k[mask0] -q1_k_A0[mask0])
                phi_full[pop_j] += phi_j
                phi_os[:, phi_os_idx] = phi_full * (n / nj)
                phi_j = b2_hat_1(X_j).ravel()  - b2_hat_0(X_j).ravel()  - res_tmle_kp



               
                

    cov_os = np.cov(phi_os.T, bias=True)
    # =========================================================
    # VARIANCES
    # =========================================================


    if para:
        cov_g, cov_ipw, cov_ipw_2 = bootstrap_para(
            j=j, K=K, astar=astar, data_all=data_all,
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
