import numpy as np
import pandas as pd
from math import *


def expit(x):
    return 1 / (1 + np.exp(-x))

SEED = 6


def population_model( c,l, s = None):
    r2 = exp(-0.15+0.1*c+0.1*l)
    r1 = exp(0.15-0.1*c-0.1*l)
    d = 1+3*r1+2*r2
    if s == 0:
        return  1/d
    if s ==1 or s==2 or s==3 :
        return  r1/d
    if s==4 or s==5 :
        return  r2/d
    if s is None:
        return  [1/d,  r1/d, r1/d,r1/d, r2/d, r2/d]


def mediator_model(omega, c, l, a,nonlinearity='linear'):
    # return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)
    #return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)
    if nonlinearity == 'linear':
        return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)
    elif nonlinearity == 'mis2':
        return expit(-1 - 2 * l * ((c > 0.2) & (c <= 0.6)) + l + omega[3] * a)
    else:
        return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)



def outcome_model(c, l, a, m, beta, proba=False, seed=SEED, nonlinearity='linear', binary=True):
    rng = np.random.default_rng(seed)

    if nonlinearity in ['mis1', 'mis2']:
        if binary==False:
            return -0.25 + beta[0] * c + beta[1] * l  +beta[3]* m + beta[4]* a+ m * c + np.where(l+a> 0.5, - beta[2] * np.sin(np.pi * (2 * l - 1)), - (a * l) ** 2 )
        p = expit(-2 * (4 * ((c > 0.2) & (c <= 0.6))) + 0.5 * l + 2 * m + 1 * m * l + l * a + 1 * beta[3] * a)
        if proba:
            return p
        return rng.binomial(n=1, p=p, size=len(p))

    else:
        if binary==False:
            return -0.25 + beta[0] * c + beta[1] * l  + beta[2]* m + beta[3] *a
        p = expit(-1 +  c +  l  +  2*m + beta[3] *a)
    if proba:
        return p
    return rng.binomial(n=1, p=p, size=len(p))



def surv_2(data_k,  rng, nonlinearity='linear'):
    c = data_k["C"].to_numpy()
    l = data_k["L"].to_numpy()
    m = data_k["M"].to_numpy()
    a = data_k["A"].to_numpy()

    # hazards événement


    # hazards censure
    if nonlinearity=='linear':
        # hazards événement
        p1 = expit(-1 * a - m + 0.5 * l + 1.2 * c)
        p2 = expit(-1 * a - m + 0.5 * l + 1.2 * c)
        # hazards censure
        q1 = expit(1-1 * m + l)
        q2 = expit(1- 1 * m + 0.5* l  )
    else:
        p1 = expit(-1 * a - m + 0.5 * l - l * c + 1.2 * ((c > 0.2) & (c <= 0.6)))
        p2 = expit(-1 * a - m + 0.5 * l - l * c + 1.2 * ((c > 0.2) & (c <= 0.6)))
        # hazards censure
        q1 = expit(1 - 1 * m + 0.2 * l + 0.2*l * c)
        q2 = expit(0.5 - 0.5 * m + 0.2 * l + 0.2*l * c)


    n = len(c)

    # temps latents (valeurs "infinies")
    T = np.full(n, 40)
    G = np.full(n, 50)

    # indicateurs de risque
    at_risk_T = np.ones(n, dtype=bool)
    at_risk_G = np.ones(n, dtype=bool)

    # ----- t = 1 -----
    t1 = rng.binomial(1, p1)
    g1 = rng.binomial(1, q1)

    T[(t1 == 1) & at_risk_T] = 1
    G[(g1 == 1) & at_risk_G] = 1

    at_risk_T &= (T == 40)
    at_risk_G &= (G == 50)

    # ----- t = 2 -----
    t2 = rng.binomial(1, p2)
    g2 = rng.binomial(1, q2)

    T[(t2 == 1) & at_risk_T] = 2
    G[(g2 == 1) & at_risk_G] = 2

    at_risk_T &= (T == 40)
    at_risk_G &= (G == 50)


    # observables
    T_tilde = np.minimum(T, G)
    delta = (T <= G).astype(int)

    data_k["T_tilde"] = T_tilde
    data_k["delta"] = delta

    return data_k


def surv_1(data_k, rng , nonlinearity='linear'):
    c = data_k["C"].to_numpy()
    l = data_k["L"].to_numpy()
    m = data_k["M"].to_numpy()
    a = data_k["A"].to_numpy()

    # hazards événement

    if nonlinearity=='linear':
        # hazards événement
        p1 = expit(-0.5 * a - m + 0.5 * l + 1.2 * c)
        p2 = expit(-0.5 * a - m + 0.5 * l + 1.2 * c)
        # hazards censure
        q1 = expit(1 - 1 * m + 0.5* l  )
        q2 = expit(1-1 * m + l)
    else:
        # hazards événement
        p1 = expit(-0.5* a - m + 0.5 * l -l*c+ 1.2 * ((c > 0.2) & (c <= 0.6)))
        p2 = expit(-0.5 * a - m + 0.5 * l -l*c+1.2 * ((c > 0.2) & (c <= 0.6)))
        # hazards censure
        q1 = expit(0.1 - 1 * m + 0.2* l + 0.4*l*c )
        q2 = expit(0.2 - 0.5 * m + 0.2* l +0.4*l*c)


    n = len(c)

    # initialisation
    T = np.full(n, 40)   # événement latent
    G = np.full(n, 50)   # censure latente

    at_risk_T = np.ones(n, dtype=bool)
    at_risk_G = np.ones(n, dtype=bool)

    # t = 1
    t1 = rng.binomial(1, p1)
    g1 = rng.binomial(1, q1)

    T[(t1 == 1) & at_risk_T] = 1
    G[(g1 == 1) & at_risk_G] = 1

    at_risk_T &= (T == 40)
    at_risk_G &= (G == 50)

    # t = 2
    t2 = rng.binomial(1, p2)
    g2 = rng.binomial(1, q2)

    T[(t2 == 1) & at_risk_T] = 2
    G[(g2 == 1) & at_risk_G] = 2

    at_risk_T &= (T == 40)
    at_risk_G &= (G == 50)


    # observables
    T_tilde = np.minimum(T, G)
    delta = (T <= G).astype(int)

    data_k["T_tilde"] = T_tilde
    data_k["delta"] = delta

    return data_k



# Function to simulate one RCT population j
def simulate(n,omega_dict: dict, beta_dict: dict, mediator_model=mediator_model,
             outcome_model=outcome_model, population_model=population_model, seed=SEED,
             true_params=None, nonlinearity='linear', binary=True):

    rng = np.random.default_rng(seed)
    # Covariate
    C = rng.uniform(low=0, high=1, size=n)
    L = rng.binomial(1, p=0.5, size=n)
    pop = []
    for i, c in enumerate(C):
        z = np.random.choice(a=["pop0", "pop1", "pop2", "pop3", "pop4", "pop5"], p=population_model(c=c, l=L[i]))
        pop.append(z)

    data_all_df = pd.DataFrame({"C": C, "L": L, "POP": pop})
    data_all = []

    for i in range(6):

        data_all.append(data_all_df[data_all_df["POP"] == 'pop' + str(i)])
        df = data_all[i].copy()
        df["A"] = rng.binomial(n=1, p=0.5, size=len(df))
        M = []

        for j, c in enumerate(data_all[i]['C']):
            p = mediator_model(omega_dict['omega_' + str(i)], c, df['L'].iloc[j], df['A'].iloc[j], nonlinearity=nonlinearity)
            M.append(rng.binomial(n=1, p=p, size=1)[0])
        df["M"] = pd.Series(M, index=df.index).to_numpy()
        beta = beta_dict['beta_' + str(i)]

        if i <=3:
            df = surv_1(df, rng,nonlinearity=nonlinearity)
        elif i >3:
            df = surv_2(df, rng, nonlinearity=nonlinearity)
            #df = surv_1(df, rng)
        else :
            Y = outcome_model(a=df['A'], c=df['C'], l=df['L'], m=df['M'], beta=beta, nonlinearity=nonlinearity, binary=binary)
            df['Y'] = Y

        data_all[i] = df

    try:
        a = true_params["a"]
        astar = true_params["astar"]
        j = true_params["j"]
        k = true_params["k"]
        p = true_params["p"]
        res = 0

        for _, row in data_all[j].iterrows():
            beta = beta_dict['beta_' + str(k)]
            if k <=3:
                if nonlinearity == "linear" :
                # for M=1
                    p1_1 = expit(-1 * a - 1  + 0.5 * row['L'] + 1.2 *  row['C'] )
                    p2_1 = expit(-1 * a - 1  + 0.5 * row['L'] + 1.2 *  row['C'] )

                    y_1 = (1 - p1_1) * (1 - p2_1)

                # for M=0
                    p1_0 = expit(-1 * a  + 0.5 * row['L'] + 1.2 *  row['C'] )
                    p2_0 = expit(-1 * a   + 0.5 * row['L'] + 1.2 *  row['C'] )

                    y_0 = (1 - p1_0) * (1 - p2_0)
                else :
                    p1_1 = expit(-0.5 * a - 1 + 0.5 * row['L']  - row['L']  * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))
                    p2_1 = expit(-0.5 * a - 1 + 0.5 * row['L']  - row['L']  * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))

                    p1_0 = expit(-0.5 * a + 0.5 * row['L']  - row['L']  * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))
                    p2_0 = expit(-0.5 * a + 0.5 * row['L']  - row['L']  * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))

                    y_1 = (1 - p1_1) * (1 - p2_1)
                    y_0 = (1 - p1_0) * (1 - p2_0)

            elif k >3 :
                # for M=1
                if nonlinearity == "linear" :
                    p1_1 = expit(-1 * a - 1  + 0.5 * row['L'] + 1.2 *  row['C'] )
                    p2_1 =expit(-1 * a - 1  + 0.5 * row['L'] + 1.2 *  row['C'] )

                    y_1 = (1 - p1_1) * (1 - p2_1)

                # for M=0
                    p1_0 =  expit(-1 * a   + 0.5 * row['L'] + 1.2 *  row['C'] )
                    p2_0 = expit(-1 * a   + 0.5 * row['L'] + 1.2 *  row['C'] )

                    y_0 = (1 - p1_0) * (1 - p2_0)
                else:
                    p1_1 = expit(-1 * a - 1 + 0.5 * row['L'] - row['L'] * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))
                    p2_1 = expit(-1 * a - 1 + 0.5 * row['L'] - row['L'] * row['C'] + 1.2 * ((row['C']> 0.2) & (row['C'] <= 0.6)))

                    p1_0 = expit(-1 * a + 0.5 * row['L'] - row['L'] * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))
                    p2_0 = expit(-1 * a + 0.5 * row['L'] - row['L'] * row['C'] + 1.2 * ((row['C'] > 0.2) & (row['C'] <= 0.6)))

                    y_1 = (1 - p1_1) * (1 - p2_1)
                    y_0 = (1 - p1_0) * (1 - p2_0)

            else :
                y_1 = outcome_model(a=a, c=row['C'], l=row['L'], m=1, beta=beta, proba=True, nonlinearity=nonlinearity, binary=binary)
                y_0 = outcome_model(a=a, c=row['C'], l=row['L'], m=0, beta=beta, proba=True, nonlinearity=nonlinearity, binary=binary)

            omega = omega_dict['omega_' + str(p)]
            p_m = mediator_model(omega=omega, c=row['C'], l=row['L'], a=astar,nonlinearity=nonlinearity )
            res = res + y_1 * p_m + y_0 * (1 - p_m)
        res_gformula = res / len(data_all[j])

        return res_gformula

    except:
        #print("no true value computed")
        return data_all


