import numpy as np
import pandas as pd
from math import *


def expit(x):
    return 1 / (1 + np.exp(-x))


SEED = 1


def population_model(c, l, s=None):
    r2 = exp(-0.15 + 0.1 * c + 0.1 * l)
    r1 = exp(0.15 - 0.1 * c - 0.1 * l)
    d = 1 + 2 * r1 + r2
    if s == 0:
        return 1 / d
    if s == 1 or s == 2:
        return r1 / d
    if s == 3:
        return r2 / d
    if s is None:
        return [1 / d, r1 / d, r1 / d, r2 / d]


def population_model(c, l, s=None):
    r2 = exp(-0.15 + 0.1 * c + 0.1 * l)
    r1 = exp(0.15 - 0.1 * c - 0.1 * l)
    d = 1 + 3 * r1 + 2 * r2
    if s == 0:
        return 1 / d
    if s == 1 or s == 2 or s == 3:
        return r1 / d
    if s == 4 or s == 5:
        return r2 / d
    if s is None:
        return [1 / d, r1 / d, r1 / d, r1 / d, r2 / d, r2 / d]


def missing_outcome_model(a,c,l,m,s, seed):
    rng = np.random.default_rng(seed)
    p = expit(-2 + 0.5*(s==1) + 0.1*a - c - l*s + 0.05*m)
    return rng.binomial(n=1, p=p, size=len(p))

def missing_mediator_model(a,c,l,s, seed):
    rng = np.random.default_rng(seed)
    p = expit(-2 + 0.1*a - c*s - l**(1/2))
    return rng.binomial(n=1, p=p, size=len(p))


# def missing_outcome_model(a,c,l,m,s, seed):
#    rng = np.random.default_rng(seed)
#    p = expit(0.5*(s==1)+0.1*a-c-l*s + 0.05*m)
#    p=[0.3]*len(c)
#    return rng.binomial(n=1, p=p, size=len(p))

# def missing_mediator_model(a,c,l,s, seed):
#    rng = np.random.default_rng(seed)
#    p= expit(0.1*a-c*s-l**(1/2) )
#    p=[0.2]*len(c)
#    return rng.binomial(n=1, p=p, size=len(p))


def mediator_model(omega, c, l, a, nonlinearity='linear'):
    # return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)
    # return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)
    if nonlinearity == 'linear':
        return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)
    elif nonlinearity == 'mis2':
        return expit(-1 - 2 * l * ((c > 0.2) & (c <= 0.6)) + l + omega[3] * a)
    else:
        return expit(-omega[0] - omega[1] * c + omega[2] * l + omega[3] * a)


def outcome_model(c, l, a, m, beta, proba=False, seed=SEED, nonlinearity='linear', binary=True):
    rng = np.random.default_rng(seed)
    if nonlinearity in ['mis1', 'mis2']:
        if binary == False:
            return -0.25 + beta[0] * c + beta[1] * l + beta[3] * m + beta[4] * a + m * c + np.where(l + a > 0.5,
                                                                                                    - beta[2] * np.sin(
                                                                                                        np.pi * (
                                                                                                                    2 * l - 1)),
                                                                                                    - (a * l) ** 2)
        p = expit(-2 * (4 * ((c > 0.2) & (c <= 0.6))) + 0.5 * l + 2 * m + 1 * m * l + l * a + 1 * beta[3] * a)
        if proba:
            return p
        return rng.binomial(n=1, p=p, size=len(p))

    elif nonlinearity == 'linear':
        if binary == False:
            return -0.25 + beta[0] * c + beta[1] * l + beta[2] * m + beta[3] * a
        p = expit(-1 + c + l + 2 * m + beta[3] * a)
    if proba:
        return p
    return rng.binomial(n=1, p=p, size=len(p))


# Function to simulate one RCT population j
def simulate(n, omega_dict: dict, beta_dict: dict, mediator_model=mediator_model,
             outcome_model=outcome_model, population_model=population_model, seed=SEED, true_params=None,
             nonlinearity='linear', binary=True):
    rng = np.random.default_rng(seed)
    # Covariate
    C = rng.uniform(low=0, high=1, size=n)
    L = rng.binomial(1, p=0.5, size=n)

    pop = []
    for i, c in enumerate(C):
        z = rng.choice(a=["pop0", "pop1", "pop2", "pop3", "pop4", "pop5"], p=population_model(c=c, l=L[i]))
        pop.append(z)

    data_all_df = pd.DataFrame({"C": C, "L": L, "POP": pop})
    data_all = []

    for i in range(6):
        data_all.append(data_all_df[data_all_df["POP"] == 'pop' + str(i)])
        df = data_all[i].copy()
        df["A"] = rng.binomial(n=1, p=0.5, size=len(df))
        M = []
        for j, c in enumerate(data_all[i]['C']):
            p = mediator_model(omega_dict['omega_' + str(i)], c, df['L'].iloc[j], df['A'].iloc[j],
                               nonlinearity=nonlinearity)
            M.append(rng.binomial(n=1, p=p, size=1)[0])

        df["M"] = pd.Series(M, index=df.index).to_numpy()

        beta = beta_dict['beta_' + str(i)]

        Y = outcome_model(a=df['A'], c=df['C'], l=df['L'], m=df['M'], beta=beta, nonlinearity=nonlinearity,
                          binary=binary)
        df['Y'] = Y
        R = missing_mediator_model(a=df['A'], c=df['C'], l=df['L'], s=i, seed=SEED + i)
        R_star = missing_outcome_model(a=df['A'], c=df['C'], l=df['L'], m=df['M'], s=i, seed=SEED + i)

        df['R'] = R
        df['R_star'] = R_star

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
            y_1 = outcome_model(a=a, c=row['C'], l=row['L'], m=1, beta=beta, proba=True, nonlinearity=nonlinearity,
                                binary=binary)
            y_0 = outcome_model(a=a, c=row['C'], l=row['L'], m=0, beta=beta, proba=True, nonlinearity=nonlinearity,
                                binary=binary)
            omega = omega_dict['omega_' + str(p)]
            p_m = mediator_model(omega=omega, c=row['C'], l=row['L'], a=astar, nonlinearity=nonlinearity)
            res = res + y_1 * p_m + y_0 * (1 - p_m)
        res_gformula = res / len(data_all[j])
        return res_gformula

    except:
        # print("no true value computed")
        return data_all


