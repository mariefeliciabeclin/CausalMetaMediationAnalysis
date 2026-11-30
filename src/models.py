import numpy as np
import pandas as pd
from scipy.special import logit
from src.tools import get_model, clip01, find_bracket, expit
from src.config import FEATURES, FEATURES_XM, EPSILON


import warnings
from scipy.optimize import OptimizeWarning

warnings.filterwarnings(
    "ignore",
    message="Unknown solver options: iprint",
    category=OptimizeWarning,
)

# =========================================================
# OUTCOME MODEL
# =========================================================


def outcome_model(k, a, data_all, outcome_algo, features=FEATURES_XM, binary=False,epsilon=EPSILON):
    """
    Estimate outcome regression E[Y | C, L, M, A=a, S=k].
    """

    df = data_all[k][
        (data_all[k]["R"] == 0) &
        (data_all[k]["R_star"] == 0) &
        (data_all[k]["A"] == a)]

    X_train = df[features].to_numpy()
    y_train = df["Y"].to_numpy()

    if y_train.shape[0] == 0:
        def f(XM):
            return np.full(XM.shape[0], 0.5 if binary else 0.0)
        return f
    unique_classes = np.unique(y_train)

    if unique_classes.shape[0] == 1:
        p = float(unique_classes[0])
        if binary:
            p = np.clip(p,EPSILON, 1 -EPSILON)
        def f(XM):
            return np.full(XM.shape[0], p)
        return f

    model = get_model(outcome_algo)
    model.fit(X_train, y_train)

    def f(XM):
        if binary:
            p = model.predict_proba(XM)[:, 1].ravel()
            return np.clip(p,epsilon, 1 - epsilon)
        return model.predict(XM).ravel()
    return f

# =========================================================
# B MODEL
# =========================================================
def b_model(p, k, a, astar, data_all, b_algo, outcome_algo, out_model=None, binary=False):
    """
    Second-stage regression:
    E[Q | C, L, S=p, A=astar]

    where Q = E[Y | C,L,M,S=k,A=a].

    Parameters
    ----------
    p : int
        Target population index.
    k : int
        Outcome model stratum index.
    a : int
        Treatment level used in outcome model.
    astar : int
        Treatment level in second stage.
    out_model : function, optional
        Precomputed outcome model.

    Returns
    -------
    function
        f(c, l) -> prediction
    """

    f_out = (
        outcome_model(k=k, a=a, data_all=data_all,
                      outcome_algo=outcome_algo, binary=binary)
        if out_model is None else out_model
    )

    df = data_all[p][
        (data_all[p]["A"] == astar) &
        (data_all[p]["R"] == 0)
    ]

    X_train = df[FEATURES].to_numpy()

    Q = f_out(df[FEATURES_XM].to_numpy())

    model = get_model(b_algo)
    model.fit(X_train, Q)

    def f(X):
        return model.predict(X).ravel()
    return f




# =========================================================
# B MODEL (BINARY / LOGIT SCALE)
# =========================================================
def b_model_binary(p, k, a, astar, data_all, b_algo, outcome_algo, out_model=None):
    """
    Same as b_model but on logit scale.

    Steps:
    1. estimate Q = P(Y=1 | C,L,M)
    2. transform via logit
    3. regress Q_logit on (C,L)
    4. return expit prediction
    """

    f_out = (
        outcome_model(k=k, a=a, data_all=data_all,
                      outcome_algo=outcome_algo, binary=True)
        if out_model is None else out_model
    )

    df = data_all[p][
        (data_all[p]["A"] == astar) &
        (data_all[p]["R"] == 0)
    ]

    X_train = df[FEATURES].to_numpy()

    Q = f_out( df[FEATURES_XM].to_numpy())

    Q = logit(clip01(Q))

    model = get_model(b_algo)
    model.fit(X_train, Q)

    def f(X):
        return expit(model.predict(X).ravel())
    return f


# =========================================================
# PROPENSITY MODEL
# =========================================================
def propensity_model(k, data_all, RCT=False, propensity_algo=None, epsilon=EPSILON):
    """
    P(A | S=k).

    Assumption:
    Randomized treatment assignment:
    P(A=1 | S=k) = 0.5 (constant, no covariates).

    Returns
    -------
    function
        f(a) -> P(A=a | S=k)
    """
    df = data_all[k]
    X_train = df[FEATURES].to_numpy()
    y_train = df["A"].to_numpy()
    model = get_model(propensity_algo)
    model.fit(X_train, y_train)
    if RCT == True:
        def f(X, a):
            p = model.predict_proba(X)
            p = [0.5] * len(X)
            a = np.atleast_1d(a)
            return p
        return f

    def f(X,a):
        p = model.predict_proba(X)
        a = np.atleast_1d(a)
        return np.clip(p[np.arange(len(p)), a], epsilon, 1 - epsilon)
    return f
  

# =========================================================
# RHO MODEL
# =========================================================
def rho_model(k, data_all, rho_algo,epsilon=EPSILON):
    """
    Estimate P(A | C, L, M, S=k, R=0).

    Model is trained on FEATURES_XM and prediction respects the same feature order.
    """

    df = data_all[k][data_all[k]["R"] == 0]

    X_train = df[FEATURES_XM].to_numpy()
    y_train = df["A"].to_numpy()

    model = get_model(rho_algo)
    model.fit(X_train, y_train)

    def f(X,a):
        p = model.predict_proba(X)
        a = np.atleast_1d(a)
        return np.clip(p[np.arange(len(p)), a], epsilon, 1 - epsilon)
    return f


# =========================================================
# POPULATION MODEL
# =========================================================
def population_model(data_all, population_algo,epsilon=EPSILON):
    """
    Estimate P(S | C, L): probability of belonging to population k.

    Model is multinomial over S, trained on FEATURES and used consistently at prediction time.
    """

    df = pd.concat(
        [d.assign(population=i) for i, d in enumerate(data_all)],
        axis=0
    )

    X_train = df[FEATURES].to_numpy()
    y_train = df["population"].to_numpy()

    model = get_model(population_algo)
    model.fit(X_train, y_train)

  
    def f(X, k):
        """
        Parameters
        ----------
        X : array-like, shape (n, d)
        k : int or array-like
        """
        X = np.asarray(X)
        p = model.predict_proba(X)
        k = np.atleast_1d(k)
        return np.clip(p[np.arange(len(p)), k], epsilon, 1 - epsilon)
    return f

# =========================================================
# TAU MODEL
# =========================================================
def tau_model(data_all, tau_algo,epsilon=EPSILON):
    """
    Estimate P(S | C, L, M) restricted to R=0.

    Multinomial model over population S using FEATURES_XM.
    """

    df = pd.concat(
        [d.assign(population=i) for i, d in enumerate(data_all)],
        axis=0
    )

    df = df[df["R"] == 0]

    X_train = df[FEATURES_XM].to_numpy()
    y_train = df["population"].to_numpy()

    model = get_model(tau_algo)
    model.fit(X_train, y_train)


    def f(X, k):
        """
        Parameters
        ----------
        X : array-like, shape (n, d)
        k : int or array-like
        """
        X = np.asarray(X)
        p = model.predict_proba(X)
        k = np.atleast_1d(k)
        return np.clip(p[np.arange(len(p)), k], epsilon, 1 - epsilon)
    return f


# =========================================================
# MISSINGNESS MODEL (Y)
# =========================================================


def missing_model_y(k, a, data_all, missing_algo = None,epsilon=EPSILON):
    """
    Estimate P(R* = 0 | C, L, M, A=a, S=k).
    """


    df = data_all[k][
        (data_all[k]["R"] == 0) &
        (data_all[k]["A"] == a)
    ]

    X_train = df[FEATURES_XM].to_numpy()
    y_train = df["R_star"].to_numpy()

    unique_classes = np.unique(y_train)

    if missing_algo is None:
        def f(X):
            return np.full(X.shape[0], 1.0)
        return f

    if unique_classes.shape[0] == 1:
        constant_value = 1.0 if unique_classes[0] == 0 else 0.0

        def f(X):
            return np.full(X.shape[0], constant_value)
        return f

    model = get_model(missing_algo)
    model.fit(X_train, y_train)

    def f(X):
        return model.predict_proba(X)[:, 0].ravel()
    return f


# =========================================================
# MISSINGNESS MODEL (M)
# =========================================================
def missing_model_m(k, a, data_all, missing_algo =  None,epsilon=EPSILON):
    """
    Estimate P(R = 0 | C, L, A=a, S=k).

    Model trained and evaluated consistently on FEATURES.
    """

    df = data_all[k][data_all[k]["A"] == a]

    X_train = df[FEATURES].to_numpy()
    y_train = df["R"].to_numpy()

    if missing_algo is None:
        def f(X):
            return np.full(X.shape[0], 1.0)
        return f

    unique_classes = np.unique(y_train)
    if unique_classes.shape[0] == 1:
        constant_value = 1.0 if unique_classes[0] == 0 else 0.0

        def f(X):
            return np.full(X.shape[0], constant_value)

        return f

    model = get_model(missing_algo)
    model.fit(X_train, y_train)

    def f(X):
        return model.predict_proba(X)[:, 0].ravel()
    return f

def lamb(data_k,a, t, pt_algo):
    data_k = data_k[(data_k['A'] == a) & (data_k['T_tilde'] >= t)]
    y_train = (data_k['T_tilde'] == t) * (data_k['delta'] == 1)
    X_train = data_k[FEATURES_XM].to_numpy()
    
    unique_classes = np.unique(y_train)
    if unique_classes.shape[0] == 1:
        constant_value = 1.0 if unique_classes[0] == 1 else 0.0 
        def f(Xm, X=None):
            return np.full(Xm.shape[0], constant_value)
        return f
    model = get_model(pt_algo)
    model.fit(X_train, y_train)
    def f(Xm, X=None):
        return model.predict_proba(Xm)[:, 1].ravel()
    return f


### fit model for P(Ttidlde = t, Delta=0 | C, L, M , A=a, Ttilde>=t)
def g_censur(data_k, a, t, pt_algo):
    data_k = data_k[(data_k['A'] == a) & (data_k['T_tilde'] >= t)  &
    ~((data_k['T_tilde'] == t) & (data_k['delta'] == 1))]
    X_train = data_k[FEATURES_XM].to_numpy()
    y_train = (data_k['T_tilde'] == t) * (data_k['delta'] == 0)
    unique_classes = np.unique(y_train)


    if unique_classes.shape[0] == 1:
        if unique_classes[0] == 0:
            def f(Xm, X=None):
                return np.zeros(Xm.shape[0])
            return f
        else:
            print("t"+str(t))
            raise ValueError("Censoring positivity violation")

    model = get_model(pt_algo)
    model.fit(X_train, y_train)

    def f(Xm, X=None):
        return model.predict_proba(Xm)[:, 1].ravel()
    return f


