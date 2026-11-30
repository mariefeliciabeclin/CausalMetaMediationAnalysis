import numpy as np
from src.config import FEATURES, EPSILON, MODEL_REGISTRY


def expit(x):
    """Sigmoid function."""
    return 1 / (1 + np.exp(-x))


def get_X(df, features=FEATURES):
    """Extract design matrix from dataframe."""
    return df[features].to_numpy()


def clip01(p, eps=EPSILON):
    """Clip probabilities to avoid numerical issues."""
    return np.clip(p, eps, 1 - eps)


def get_model(algo: str):
    """Instantiate model from registry."""
    try:
        return MODEL_REGISTRY[algo]()
    except KeyError:
        raise ValueError(f"Unknown model: {algo}")
    

def find_bracket(func, start=-10, end=10, step=1):
    x_vals = np.arange(start, end + step, step)
    f_prev = func(x_vals[0])
    for x in x_vals[1:]:
        f_curr = func(x)
        # Look for a sign change
        if f_prev * f_curr < 0:
            return (x - step, x)
        f_prev = f_curr
    new_start, new_end = start * 2, end * 2
    print(f"No sign change found in [{start}, {end}]. Expanding to [{new_start}, {new_end}]...")
    return find_bracket(func, start=new_start, end=new_end, step=step)




def create_missing_ind(data):
    if 'R' not in data.columns:
        data.insert(0, 'R', 0)
    if 'R_star' not in data.columns:
        data.insert(0, 'R_star', 0)
    return data

def create_missing_ind_all(data_all):
    return [create_missing_ind(data) for data in data_all]

def make_S(lamb_i, tsize):
    def S(xm, x=None):
        res = np.ones(len(xm))
        for t in range(1, tsize+1):
            res *= (1 - lamb_i[t - 1](xm, x))
        return res
    return S



