import numpy as np






def decompositions(t, K,P):
    """
    Compute different variance decompositions of a 5x5 matrix t.

    Returns a dictionary with:
    - v_k : within-column variance (mean of variances of each column)  xi^2
    - v_p : between-column variance (variance of column means)  eta^2
    - w_k : between-row variance (variance of row means)  xi^2
    - w_p : within-row variance (mean of variances of each row) eta^2
    - diff_k : difference between within-column and between-row variance
    - diff_p : difference between between-column and within-row variance
    """
    return {
        "v_k": np.sqrt(ev1(t,K=K, P=P)) ,                     # within columns
        "v_p": np.sqrt(ve1(t,K=K, P=P)),                     # between columns
        "w_k": np.sqrt(ve2(t,K=K,P=P)),                     # between rows
        "w_p": np.sqrt(ev2(t,K=K, P=P)),                     # within rows
        "diff_k": np.sqrt(ev1(t,K=K, P=P))  - np.sqrt(ve2(t,K=K,P=P)),
        "diff_p": np.sqrt(ve1(t,K=K, P=P)) -np.sqrt(ev2(t,K=K, P=P))
    }



#def heterogeneities_av(res,K,P):
    #t = np.array(res).reshape(K,P)
    #return { "eta^2" : 0.5*(ve1(t,K=K, P=P) + ev2(t,K=K, P=P)), "xi^2" :0.5*(ve2(t,K=K, P=P) +ev1(t,K=K, P=P)) }

def interaction(res,K,P):
    t = np.array(res).reshape(K,P)

    m = np.mean(t)

    return np.mean([(t[k, p] - theta_k(t, k, P) - theta_p(t, p, K) + m)**2 for k in range(K) for p in range(P)])

   
def heterogeneities(res,K,P):
    t = np.array(res).reshape(K,P)

    return { "eta^2" : ve1(t,K=K, P=P) , "xi^2" :ve2(t,K=K, P=P), "interaction": interaction(res,K,P)}



#def heterogeneities_1(res,K,P):
#    t = np.array(res).reshape(K,P)
#    return { "eta^2" : ve1(t,K=K, P=P) , "xi^2" :ev1(t,K=K, P=P) }


#def heterogeneities_2(res,K,P):
#    t = np.array(res).reshape(K,P)
#    return { "eta^2" :ev2(t,K=K, P=P), "xi^2" :ve2(t,K=K, P=P)  }


#def heterogeneities_diff(res,K,P):
#    t = np.array(res).reshape(K,P)
#    return { "eta^2" :ev2(t,K=K, P=P)-ve1(t,K=K, P=P), "xi^2" :ve2(t,K=K, P=P)-ev1(t,K=K, P=P)  }

#def summary_stat_inv_var(res, var, K,P):
#    p1 = np.ones((P, P))
#    k1 = np.ones((K, K))
#    kp1 = np.array([1]*(K*P))
#    Ip = np.eye(P)
#    Ik = np.eye(K)
#    t = np.array(res).reshape(K,P)
#    het = heterogeneities(res=res, K=K, P=P)
#    eta2= het['eta^2']
#    xi2 = het['xi^2']
#    V = xi2 * np.kron(Ik, p1) + eta2 * np.kron(Ip, k1) + var
#    variance = 1/np.dot((np.dot(np.transpose(kp1), np.linalg.inv(V))), kp1)
#    r = np.dot(np.dot(kp1,np.linalg.inv(V)),res) * variance
#    return dict({'res' : r, 'var': variance})

import numpy as np

def summary_average(zeta_hat, V_hat,n):
    zeta_hat = np.asarray(zeta_hat, dtype=float)
    V_hat = np.asarray(V_hat, dtype=float)
    KP = len(zeta_hat)
    print(KP)
    zeta_avg = np.mean(zeta_hat)
    var_zeta_avg = np.sum(V_hat) / ( n*(KP ** 2))
    


    return {"Zeta" : zeta_avg, "V": var_zeta_avg}


def summary_average(zeta_hat, V_hat, n):
    zeta_hat = np.asarray(zeta_hat, dtype=float)
    V_hat = np.asarray(V_hat, dtype=float)
    KP = len(zeta_hat)
    print(KP)
    zeta_avg = np.mean(zeta_hat)
    var_zeta_avg = np.sum(V_hat) / (n * (KP ** 2))

    return {"Zeta": zeta_avg, "V": var_zeta_avg}



def summary_stat(res, K,P):
    t = res.reshape(K,P)
    return np.mean(t)

    


def theta_p(t, p, K):
    """
    Mean of column p.

    Parameters:
    - t : 5x5 array-like matrix
    - p : column index

    Returns:
    - mean of values in column p
    """
    return np.mean([t[k, p] for k in range(K)])


def var_p(t, p, K):
    """
    Variance of column p.

    Returns:
    - variance within column p
    """
    return np.var([t[k, p] for k in range(K)], ddof=0)


def theta_k(t, k,P):
    """
    Mean of row k.

    Returns:
    - mean of values in row k
    """
    return np.mean([t[k, p] for p in range(P)])


def var_k(t, k, P):
    """
    Variance of row k.

    Returns:
    - variance within row k
    """
    return np.var([t[k, p] for p in range(P)], ddof=0)


def ve1(t,K, P):
    """
    Variance of column means.

    Interpretation:
    - measures variability between columns (between-group variance)
    """
    return np.var([theta_p(t, p, K) for p in range(P)], ddof=0)


def ev1(t, K, P):
    """
    Mean of column variances.

    Interpretation:
    - measures variability within columns (within-group variance)
    """
    return np.mean([var_p(t, p, K) for p in range(P)])


def ve2(t, K, P):
    """
    Variance of row means.

    Interpretation:
    - measures variability between rows
    """
    return np.var([theta_k(t, k, P) for k in range(K)], ddof=0)


def ev2(t, K, P):
    """
    Mean of row variances.

    Interpretation:
    - measures variability within rows
    """
    return np.mean([var_k(t, k, P) for k in range(K)])