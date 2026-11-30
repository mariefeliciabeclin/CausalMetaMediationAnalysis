import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_analysis_stp import  heterogeneities_av


xi2  = 1.0
eta2 = 0.5


def simulate_zeta(K, xi2, eta2, Sigma, zeta):
    N = K * K  

    gamma = np.random.normal(0, np.sqrt(xi2), K)
    alpha = np.random.normal(0, np.sqrt(eta2), K)

    eps = np.random.multivariate_normal(
        mean=np.zeros(N),
        cov=Sigma
    ).reshape(K, K)

    Zhat = zeta + gamma[:, None] + alpha[None, :] + eps

    return heterogeneities_av(Zhat, K, K)

def simu(K=10, n_iter=5000):
    N = K * K

    
    A = np.random.normal(0.8, 0.2, size=(K*K, K*K))
    Sigma= A @ A.T/ (1000*N)
    zeta = 0

    xi_vals = []
    eta_vals = []

    for _ in range(n_iter):
        res = simulate_zeta(K, xi2, eta2, Sigma, zeta)
        xi_vals.append(res["xi^2"])
        eta_vals.append(res["eta^2"])


    return xi_vals, eta_vals 

# data
xi10, eta10 = simu(10)
xi25, eta25= simu(25)

xi_data = [xi10, xi25]
eta_data = [eta10, eta25]

labels = ["K=10", "K=25"]


# plot
fig, ax = plt.subplots(figsize=(8, 5))

pos_xi = [1, 4]
pos_eta = [2, 5]

ax.boxplot(xi_data, positions=pos_xi, widths=0.6, patch_artist=False)
ax.boxplot(eta_data, positions=pos_eta, widths=0.6, patch_artist=False)

ax.axhline(y=xi2, color='blue', linestyle='--', linewidth=2)
ax.axhline(y=eta2, color='red', linestyle='--', linewidth=2)

ax.set_xticks([1.5, 4.5])
ax.set_xticklabels(labels)

ax.set_ylabel("Estimation")
ax.set_title(r"$\hat{\xi}^2$ and $\hat{\eta}^2$ low variance")



plt.tight_layout()
plt.show()