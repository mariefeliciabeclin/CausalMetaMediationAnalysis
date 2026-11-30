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

def simu(K=10, n_iter=20):
    N = K * K

    
    A = np.random.normal(0.8, 0.2, size=(K*K, K*K))
    Sigma= A @ A.T/ N
    zeta = 0

    xi_vals = []
    eta_vals = []

    for _ in range(n_iter):
        res = simulate_zeta(K, xi2, eta2, Sigma, zeta)
        xi_vals.append(res["xi^2"])
        eta_vals.append(res["eta^2"])


    return xi_vals, eta_vals 


def simu_low(K=10, n_iter=20):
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
# -----------------------
# Simulations
# -----------------------
# Haute variance
xi10_h, eta10_h = simu(10, n_iter=5000)      # Sigma = A@A.T/N
xi25_h, eta25_h = simu(25, n_iter=5000)

# Faible variance
xi10_l, eta10_l = simu_low(10, n_iter=5000)  # Sigma = A@A.T/(1000*N)
xi25_l, eta25_l = simu_low(25, n_iter=5000)

# -----------------------
# Données
# -----------------------
data = [
    xi10_h, eta10_h, xi25_h, eta25_h,
    xi10_l, eta10_l, xi25_l, eta25_l
]

positions = [1,2,3,4, 6,7,8,9]

labels = [
    r"$\xi^2$", r"$\eta^2$", r"$\xi^2$", r"$\eta^2$",
    r"$\xi^2$", r"$\eta^2$", r"$\xi^2$", r"$\eta^2$"
]

true_values = [
    xi2, eta2, xi2, eta2,
    xi2, eta2, xi2, eta2
]

# -----------------------
# Figure
# -----------------------
fig, ax = plt.subplots(figsize=(12,6))

bp = ax.boxplot(
    data,
    positions=positions,
    widths=0.6,
    patch_artist=True
)

# couleurs
colors = ['lightblue','salmon']*4
for patch, c in zip(bp['boxes'], colors):
    patch.set_facecolor(c)

# valeurs vraies
ax.axhline(xi2, color='blue', ls='--', lw=2, label=r'True $\xi^2$')
ax.axhline(eta2, color='red', ls='--', lw=2, label=r'True $\eta^2$')

# -----------------------
# Biais
# -----------------------
for pos, vals, truth in zip(positions, data, true_values):
    bias = np.mean(vals) - truth

    ax.text(
        pos,
        np.max(vals)+0.05,
        f"Bias\n{bias:.3f}",
        ha='center',
        fontsize=9
    )

# -----------------------
# Axes
# -----------------------
ax.set_xticks([2.5, 7.5])
ax.set_xticklabels([
    "High variance\n(K=10      K=25)",
    "Low variance\n(K=10      K=25)"
])

# petits labels sous chaque boxplot
for p, lab in zip(positions, labels):
    ax.text(p, ax.get_ylim()[0]-0.08, lab,
            ha='center', va='top', fontsize=10)

ax.set_ylabel("Estimate")
ax.set_title(r"Estimates of $\hat{\xi}^2$ and $\hat{\eta}^2$")
ax.legend()

plt.tight_layout()
plt.show()