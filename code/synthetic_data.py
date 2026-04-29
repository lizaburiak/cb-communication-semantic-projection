"""
synthetic_data.py
=================

Self-contained synthetic VAR(2) generator and TRUE-IRF builder.

This file does NOT import anything from the rest of the thesis code:
data, innovations and impulse responses are all computed here from
scratch. That way, 05_run_both_bvars.py on the synthetic data is an
independent implementation check.

Key design choices:
    * The 3 "interesting" variables (expectations, inflation, sentiment)
      follow a VAR(2) with known coefficients A1, A2 and a known
      lower-triangular Cholesky factor C, so that
            Sigma = C @ C.T
      and the SAME C (in the SAME ordering) drives both the simulation
      and the structural IRFs.
    * The output CSV uses the SAME column names as the real dataset
      (`combined_dataset.csv`), so 05_run_both_bvars.py can be run on
      it just by changing the data path (or setting BVAR_DATA=synthetic).
    * The 5 additional controls required by the 8-variable baseline
      spec are filled with independent AR(1) noise — they are irrelevant
      by construction and the BVAR should shrink their coefficients
      toward zero.

Outputs:
    analysis/data/processed/synthetic_combined_dataset.csv
        T x (1 + 8) panel with columns matching the real dataset:
        date, rem_12, cpi_yoy, semantic_projection,
        policy_rate, blue_gap, d_monetary_base, d_fx, fiscal_balance_z.

    analysis/data/processed/synthetic_var_truth.npz
        Phi_true : (HORIZON, 3, 3) true Cholesky IRFs for the 3-var core
        A0, A1, A2, C, Sigma : true DGP parameters
        K_core, p, horizon, seed, T : scalars
        col_names_core, labels_core : labels for the 3-var core
        core_order : names of the 3 core columns in DGP ordering

    analysis/paper/methods/figures/synthetic_true_irfs.{pdf,png}
        3x3 plot of the true IRFs (red).

Usage:
    python3 synthetic_data.py              # default seed = 42
    SEED=123 python3 synthetic_data.py     # override seed
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["mathtext.fontset"] = "cm"
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, "..", "..", ".."))
DATA_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(BASE, "..", "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SEED = int(os.environ.get("SEED", 42))
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------
# 1. True 3-variable DGP
#    Variable ordering (matches the thesis Cholesky ordering):
#       0 = expectations e_t        (written to column `rem_12`)
#       1 = inflation pi_t          (written to column `cpi_yoy`)
#       2 = Sentiment               (written to column `semantic_projection`)
# ---------------------------------------------------------------------
K_core = 3
p = 2
T_sim = 100
BURN_IN = 100
HORIZON = 24

A0 = np.array([0.0, 0.0, 0.0])

A1 = np.array(
    [
        [0.70, 0.00, -0.15],   # e_t  <- e, pi, Sent
        [0.20, 0.60,  0.00],   # pi_t
        [0.00, 0.00,  0.50],   # Sent_t
    ]
)

A2 = np.array(
    [
        [0.10, 0.00, 0.00],
        [0.05, 0.15, 0.00],
        [0.00, 0.00, 0.10],
    ]
)

# Lower-triangular Cholesky factor of the innovation covariance.
# Diagonal = std of the orthogonalised structural shocks.
C = np.array(
    [
        [ 0.20,  0.00,  0.00],
        [ 0.03,  0.17,  0.00],
        [-0.02,  0.01,  0.22],
    ]
)

Sigma = C @ C.T  # implied reduced-form covariance

core_labels = [r"$e_t$", r"$\pi_t$", "Sentiment"]
core_cols = ["rem_12", "cpi_yoy", "semantic_projection"]


# ---------------------------------------------------------------------
# 2. Simulate the core 3-variable VAR(2)
#    u_t = C @ eps_t,  eps_t ~ N(0, I_3)
# ---------------------------------------------------------------------
def simulate_core(A0, A1, A2, C, T, burn_in, p, rng):
    K = A0.shape[0]
    eps = rng.standard_normal((T + burn_in, K))
    u = eps @ C.T
    Y = np.zeros((T + burn_in, K))
    for t in range(p, T + burn_in):
        Y[t] = A0 + A1 @ Y[t - 1] + A2 @ Y[t - 2] + u[t]
    return Y[burn_in:]


Y_core = simulate_core(A0, A1, A2, C, T_sim, BURN_IN, p, rng)


# ---------------------------------------------------------------------
# 3. True Cholesky-orthogonalised IRFs (independent implementation)
#    Phi[0] = C
#    Phi[h] = sum_{k=1..min(h,p)} A_k @ Phi[h-k]
# ---------------------------------------------------------------------
def true_irfs(A1, A2, C, horizon, p):
    K = C.shape[0]
    A_lags = [A1, A2][:p]
    Phi = np.zeros((horizon, K, K))
    Phi[0] = C
    for h in range(1, horizon):
        for k in range(1, min(h, p) + 1):
            Phi[h] += A_lags[k - 1] @ Phi[h - k]
    return Phi


Phi_true = true_irfs(A1, A2, C, HORIZON, p)


# ---------------------------------------------------------------------
# 4. Build a CSV with the SAME column names as combined_dataset.csv,
#    so 05_run_both_bvars.py can run on it unchanged (just swap the
#    path). The 5 extra control variables needed by the 8-variable
#    baseline spec are filled with independent AR(1) noise — by
#    construction they are irrelevant to the DGP.
# ---------------------------------------------------------------------
control_cols = ["policy_rate", "blue_gap", "d_monetary_base", "d_fx", "fiscal_balance_z"]


def ar1_noise(T, phi, sigma, rng):
    x = np.zeros(T)
    e = rng.normal(0.0, sigma, size=T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


# Noise specs: (phi, sigma). Small values so that on standardised-ish
# scales the controls look realistic but carry no information about the
# core block.
noise_spec = {
    "policy_rate":     (0.90, 2.0),
    "blue_gap":        (0.80, 5.0),
    "d_monetary_base": (0.10, 0.03),
    "d_fx":            (0.10, 0.03),
    "fiscal_balance_z":(0.70, 0.5),
}

data = {
    "date": pd.date_range("1983-01-01", periods=T_sim, freq="MS"),
    "rem_12":              Y_core[:, 0],
    "cpi_yoy":             Y_core[:, 1],
    "semantic_projection": Y_core[:, 2],
}
for col in control_cols:
    phi, sigma = noise_spec[col]
    data[col] = ar1_noise(T_sim, phi, sigma, rng)

df_sim = pd.DataFrame(data)
csv_path = os.path.join(DATA_DIR, "synthetic_combined_dataset.csv")
df_sim.to_csv(csv_path, index=False)

truth_path = os.path.join(DATA_DIR, "synthetic_var_truth.npz")
np.savez(
    truth_path,
    Phi_true=Phi_true,
    A0=A0, A1=A1, A2=A2,
    C=C, Sigma=Sigma,
    K_core=K_core, p=p, horizon=HORIZON, seed=SEED, T=T_sim,
    col_names_core=np.array(core_cols),
    labels_core=np.array(core_labels),
    core_order=np.array(core_cols),
)

print(f"Simulated T = {T_sim}, K_core = {K_core}")
print(f"Saved synthetic dataset -> {csv_path}")
print(f"  Columns: {list(df_sim.columns)}")
print(f"Saved truth -> {truth_path}")
print(f"  Sigma diag (var) = {np.diag(Sigma).round(4).tolist()}")
print(f"  True Phi[6] (Sent -> e)  = {Phi_true[6, 0, 2]:+.4f}")
print(f"  True Phi[6] (e    -> pi) = {Phi_true[6, 1, 0]:+.4f}")


# ---------------------------------------------------------------------
# 5. Plot the TRUE IRFs (3x3 grid), in the same layout as the thesis
#    BVAR IRF plots, so the picture can be compared visually against
#    bvar_irfs_simple.{png,pdf} produced by 05_run_both_bvars.py.
# ---------------------------------------------------------------------
h_range = np.arange(HORIZON)
fig, axes = plt.subplots(K_core, K_core, figsize=(12, 10))
for resp in range(K_core):
    for shock in range(K_core):
        ax = axes[resp, shock]
        ax.plot(h_range, Phi_true[:, resp, shock],
                color="#c0392b", linewidth=2.2)
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.7)
        ax.grid(alpha=0.3)
        if resp == 0:
            ax.set_title(f"Shock: {core_labels[shock]}", fontsize=10, fontweight="bold")
        if shock == 0:
            ax.set_ylabel(f"Resp: {core_labels[resp]}", fontsize=9)
        if resp == K_core - 1:
            ax.set_xlabel("Months", fontsize=9)

plt.suptitle(
    f"True IRFs (synthetic DGP, VAR({p}), T = {T_sim}, seed = {SEED})\n"
    f"Cholesky orthogonalisation with the same C used in the simulation",
    fontsize=11,
)
plt.tight_layout()
fig_pdf = os.path.join(FIG_DIR, "synthetic_true_irfs.pdf")
fig_png = os.path.join(FIG_DIR, "synthetic_true_irfs.png")
plt.savefig(fig_pdf, dpi=300, bbox_inches="tight")
plt.savefig(fig_png, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved truth figure -> {fig_png}")
print("\nDone. Now run:  BVAR_DATA=synthetic python3 05_run_both_bvars.py")
