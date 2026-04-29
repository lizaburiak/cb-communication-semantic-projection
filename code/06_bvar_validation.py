"""
06_bvar_validation.py
=====================

Load the synthetic VAR data and the true IRFs produced by
synthetic_data.py, then call the EXACT same run_bvar() function used in
05_run_both_bvars.py and check that it recovers the known IRFs.

Inputs (must already exist; produced by synthetic_data.py):
    analysis/data/processed/synthetic_var_data.csv
    analysis/data/processed/synthetic_var_truth.npz

Outputs:
    analysis/paper/methods/figures/bvar_validation.{pdf,png}
"""

import os
import sys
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
os.makedirs(FIG_DIR, exist_ok=True)

DATA_CSV = os.path.join(DATA_DIR, "synthetic_var_data.csv")
TRUTH_NPZ = os.path.join(DATA_DIR, "synthetic_var_truth.npz")

if not os.path.exists(DATA_CSV) or not os.path.exists(TRUTH_NPZ):
    sys.exit(
        "Missing inputs. Run synthetic_data.py first to create:\n"
        f"  {DATA_CSV}\n"
        f"  {TRUTH_NPZ}"
    )


# ---------------------------------------------------------------------
# Import run_bvar() from 05_run_both_bvars.py without executing the
# rest of that script.
# ---------------------------------------------------------------------
def _import_run_bvar():
    src_path = os.path.join(BASE, "05_run_both_bvars.py")
    with open(src_path, "r") as f:
        source = f.read()
    func_start = source.index("def run_bvar(")
    func_lines = source[func_start:].split("\n")
    body = []
    for i, line in enumerate(func_lines):
        if i > 0 and line and not line[0].isspace() and not line.startswith("#"):
            break
        body.append(line)
    func_source = "\n".join(body)

    g = {}
    exec(
        "import os\nimport pandas as pd\nimport numpy as np\n"
        "import pymc as pm\nimport arviz as az\nimport pytensor.tensor as pt\n"
        "import warnings\nwarnings.filterwarnings('ignore')\n",
        g,
    )
    exec(func_source, g)
    return g["run_bvar"]


run_bvar = _import_run_bvar()
print("Imported run_bvar() from 05_run_both_bvars.py")


# ---------------------------------------------------------------------
# 1. Load synthetic data and the saved truth
# ---------------------------------------------------------------------
df = pd.read_csv(DATA_CSV)
truth = np.load(TRUTH_NPZ, allow_pickle=True)

col_names = list(truth["col_names"])
labels = list(truth["labels"])
Phi_true = truth["Phi_true"]
K = int(truth["K"])
p = int(truth["p"])
HORIZON = int(truth["horizon"])

Y_sim = df[col_names].to_numpy()
print(f"Loaded data: T = {Y_sim.shape[0]}, K = {K}, p = {p}, horizon = {HORIZON}")
print(f"True Sent -> e  at h = 6:  {Phi_true[6, 0, 2]:+.4f}")
print(f"True e    -> pi at h = 6:  {Phi_true[6, 1, 0]:+.4f}")


# ---------------------------------------------------------------------
# 2. Run the thesis sampler on the loaded synthetic data
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print("CALLING run_bvar() ON SYNTHETIC DATA")
print("=" * 60)
irfs_est, fevd_est, _, rhat, ess = run_bvar(
    Y_sim, labels, "validation", "diffuse", p=p, draws=3000, tune=1500
)
print(
    f"Returned: {irfs_est.shape[0]} IRF draws  |  R-hat = {rhat:.3f}  |  ESS min = {ess:.0f}"
)


# ---------------------------------------------------------------------
# 3. Coverage check
# ---------------------------------------------------------------------
med = np.median(irfs_est, axis=0)
lo90 = np.percentile(irfs_est, 5, axis=0)
hi90 = np.percentile(irfs_est, 95, axis=0)

n_covered = 0
n_total = 0
for r in range(K):
    for s in range(K):
        for h in range(HORIZON):
            n_total += 1
            if lo90[r, s, h] <= Phi_true[h, r, s] <= hi90[r, s, h]:
                n_covered += 1
coverage = n_covered / n_total * 100.0


# ---------------------------------------------------------------------
# 4. Plot
# ---------------------------------------------------------------------
h_range = np.arange(HORIZON)
fig, axes = plt.subplots(K, K, figsize=(14, 12))
for r in range(K):
    for s in range(K):
        ax = axes[r, s]
        ax.plot(h_range, Phi_true[:, r, s], "r-", linewidth=2.5, label="True", zorder=5)
        ax.fill_between(
            h_range, lo90[r, s], hi90[r, s], alpha=0.25, color="#2471a3", label="90% CI"
        )
        ax.plot(h_range, med[r, s], "b--", linewidth=1.5, label="Median")
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.5)
        ax.grid(alpha=0.2)
        if r == 0:
            ax.set_title(f"Shock: {labels[s]}", fontsize=10, fontweight="bold")
        if s == 0:
            ax.set_ylabel(f"Resp: {labels[r]}", fontsize=9)
        if r == K - 1:
            ax.set_xlabel("Months", fontsize=9)
axes[0, 0].legend(fontsize=8, loc="upper right")
plt.suptitle(
    f"BVAR validation: True (red) vs Estimated (blue) IRFs\n"
    f"90% CI coverage = {coverage:.1f}%  ({n_covered}/{n_total} points)",
    fontsize=12,
)
plt.tight_layout()
fig_pdf = os.path.join(FIG_DIR, "bvar_validation.pdf")
fig_png = os.path.join(FIG_DIR, "bvar_validation.png")
plt.savefig(fig_pdf, dpi=300, bbox_inches="tight")
plt.savefig(fig_png, dpi=300, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print(f"RESULT: 90% CI coverage = {coverage:.1f}%  ({n_covered}/{n_total})")
print("=" * 60)
verdict = "PASS" if coverage >= 85 else "FAIL"
print(f"{verdict} -- coverage at or above 85% means the sampler recovers the true IRFs.")

print(f"\n{'IRF':25s} {'True':>10s} {'Median':>10s} {'90% low':>10s} {'90% hi':>10s} {'ok':>4s}")
print("-" * 75)
checks = [
    ("Sent -> e,  h=0",  0, 2, 0),
    ("Sent -> e,  h=6",  0, 2, 6),
    ("Sent -> e,  h=12", 0, 2, 12),
    ("e    -> pi, h=0",  1, 0, 0),
    ("e    -> pi, h=6",  1, 0, 6),
    ("e    -> pi, h=12", 1, 0, 12),
    ("Sent -> pi, h=6",  1, 2, 6),
    ("pi   -> e,  h=6",  0, 1, 6),
]
for name, r, s, h in checks:
    t = Phi_true[h, r, s]
    m = med[r, s, h]
    lo = lo90[r, s, h]
    hi = hi90[r, s, h]
    ok = "yes" if lo <= t <= hi else "NO"
    print(f"{name:25s} {t:+10.4f} {m:+10.4f} {lo:+10.4f} {hi:+10.4f} {ok:>4s}")

print(f"\nArtefacts:")
print(f"  data:  {DATA_CSV}")
print(f"  truth: {TRUTH_NPZ}")
print(f"  fig:   {fig_pdf}")
print(f"  fig:   {fig_png}")
print("\nDone.")
