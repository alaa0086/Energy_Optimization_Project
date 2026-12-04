import os
import sys
import importlib
import numpy as np
import pandas as pd
import cvxpy as cp


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)
load_energy_data = importlib.import_module("1_data_loader").load_energy_data

# absolute path so it works from any working directory
data = load_energy_data(os.path.join(BASE_DIR, "data", "energy_dataset.csv"))

OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

p = data["p"]                  # hourly price p_t (must be >= 0)
x_orig = data["x_orig"]        # original consumption
T = len(p)

X_MIN = data["x_min"]          # 0.4
X_MAX = data["x_max"]          # 4.0
E_TOTAL = data["E_total"]      # ~56.51 kWh

assert np.all(p >= 0), "Prices must be non-negative to keep p_t * h(x_t) convex"
assert X_MIN * T <= E_TOTAL <= X_MAX * T, "Problem is infeasible"


# Convex PWL tiered pricing
def h(x):
    """Convex piecewise-linear tiered pricing (elementwise max of 3 affine functions)."""
    return cp.maximum(x, 1.5 * x - 0.75, 2.2 * x - 2.5)


x = cp.Variable(T, name="x")
cost = p @ h(x)
constraints = [
    x >= X_MIN,
    x <= X_MAX,
    cp.sum(x) == E_TOTAL,
]
problem = cp.Problem(cp.Minimize(cost), constraints)


# Verify convexity (DCP) and solve
print("=" * 60)
print("STAGE 3: RESTORED CONVEXITY (Piecewise Linear)")
print("=" * 60)
print("problem.is_dcp()  :", problem.is_dcp())    # expected True
print("problem.is_dpp()  :", problem.is_dpp())

problem.solve()
print("Solver status     :", problem.status)
print(f"Optimal cost (PWL): ${problem.value:.2f}")      # expects ~ $11.23


# Results
x_opt = x.value
baseline_linear_cost = float(p @ x_orig)      # baseline: original schedule, linear price
pwl_cost_of_original = float(p @ np.maximum.reduce(
    [x_orig, 1.5 * x_orig - 0.75, 2.2 * x_orig - 2.5]))

print(f"Baseline cost (original load, linear)  : ${baseline_linear_cost:.2f}")
print(f"Original load priced with PWL tiers    : ${pwl_cost_of_original:.2f}")
print(f"Optimized cost (PWL)                   : ${problem.value:.2f}")
print(f"Total energy check  sum(x) = {x_opt.sum():.2f} kWh (target {E_TOTAL:.2f})")

res = pd.DataFrame({
    "Hour": np.arange(T),
    "Price": p,
    "Original_kWh": x_orig,
    "Restored_PWL_kWh": x_opt,
})
print("\nOptimal hourly schedule:")
print(res.round(3).to_string(index=False))


res.to_csv(os.path.join(OUT_DIR, "restored_pwl_schedule.csv"), index=False)
print("\nSaved:", os.path.join(OUT_DIR, "restored_pwl_schedule.csv"))
