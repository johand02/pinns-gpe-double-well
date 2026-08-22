"""
07_hyperparameter_sensitivity.py
================================
Brief sensitivity study of the hybrid PINN for the Gaussian double well
(Vb=12) at two representative couplings, g = -1 (self-trapped branch) and
g = +1 (symmetric branch).

Scans:
  * collocation points N in {100, 200, 300, 500}
  * hidden width in {32, 40, 64} with 2 hidden layers
  * depth in {2, 3} hidden layers at width 40
  * sigmoid steepness alpha in {6, 15}
  * symmetry weight amplitude w0 in {1, 10, 50} (g=+1 only)

The reference configuration matches the production pipeline
(scripts/01_train_hybrid_pinn.py): N=500, width 40, depth 2, alpha=15,
w0=10, L-BFGS 1500. Each configuration uses the same restart protocol as
the main pipeline: 3 restarts, retaining max |Z| on the asymmetric branch
(g<0) and min residual on the symmetric branch (g>=0). Configurations are
parallelised across the available CPU cores.

Reports, for each configuration, the residual, normalisation and symmetry
loss components, the weighted total loss, the population imbalance Z, and
the relative error of the post-hoc chemical potential against the spectral
ITE reference. Output: data/sensitivity_results.csv
"""

import os
import csv
import time
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

torch.set_default_dtype(torch.float64)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))

VB = 12.0
SIG = 1.5
X_MIN, X_MAX = -4.2, 4.2
ADAM_E, LBFGS_E = 1500, 1500
W_RES, W_NORM = 1.0, 250.0
E_GUESS = 2.0
N_RESTARTS = 3
MU_INITS = [2.0, 2.1, 2.2]
SEEDS = [42, 55, 68]
N_REF = 500

# ITE reference chemical potentials (computed with the repo's ITE solver)
MU_ITE = {-1.0: 4.230001563990414, 1.0: 5.115519804943689}


def get_potential(x):
    return 0.5 * x**2 + VB * torch.exp(-(x / SIG) ** 2)


class PINN(nn.Module):
    def __init__(self, g_val, width=40, depth=2, E_init=E_GUESS):
        super().__init__()
        layers = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.E = nn.Parameter(torch.tensor([E_init], dtype=torch.float64), requires_grad=True)
        self.g_val = g_val
        self.well_center = 2.3
        if g_val < 0:
            self.amplitude = 0.35 if g_val >= -1.2 else 0.1
        else:
            self.amplitude = 0.0

    def forward(self, x):
        base = (X_MAX**2 - x**2) * self.net(x)
        if self.amplitude > 0:
            return base + self.amplitude * torch.exp(-(x - self.well_center) ** 2 / 1.0)
        return base


def loss_fn(model, x_col, g, w_sym=0.0):
    x_col = x_col.clone().detach().requires_grad_(True)
    psi = model(x_col)
    dpsi = torch.autograd.grad(psi, x_col, grad_outputs=torch.ones_like(psi),
                               create_graph=True, retain_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi, x_col, grad_outputs=torch.ones_like(dpsi),
                                create_graph=True, retain_graph=True)[0]
    v = get_potential(x_col)
    residual = -0.5 * d2psi + v * psi - model.E * psi + g * torch.abs(psi) ** 2 * psi
    l_res = torch.mean(residual**2)
    dl = X_MAX - X_MIN
    l_norm = (torch.sum(psi**2) * (dl / (len(x_col) - 1)) - 1.0) ** 2
    n2 = len(x_col) // 2
    l_sym = torch.mean((psi[:n2].flip(0) - psi[-n2:]) ** 2) if w_sym > 0 else torch.tensor(0.0)
    return W_RES * l_res + W_NORM * l_norm + w_sym * l_sym, l_res, l_norm, l_sym


def compute_mu_posthoc(model, x_col, g):
    x_col = x_col.clone().detach().requires_grad_(True)
    psi = model(x_col)
    dpsi = torch.autograd.grad(psi, x_col, grad_outputs=torch.ones_like(psi),
                               create_graph=True, retain_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi, x_col, grad_outputs=torch.ones_like(dpsi),
                                create_graph=True, retain_graph=True)[0]
    v = get_potential(x_col)
    H_psi = -0.5 * d2psi + v * psi + g * torch.abs(psi) ** 2 * psi
    dx = (X_MAX - X_MIN) / (len(x_col) - 1)
    return torch.sum(psi * H_psi) * dx


def compute_Z(psi_arr):
    x_arr = np.linspace(X_MIN, X_MAX, len(psi_arr))
    dx = x_arr[1] - x_arr[0]
    nl = np.sum(psi_arr[x_arr < 0] ** 2) * dx
    nr = np.sum(psi_arr[x_arr > 0] ** 2) * dx
    return (nl - nr) / (nl + nr + 1e-12)


def _single_restart(g, n_points, width, depth, alpha, w0, mu_init, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    w_sym = w0 / (1.0 + np.exp(-alpha * g))
    model = PINN(g, width=width, depth=depth, E_init=mu_init)
    x_col = torch.linspace(X_MIN, X_MAX, n_points).view(-1, 1)

    opt = optim.Adam([{'params': model.net.parameters(), 'lr': 1e-3},
                      {'params': [model.E], 'lr': 1e-3}])
    for _ in range(ADAM_E):
        opt.zero_grad()
        L, _, _, _ = loss_fn(model, x_col, g, w_sym)
        L.backward()
        opt.step()

    opt2 = optim.LBFGS(model.parameters(), lr=1.0, max_iter=LBFGS_E,
                       max_eval=LBFGS_E * 2, history_size=100,
                       line_search_fn="strong_wolfe")

    def closure():
        opt2.zero_grad()
        L, _, _, _ = loss_fn(model, x_col, g, w_sym)
        L.backward()
        return L
    opt2.step(closure)

    _, l_res, l_norm, l_sym = loss_fn(model, x_col, g, w_sym)
    total = W_RES * l_res + W_NORM * l_norm + w_sym * l_sym
    mu_post = compute_mu_posthoc(model, x_col, g).item()
    x_dense = torch.linspace(X_MIN, X_MAX, 1000).view(-1, 1)
    model.eval()
    with torch.no_grad():
        psi = model(x_dense).numpy().flatten()
    Z = compute_Z(psi)
    return l_res.item(), l_norm.item(), l_sym.item(), total.item(), Z, mu_post


def train_config(args):
    g, n_points, width, depth, alpha, w0 = args
    restarts = []
    for mu_init, seed in zip(MU_INITS, SEEDS):
        restarts.append(_single_restart(g, n_points, width, depth, alpha, w0, mu_init, seed))
    if g < 0:
        best = max(restarts, key=lambda r: abs(r[4]))     # max |Z| (self-trapped)
    else:
        best = min(restarts, key=lambda r: r[0])          # min residual (symmetric)
    l_res, l_norm, l_sym, total, Z, mu_post = best
    rel_mu = abs(mu_post - MU_ITE[g]) / MU_ITE[g]
    return {
        "g": g, "L_res": l_res, "L_norm": l_norm, "L_sym": l_sym,
        "L_total": total, "Z": Z, "mu_post": mu_post,
        "rel_mu_pct": rel_mu * 100.0,
    }


def main():
    grid = {
        "N": {"v": [100, 200, 300, 500], "kw": lambda v: dict(n_points=v, width=40, depth=2)},
        "width": {"v": [32, 40, 64], "kw": lambda v: dict(n_points=N_REF, width=v, depth=2)},
        "depth": {"v": [2, 3], "kw": lambda v: dict(n_points=N_REF, width=40, depth=v)},
        "alpha": {"v": [6, 15], "kw": lambda v: dict(n_points=N_REF, width=40, depth=2, alpha=v)},
        "w0": {"v": [1, 10, 50], "kw": lambda v: dict(n_points=N_REF, width=40, depth=2, w0=v)},
    }

    jobs = []
    for g in [-1.0, 1.0]:
        for name, spec in grid.items():
            for v in spec["v"]:
                kw = spec["kw"](v)
                kw.setdefault("alpha", 15)
                kw.setdefault("w0", 10)
                jobs.append((g, kw["n_points"], kw["width"], kw["depth"],
                             kw["alpha"], kw["w0"], name, v))

    n_workers = min(8, mp.cpu_count())
    print(f"[INFO] {len(jobs)} configuraciones, {n_workers} workers", flush=True)
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        results = pool.map(train_config, [j[:-2] for j in jobs], chunksize=1)

    rows = []
    for j, res in zip(jobs, results):
        _, _, _, _, _, _, name, v = j
        row = {"g": res["g"], "param": name, "value": v}
        row.update(res)
        rows.append(row)
        print(f"g={res['g']:+4.1f} {name:6s}={v:5}  L_res={res['L_res']:.4e}  "
              f"L_norm={res['L_norm']:.3e}  L_sym={res['L_sym']:.3e}  "
              f"L_tot={res['L_total']:.4e}  Z={res['Z']:+.4f}  rel_mu={res['rel_mu_pct']:6.2f}%",
              flush=True)

    out = os.path.join(DATA_DIR, "sensitivity_results.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[ÉXITO] Resultados guardados en {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()