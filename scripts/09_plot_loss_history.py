"""
09_plot_loss_history.py
=======================
Real training-loss history figure (fig1) for the manuscript.

Reads the per-epoch loss histories saved by scripts/01_train_hybrid_pinn.py
(data/loss_history_g{g}.npy; columns: epoch, L_total, L_res, L_norm, L_sym)
for the representative couplings g=-1 (self-trapped branch) and g=+1
(symmetric branch), and plots the weighted total loss and its components
versus the training epoch across both the Adam and the L-BFGS stages.

Output: paper/figures/fig1.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))
FIG_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "paper", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

ADAM_E = 1500

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 200,
})


def load_history(g):
    path = os.path.join(DATA_DIR, f"loss_history_g{g:g}.npy")
    return np.load(path)


def main():
    g_pos = 1.0
    g_neg = -1.0

    h_pos = load_history(g_pos)
    h_neg = load_history(g_neg)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    # Positive g: regularised symmetric branch (w_sym ~ 10)
    ax.semilogy(h_pos[:, 0], h_pos[:, 1], color="black", lw=1.6,
                label=r"$g = +1$: $L_{\rm tot}$ (symmetric branch)")
    # Negative g: free self-trapped branch (w_sym ~ 0)
    ax.semilogy(h_neg[:, 0], h_neg[:, 1], color="0.3", ls="--", lw=1.6,
                label=r"$g = -1$: $L_{\rm tot}$ (self-trapped branch)")

    # Adam / L-BFGS stage boundary
    ax.axvline(ADAM_E, color="0.6", ls="-.", lw=0.8)
    ax.text(ADAM_E + 20, ax.get_ylim()[0], "Adam  $\\rightarrow$  L-BFGS",
            fontsize=8, va="bottom", color="0.3")

    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Total loss  $L_{\rm tot}$ (log scale)")
    ax.set_xlim(h_neg[0, 0], h_neg[-1, 0])
    ax.grid(True, ls=":", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    out = os.path.join(FIG_DIR, "fig1.png")
    plt.tight_layout()
    fig.savefig(out, dpi=300)
    # Guardar también versión vectorial EPS para el editor
    eps_out = os.path.join(FIG_DIR.replace("figures", "figures_eps"), "fig1.eps")
    plt.savefig(eps_out, format="eps")
    print(f"[OK] Figura de convergencia real guardada en {out}")


if __name__ == "__main__":
    main()