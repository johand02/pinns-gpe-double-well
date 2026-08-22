"""
04_compute_observables.py
=========================
Two-mode model parameters vs barrier height V_b at g = 10 from the FULL GPE
eigenstates computed with Crank-Nicolson ITE + parity constraints
(source data: method_1/ananikian/resultados/scf_params_ite.csv).

Produces paper/figures/fig4.png (2K, B, Delta_gamma vs V_b) consistent with
the manuscript's Sec. "Two-mode model".
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "paper", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

SRC_CSV = "/home/johan-pc/Documentos/Proyectos/phys_/PINNs/method_1/ananikian/resultados/scf_params_ite.csv"

# Fallback hardcoded data (exact copy of the CSV) so the script is self-contained
FALLBACK = """Vb,g,gamma_pp,gamma_mm,gamma_pm,K,twoK,B,Delta_gamma
1.0,10.0,0.37802064066521074,0.013175225153451556,0.00048699086265916944,-0.3337725559254735,-0.667545111850947,-0.6724150204775386,-0.3648454155117592
2.0,10.0,0.3598446369902214,0.009915696892224823,-0.0020195067698270106,-0.23398315428305672,-0.46796630856611343,-0.4477712408678433,-0.3499289400979966
4.0,10.0,0.3460555971774597,0.00430874734545304,-0.005233045352641878,-0.07549482415951501,-0.15098964831903003,-0.09865919479261125,-0.34174684983200665
6.0,10.0,0.3615686951227528,0.0009972007384166665,-0.004539120461810488,-0.0007875794492706173,-0.0015751588985412346,0.04381604571956364,-0.3605714943843361
8.0,10.0,0.38828400235880756,8.497132720041503e-05,-0.0017841173265212642,0.0063501544534804825,0.012700308906960965,0.030541482172173607,-0.38819903103160713
10.0,10.0,0.4079283286163847,3.955854144622698e-06,-0.00043899813691366277,0.001932691539514897,0.003865383079029794,0.008255364448166422,-0.4079243727622401
12.0,10.0,0.4210145794534795,1.8509790890023865e-07,-0.00010142247266816808,0.0004683279339134981,0.0009366558678269962,0.001950880594508677,-0.4210143943555706
"""


def load_data():
    if os.path.exists(SRC_CSV):
        data = np.genfromtxt(SRC_CSV, delimiter=",", names=True)
        return data["Vb"], data["twoK"], data["B"], data["Delta_gamma"]
    import io
    data = np.genfromtxt(io.StringIO(FALLBACK), delimiter=",", names=True)
    return data["Vb"], data["twoK"], data["B"], data["Delta_gamma"]


def main():
    V_b, two_K, B, delta_gamma = load_data()

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 200,
    })

    fig, ax1 = plt.subplots(figsize=(6.5, 4.5))

    ax1.plot(V_b, two_K, color="black", marker="s", ms=7, lw=1.8, label=r"$2K$")
    ax1.plot(V_b, B, color="black", marker="o", ms=7, ls="--", lw=1.8,
             markerfacecolor="white", label=r"$B$")
    ax1.set_xlabel(r"$V_b$")
    ax1.set_ylabel(r"$2K, \ B$")
    ax1.grid(True, ls=":", alpha=0.3)
    ax1.legend(loc="upper right", frameon=True)

    ax2 = ax1.twinx()
    ax2.plot(V_b, delta_gamma, color="0.3", marker="^", ms=7, ls=":", lw=1.8,
             label=r"$\Delta\gamma$")
    ax2.set_ylabel(r"$\Delta\gamma$", color="black")
    ax2.set_ylim(min(delta_gamma) - 0.02, max(delta_gamma) + 0.02)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.get_legend().remove()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    ax1.set_title(r"Two-mode parameters vs $V_b$ ($\bar{g} = 10$)", fontsize=11, pad=10)

    out_path = os.path.join(FIG_DIR, "fig5.png")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    # Guardar también versión vectorial EPS para el editor
    eps_dir = FIG_DIR.replace("figures", "figures_eps")
    os.makedirs(eps_dir, exist_ok=True)
    eps_out = os.path.join(eps_dir, "fig5.eps")
    fig.savefig(eps_out, format="eps")
    print(f"[OK] Figura 4 generada con datos ITE reales en: {out_path}")


if __name__ == "__main__":
    main()