"""
06_compute_errors.py
====================
Quantitative error analysis PINN vs ITE for the Gaussian double well (Vb=12).

Reads the stored PINN and ITE wavefunctions (data/pinn_psi_g*.npy and
data/psi_ite_g*.npy), interpolates both onto a common grid, and computes:
  * L2 and Linf norms of the density difference |psi|^2,
  * relative error in the post-hoc chemical potential mu,
  * absolute difference in the population imbalance Z.

Outputs a CSV (data/errors_table.csv) and a LaTeX table snippet
(paper/errors_table.tex) ready to paste into the manuscript.
"""

import os
import csv
import numpy as np
from scipy.interpolate import interp1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))
PAPER_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "tables"))

G_VALUES = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]

PINN_XMIN, PINN_XMAX = -4.2, 4.2
ITE_XMIN, ITE_XMAX = -5.0, 5.0

# Common evaluation grid inside the physical support
N_COMMON = 800
x_common = np.linspace(-4.0, 4.0, N_COMMON)


def _fmt(g):
    return f"{g:g}"


def load_pinn_psi(g):
    path = os.path.join(DATA_DIR, f"pinn_psi_g{_fmt(g)}.npy")
    psi = np.load(path)
    x = np.linspace(PINN_XMIN, PINN_XMAX, len(psi))
    return interp1d(x, psi, kind="cubic", bounds_error=False, fill_value=0.0)


def load_ite_psi(g):
    path = os.path.join(DATA_DIR, f"psi_ite_g{_fmt(g)}.npy")
    psi = np.load(path)
    x = np.linspace(ITE_XMIN, ITE_XMAX, len(psi), endpoint=False)
    return interp1d(x, psi, kind="cubic", bounds_error=False, fill_value=0.0)


def compute_density_errors(g):
    f_pinn = load_pinn_psi(g)
    f_ite = load_ite_psi(g)

    psi_p = f_pinn(x_common)
    psi_i = f_ite(x_common)

    # Global sign: the GPE is invariant under psi -> -psi.
    if np.sum(psi_p * psi_i) < 0:
        psi_p = -psi_p

    # The two asymmetric self-trapped branches are degenerate mirror images;
    # align the wells before comparing densities.
    cm_p = np.sum(x_common * psi_p**2)
    cm_i = np.sum(x_common * psi_i**2)
    if cm_p * cm_i < 0:
        psi_p = psi_p[::-1]

    n_p = psi_p**2
    n_i = psi_i**2

    dx = x_common[1] - x_common[0]
    l2 = np.sqrt(np.sum((n_p - n_i) ** 2) * dx)
    lin = np.max(np.abs(n_p - n_i))

    # Normalise densities to unit integral for a scale-free measure
    norm_p = np.sum(n_p) * dx
    norm_i = np.sum(n_i) * dx
    l2_rel = l2 / (0.5 * (norm_p + norm_i))
    return l2, lin, l2_rel, np.max(np.abs(psi_p - psi_i))


def load_csv(path):
    with open(path) as f:
        reader = csv.DictReader(f)
        return {float(r["g"]): r for r in reader}


def main():
    pinn_csv = load_csv(os.path.join(DATA_DIR, "pinn_hybrid_results.csv"))
    ite_csv = load_csv(os.path.join(DATA_DIR, "ite_simetrico_asimetrico_a1.7_b0.5_Ve20_Vc20.csv"))

    rows = []
    for g in G_VALUES:
        l2, lin, l2_rel, linf_wf = compute_density_errors(g)

        mu_p = float(pinn_csv[g]["mu"])
        mu_i = float(ite_csv[g]["mu"])
        rel_mu = abs(mu_p - mu_i) / abs(mu_i)

        z_p = float(pinn_csv[g]["Z"])
        z_i = float(ite_csv[g]["Z"])
        # On the asymmetric self-trapped branch the two mirror states are
        # degenerate; the physically meaningful error is on |Z|.
        if g < 0:
            dz = abs(abs(z_p) - abs(z_i))
        else:
            dz = abs(z_p - z_i)

        rows.append({
            "g": g,
            "mu_PINN": mu_p,
            "mu_ITE": mu_i,
            "rel_mu_pct": rel_mu * 100.0,
            "Z_PINN": z_p,
            "Z_ITE": z_i,
            "dZ": dz,
            "L2_dens": l2,
            "Linf_dens": lin,
            "L2_dens_rel": l2_rel * 100.0,
            "Linf_wf": linf_wf,
        })
        print(f"g={g:+5.1f}  |dmu|/mu={rel_mu*100:6.2f}%  |dZ|={dz:8.4f}  "
              f"L2_n={l2:8.4f}  Linf_n={lin:8.4f}  L2_rel={l2_rel*100:6.2f}%")

    out_csv = os.path.join(DATA_DIR, "errors_table.csv")
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    latex = build_latex(rows)
    os.makedirs(PAPER_DIR, exist_ok=True)
    tex_path = os.path.join(PAPER_DIR, "errors_table.tex")
    with open(tex_path, "w") as f:
        f.write(latex)
    print(f"\nCSV guardado en {out_csv}")
    print(f"Tabla LaTeX guardada en {tex_path}")


def build_latex(rows):
    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Quantitative benchmark of the hybrid PINN against the spectral "
        r"ITE reference for the Gaussian double well ($V_b=12$). Reported are the "
        r"relative error in the post-hoc chemical potential $|\Delta\mu|/|\mu_{\rm ITE}|$, "
        r"the absolute imbalance error $|\Delta Z|$, and the $L_2$ and $L_\infty$ "
        r"norms of the density difference $\Delta n=|\psi_{\rm PINN}|^2-|\psi_{\rm ITE}|^2$, "
        r"together with its relative $L_2$ error. These are validation error metrics "
        r"with respect to the ITE reference; they are distinct from the PINN training "
        r"losses $\mathcal{L}_{\rm res}$, $\mathcal{L}_{\rm norm}$, $\mathcal{L}_{\rm sym}$ "
        r"of Eqs.~\eqref{eq:l_res}--\eqref{eq:l_sym}. Densities are evaluated on a "
        r"common grid $x\in[-4,4]$ and well-aligned to account for the degenerate "
        r"mirror branches.}",
        r"\label{tab:errors}",
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$g$ & $|\Delta\mu|/|\mu_{\rm ITE}|$ (\%) & $|\Delta Z|$ & "
        r"$L_2(\Delta n)$ & $L_\infty(\Delta n)$ & $L_2^{\rm rel}(\Delta n)$ (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        g = f"{r['g']:+.1f}"
        lines.append(
            f"${g}$ & ${r['rel_mu_pct']:.2f}$ & ${r['dZ']:.4f}$ & "
            f"${r['L2_dens']:.4f}$ & ${r['Linf_dens']:.4f}$ & ${r['L2_dens_rel']:.2f}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()