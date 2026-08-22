"""
08_make_sensitivity_table.py
=============================
Reads data/sensitivity_results.csv (produced by 07_hyperparameter_sensitivity.py)
and writes paper/sensitivity_table.tex with the compact sensitivity table.
"""

import os
import csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))
PAPER_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "tables"))

PARAM_LABELS = {
    "N": r"$N$",
    "width": r"width",
    "depth": r"depth",
    "alpha": r"$\alpha$",
    "w0": r"$w_0$",
}

GROUPS = [
    ("N", [100, 200, 300, 500]),
    ("width", [32, 40, 64]),
    ("depth", [2, 3]),
    ("alpha", [6, 15]),
    ("w0", [1, 10, 50]),
]


def main():
    with open(os.path.join(DATA_DIR, "sensitivity_results.csv")) as f:
        rows = list(csv.DictReader(f))

    by_key = {}
    for r in rows:
        by_key[(float(r["g"]), r["param"], int(r["value"]))] = r

    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Hyperparameter sensitivity of the hybrid PINN at $g=-1$ "
        r"(self-trapped branch) and $g=+1$ (symmetric branch), Gaussian double well "
        r"($V_b=12$). Each row varies one hyperparameter around the reference "
        r"configuration ($N=500$, width 40, depth 2, $\alpha=15$, $w_0=10$); "
        r"reported are the total loss $\mathcal{L}_{\rm tot}=w_{\rm res}\mathcal{L}_{\rm res}"
        r"+w_{\rm norm}\mathcal{L}_{\rm norm}+w_{\rm sym}\mathcal{L}_{\rm sym}$ "
        r"[Eq.~\eqref{eq:l_total}] and the population imbalance $Z$. "
        r"The total loss is dominated by the residual term: $\mathcal{L}_{\rm norm}\to0$ "
        r"by construction ($w_{\rm norm}=250$) and $\mathcal{L}_{\rm sym}$ is small in "
        r"both branches.}",
        r"\label{tab:sensitivity}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{$g=-1$} & \multicolumn{3}{c}{$g=+1$} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"param & value & $\mathcal{L}_{\rm res}$ & $\mathcal{L}_{\rm tot}$ & $Z$ & "
        r"$\mathcal{L}_{\rm res}$ & $\mathcal{L}_{\rm tot}$ & $Z$ \\",
        r"\midrule",
    ]

    for param, values in GROUPS:
        label = PARAM_LABELS[param]
        for idx, v in enumerate(values):
            g1 = by_key[(-1.0, param, v)]
            g2 = by_key[(1.0, param, v)]
            z1 = float(g1["Z"])
            z2 = float(g2["Z"])
            param_cell = label if idx == 0 else ""
            # report |Z| on the asymmetric branch
            lines.append(
                f"{param_cell} & ${v}$ & ${float(g1['L_res']):.1e}$ & ${float(g1['L_total']):.1e}$ & "
                f"${abs(z1):.3f}$ & ${float(g2['L_res']):.1e}$ & "
                f"${float(g2['L_total']):.1e}$ & ${abs(z2):.3f}$ \\\\"
            )
        if param != "w0":
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    out = os.path.join(PAPER_DIR, "sensitivity_table.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"Tabla de sensibilidad guardada en {out}")


if __name__ == "__main__":
    main()