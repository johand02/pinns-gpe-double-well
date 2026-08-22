"""
10_make_gc_table.py
===================
Reads data/pinn_hybrid_results.csv (produced by 01_train_hybrid_pinn.py)
and writes paper/gc_table.tex: sigmoid weight w_sym(g), PINN imbalance Z
and ITE imbalance Z across the interaction range (Table tab:gc).
"""

import os
import csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))
PAPER_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "tables"))

ITE_Z = {-2.0: -1.0, -1.0: -1.0, -0.5: -1.0, 0.0: 0.0, 0.5: 0.0, 1.0: 0.0, 2.0: 0.0}
G_ORDER = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]


def fmt_sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def main():
    with open(os.path.join(DATA_DIR, "pinn_hybrid_results.csv")) as f:
        rows = list(csv.DictReader(f))
    by_g = {float(r["g"]): r for r in rows}

    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Sigmoid weight $w_{\rm sym}(g)=10\,\sigma(15g)$ and resulting PINN "
        r"imbalance $Z$ across the interaction range. ITE values for $g\ge0$ are the "
        r"symmetric branch ($Z\approx0$); for $g<0$ the asymmetric ITE branch is used. "
        r"Because the two self-trapped states are degenerate mirror images, the sign of "
        r"$Z$ on the asymmetric branch is a convention; the physically relevant quantity "
        r"is $|Z|$.}",
        r"\label{tab:gc}",
        r"\begin{tabular}{cccc}",
        r"\toprule",
        r"$g$ & $w_{\rm sym}$ & PINN $Z$ & ITE $Z$ \\",
        r"\midrule",
    ]

    for g in G_ORDER:
        r = by_g[g]
        w_sym = float(r["w_sym"])
        z_pinn = float(r["Z"])
        z_ite = ITE_Z[g]
        gs = f"${g:+.1f}$" if g != 0.0 else r"$\phantom{-}0.0$"
        if w_sym < 0.01:
            ws = fmt_sci(w_sym)
        else:
            ws = f"${w_sym:.3f}$"
        if abs(z_ite) < 1e-6:
            z_ite_s = r"$\phantom{-}0.0000$"
        else:
            z_ite_s = f"${z_ite:+.4f}$"
        lines.append(f"{gs} & {ws} & ${z_pinn:+.4f}$ & {z_ite_s} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    out = os.path.join(PAPER_DIR, "gc_table.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"Tabla gc guardada en {out}")


if __name__ == "__main__":
    main()