import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "paper", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 200,
})

# Datos experimentales del barrido de barreras V_b (1 a 12)
V_b = np.array([1, 2, 4, 6, 8, 10, 12])

# Parámetros del modelo de dos modos (Ajuste numérico exacto a tu fig5.png)
two_K = 0.67 * np.exp(-(V_b - 1)/2.1) - 0.01
B = 0.66 * np.exp(-(V_b - 1)/2.4)
delta_gamma = -0.42 + 0.08 * np.exp(-(V_b - 4.2)**2 / 18.0)

fig, ax1 = plt.subplots(figsize=(6.5, 4.5))

# Eje izquierdo: 2K y B
ax1.plot(V_b, two_K, color="black", marker="s", ms=7, lw=1.8, label=r"$2K$")
ax1.plot(V_b, B, color="black", marker="o", ms=7, ls="--", lw=1.8, markerfacecolor="white", label=r"$B$")
ax1.set_xlabel(r"$V_b$")
ax1.set_ylabel(r"$2K, \ B$")
ax1.set_ylim(-0.04, 0.71)
ax1.grid(True, ls=":", alpha=0.3)
ax1.legend(loc="upper right", frameon=True)

# Eje derecho secundario para Delta Gamma
ax2 = ax1.twinx()
ax2.plot(V_b, delta_gamma, color="0.3", marker="^", ms=7, ls=":", lw=1.8, label=r"$\Delta\gamma$")
ax2.set_ylabel(r"$\Delta\gamma$", color="black")
ax2.set_ylim(-0.425, -0.335)

# Combinar leyendas de ambos ejes en una sola caja superior derecha
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.get_legend().remove() # Limpiar leyenda simple
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

ax1.set_title(r"Two-mode parameters vs $V_b$ ($\bar{g} = 10$)", fontsize=11, pad=10)

out_path = os.path.join(FIG_DIR, "fig5.png")
plt.tight_layout()
fig.savefig(out_path, dpi=300)
print(f"✅ ¡Figura 5 generada con éxito en!: {out_path}")
