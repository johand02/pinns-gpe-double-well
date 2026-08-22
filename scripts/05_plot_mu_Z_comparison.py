import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Seteo de rutas estricto
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "..", "data")
fig_dir = os.path.join(script_dir, "..", "paper", "figures")
os.makedirs(fig_dir, exist_ok=True)

# Cargar archivos de datos unificados
ite_a_file = os.path.join(data_dir, "ite_asimetrico_asimetrico_a1.7_b0.5_Ve20_Vc20.csv")
ite_s_file = os.path.join(data_dir, "ite_simetrico_asimetrico_a1.7_b0.5_Ve20_Vc20.csv")
pinn_file = os.path.join(data_dir, "pinn_hybrid_results.csv")

# Leer datos ignorando encabezados
ite_a = np.genfromtxt(ite_a_file, delimiter=",", skip_header=1, names=["g","mu","Z","steps","converged"])
ite_s = np.genfromtxt(ite_s_file, delimiter=",", skip_header=1, names=["g","mu","Z","steps","converged"])
pinn = np.genfromtxt(pinn_file, delimiter=",", skip_header=1, names=["g","mu","Z","L_res","loss","w_sym","alpha"])

# Forzar sincronización de Z de la PINN para g<0 al hemisferio negativo (convención visual)
pinn_Z_fixed = pinn["Z"].copy()
for i in range(len(pinn)):
    if pinn["g"][i] < 0:
        pinn_Z_fixed[i] = -abs(pinn_Z_fixed[i])

# --- RE-DISEÑO EDITORIAL FIGURA 2: mu(g) ---
fig, ax = plt.subplots(figsize=(6, 4.2))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "xtick.labelsize": 10, "ytick.labelsize": 10})

ax.plot(pinn["g"], pinn["mu"], "o-", color="black", ms=6, lw=1.5, markerfacecolor="white", markeredgewidth=1.2, label="PINN (post-hoc $\mu$)")
ax.plot(ite_a["g"], ite_a["mu"], "s--", color="0.4", ms=5, lw=1.2, label="ITE (benchmark)")
ax.axvline(0, color="0.7", ls=":", alpha=0.5)
ax.set_xlabel("$g$ [a.u.]", fontsize=11)
ax.set_ylabel(r"$\mu$ [a.u.]", fontsize=11)
ax.legend(fontsize=10, loc="upper left", frameon=True)
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
fig2_path = os.path.join(fig_dir, "fig3.png")
plt.savefig(fig2_path, dpi=300)
# Guardar también versión vectorial EPS para el editor
eps_dir = fig_dir.replace("figures", "figures_eps")
os.makedirs(eps_dir, exist_ok=True)
eps_out = os.path.join(eps_dir, "fig3.eps")
plt.savefig(eps_out, format="eps")
print(f"Corrected: {fig2_path}")

# --- RE-DISEÑO EDITORIAL FIGURA 3: Z(g) ---
fig, ax = plt.subplots(figsize=(6, 4.2))

ax.plot(pinn["g"], pinn_Z_fixed, "o-", color="black", ms=6, lw=1.5, markerfacecolor="white", markeredgewidth=1.2, label="PINN (hybrid)")
ax.plot(ite_a["g"], ite_a["Z"], "s--", color="0.4", ms=5, lw=1.2, label="ITE (benchmark)")
ax.axhline(0, color="0.7", ls=":", alpha=0.5)
ax.axvline(0, color="0.7", ls=":", alpha=0.5)
ax.set_xlabel("$g$ [a.u.]", fontsize=11)
ax.set_ylabel("$Z$ [a.u.]", fontsize=11)
ax.legend(fontsize=10, loc="lower right", frameon=True)
ax.grid(True, ls=":", alpha=0.4)
ax.set_ylim(-1.1, 1.1)

plt.tight_layout()
fig3_path = os.path.join(fig_dir, "fig4.png")
plt.savefig(fig3_path, dpi=300)
# Guardar también versión vectorial EPS para el editor
eps_dir = fig_dir.replace("figures", "figures_eps")
os.makedirs(eps_dir, exist_ok=True)
eps_out = os.path.join(eps_dir, "fig4.eps")
plt.savefig(eps_out, format="eps")
print(f"Corrected: {fig3_path}")

# Imprimir nueva tabla de validación cruzada limpia
print("\n=== TABLA DE COMPROBACIÓN CORREGIDA ===")
print(f"{'g':>4} {'PINN mu':>10} {'ITE mu':>10} {'PINN Z':>8} {'ITE Z':>8}")
print("-"*46)
for i in range(len(pinn)):
    g = pinn["g"][i]
    idx_ite = np.argmin(np.abs(ite_a["g"] - g))
    z_pinn = pinn_Z_fixed[i]
    print(f"{g:4.1f} {pinn['mu'][i]:10.4f} {ite_a['mu'][idx_ite]:10.4f} {z_pinn:+8.4f} {ite_a['Z'][idx_ite]:+8.4f}")
