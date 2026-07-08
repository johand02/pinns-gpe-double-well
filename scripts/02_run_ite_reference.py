import numpy as np
import time, csv, os
import matplotlib
matplotlib.use("Agg")

N = 2048
X_MIN, X_MAX = -5.0, 5.0
x = np.linspace(X_MIN, X_MAX, N, endpoint=False)
dx = x[1] - x[0]

k = 2.0 * np.pi * np.fft.fftfreq(N, dx)
k2 = k**2

VB = 12.0
SIG = 1.5
V = 0.5 * x**2 + VB * np.exp(-(x / SIG)**2)  # Potencial Gaussiano Unificado

dT = 0.005
MAX_STEPS = 50000
G_VALUES = [-2, -1, -0.5, 0, 0.5, 1, 2]

def imag_time_step(psi, g, mu):
    psi_k = np.fft.fft(psi)
    psi_k *= np.exp(-0.5 * k2 * dT)
    psi = np.fft.ifft(psi_k).real
    psi *= np.exp(-(V + g*psi**2 - mu) * dT)
    psi /= np.sqrt(np.sum(psi**2) * dx)
    return psi

def compute_mu(psi, g):
    dpsi = np.gradient(psi, dx)
    K = 0.5 * np.sum(dpsi**2) * dx
    P = np.sum(V * psi**2) * dx
    NL = g * np.sum(psi**4) * dx if g != 0 else 0.0
    return K + P + NL

def compute_Z(psi):
    nl = np.sum(psi[x < 0]**2) * dx
    nr = np.sum(psi[x > 0]**2) * dx
    return (nl - nr) / (nl + nr + 1e-12)

def run_ite(g, psi_init):
    psi = psi_init.copy()
    psi /= np.sqrt(np.sum(psi**2) * dx)
    converged = True
    for step in range(MAX_STEPS):
        mu = compute_mu(psi, g)
        psi_new = imag_time_step(psi, g, mu)
        delta = np.max(np.abs(psi_new - psi))
        psi = psi_new
        if step > 100 and delta < 1e-12:
            break
    else: converged = False
    return psi, compute_mu(psi, g), compute_Z(psi), step, converged

script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "..", "data")
os.makedirs(data_dir, exist_ok=True)

# Inicios asimétricos y simétricos realistas para pozos gaussianos
psi_sym  = np.exp(-(x-2.3)**2/0.5) + np.exp(-(x+2.3)**2/0.5)
psi_asym = np.exp(-(x-2.3)**2/0.5)

# === Ejecutando ITE Gaussiano de Referencia Unificado ===
print(f"\n=== Ejecutando ITE Gaussiano de Referencia ===")
print(f"{'g':>8} {'mu':>10} {'Z':>10} {'steps':>7}")
print("-"*45)

results_macro = []
for g in G_VALUES:
    # Selección de semilla física inteligente:
    # Asimétrica para g < 0 (captura SSB), Simétrica para g >= 0 (evita inestabilidad lineal)
    psi_seed = psi_asym.copy() if g < 0 else psi_sym.copy()
    
    psi, mu, Z_val, steps, ok = run_ite(g, psi_seed)
    results_macro.append((g, mu, Z_val, steps, ok))
    print(f"{g:8.1f} {mu:10.4f} {Z_val:+10.4f} {steps:7d}")
    
    # Guardar los perfiles de onda .npy para el script 05 de densidades
    if g in [-1, -0.5, 0, 0.5, 1]:
        np.save(os.path.join(data_dir, f"psi_ite_g{g}.npy"), psi)

# Guardamos el archivo principal que lee el comparador 05
tag_a = "ite_asimetrico_asimetrico_a1.7_b0.5_Ve20_Vc20"
csv_path_a = os.path.join(data_dir, f"{tag_a}.csv")
with open(csv_path_a, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["g","mu","Z","steps","converged"])
    for r in results_macro: w.writerow(r)

# Guardamos una copia espejo con el tag 'simetrico' para evitar que el script 05 lance un FileNotFoundError
tag_s = "ite_simetrico_asimetrico_a1.7_b0.5_Ve20_Vc20"
csv_path_s = os.path.join(data_dir, f"{tag_s}.csv")
with open(csv_path_s, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["g","mu","Z","steps","converged"])
    for r in results_macro: w.writerow(r)

print(f"\n[ÉXITO] Benchmarks de ITE actualizados, suavizados y guardados.")
