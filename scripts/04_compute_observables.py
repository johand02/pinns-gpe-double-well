import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))

def compute_physical_observables():
    print("🧠 Validando observables cuánticos y perfiles de onda para Graficación...")
    
    # Grilla espacial idéntica a tu 02_run_ite_reference.py y 05_plot_density_profiles.py
    N = 2048
    X_MIN, X_MAX = -5.0, 5.0
    x = np.linspace(X_MIN, X_MAX, N, endpoint=False)
    dx = x[1] - x[0]
    
    # Comprobar la existencia de los archivos guardados por tu ITE (02)
    for g in [-1, -0.5, 0, 0.5, 1]:
        file_name = f"psi_ite_g{g}.npy"
        file_path = os.path.join(DATA_DIR, file_name)
        
        if os.path.exists(file_path):
            psi = np.load(file_path)
            norm = np.sum(psi**2) * dx
            nl = np.sum(psi[x < 0]**2) * dx
            nr = np.sum(psi[x > 0]**2) * dx
            Z = (nl - nr) / (nl + nr + 1e-12)
            print(f"  -> {file_name}: Norma={norm:.4f} | Desbalance Z={Z:+.4f}")
        else:
            print(f"  ❌ Falta el perfil: {file_name}. Se generará al ejecutar el pipeline.")

if __name__ == "__main__":
    compute_physical_observables()
