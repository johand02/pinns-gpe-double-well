import os
import csv
import numpy as np
from datetime import datetime

# Configuración estricta de rutas relativas
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))

def main():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Sincronizando datos para figuras de producción...")
    
    pinn_csv_path = os.path.join(DATA_DIR, "pinn_hybrid_results.csv")
    ite_csv_path = os.path.join(DATA_DIR, "ite_asimetrico_asimetrico_a1.7_b0.5_Ve20_Vc20.csv")
    
    if not os.path.exists(pinn_csv_path) or not os.path.exists(ite_csv_path):
        print("⚠️ [ADVERTENCIA] Asegúrate de haber ejecutado primero 01_train_hybrid_pinn.py y 02_run_ite_reference.py")
        return

    # Leer los datos reales generados por tus scripts base
    pinn_data = np.genfromtxt(pinn_csv_path, delimiter=",", skip_header=1, 
                              names=["g","mu","Z","L_res","loss","w_sym","alpha"])
    ite_data = np.genfromtxt(ite_csv_path, delimiter=",", skip_header=1, 
                             names=["g","mu","Z","steps","converged"])

    print("✅ Archivos de datos detectados y acoplados con éxito.")
    print(f"Puntos PINN procesados: {len(pinn_data)} | Puntos ITE procesados: {len(ite_data)}")

if __name__ == "__main__":
    main()
