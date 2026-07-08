"""
05_plot_density_profiles.py
===========================
Benchmark visual corregido: perfiles de densidad |psi(x)|^2 para g = -1 y g = +1.
Calcula ITE en tiempo real para asegurar consistencia absoluta con el potencial analítico.

Potencial físico: V(x) = x^2/2 + Vb * exp(-(x/1.5)^2),  Vb = 12.
"""

import os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import torch
import torch.nn as nn
import torch.optim as optim

# ─── Rutas ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR    = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "paper", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Parámetros físicos y de grilla ───────────────────────────────────────────
X_MIN, X_MAX = -5.0, 5.0
N_DENSE = 2048              # Puntos de la grilla espacial (coincide con ITE y PINN)

VB   = 12.0                 # Altura de la barrera gaussiana del paper
SIG  = 1.5                  # Anchura gaussiana

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cpu")

# ─── Potencial analítico del paper ────────────────────────────────────────────
def V_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x**2 + VB * np.exp(-(x / SIG)**2)

def V_torch(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x**2 + VB * torch.exp(-(x / SIG)**2)

# ─── Solucionador ITE en tiempo real (Garantiza consistencia en valles) ────────
def solve_ite(g: float, N: int = N_DENSE, dt: float = 0.005, max_steps: int = 5000, asymmetric_init: bool = False):
    """Resuelve la GPE usando el método split-step en tiempo imaginario."""
    x = np.linspace(X_MIN, X_MAX, N, endpoint=False)
    dx = x[1] - x[0]
    
    # Inicialización estocástica/determinista
    if asymmetric_init:
        # Volcado a la derecha para simular ruptura de simetría física (g = -1)
        psi = np.exp(-(x - 2.3)**2 / (2 * 0.5**2))
    else:
        # Simétrico para el régimen repulsivo (g = +1)
        psi = np.exp(-(x - 2.3)**2 / (2 * 0.5**2)) + np.exp(-(x + 2.3)**2 / (2 * 0.5**2))
        
    psi /= np.sqrt(np.sum(psi**2) * dx)
    
    V = V_np(x)
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    kin_op = np.exp(-0.5 * (k**2) * dt)
    
    for _ in range(max_steps):
        # Paso no lineal / potencial
        psi = psi * np.exp(-(V + g * np.abs(psi)**2) * dt)
        # Paso cinético en el espacio de Fourier
        psi_k = np.fft.fft(psi)
        psi = np.fft.ifft(psi_k * kin_op)
        # Re-normalización
        psi = np.abs(psi) / np.sqrt(np.sum(np.abs(psi)**2) * dx)
        
    return x, psi

# ─── Arquitectura PINN ────────────────────────────────────────────────────────
class PINN(nn.Module):
    def __init__(self, E_init: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 40), nn.Tanh(),
            nn.Linear(40, 40), nn.Tanh(),
            nn.Linear(40, 1),
        )
        self.E = nn.Parameter(torch.tensor([E_init], dtype=torch.float64), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = X_MAX
        return (L**2 - x**2) * self.net(x)

# ─── Función de pérdida ───────────────────────────────────────────────────────
def loss_fn(model: PINN, x_col: torch.Tensor, g: float, w_sym: float = 0.0):
    x_col = x_col.clone().detach().requires_grad_(True)
    psi   = model(x_col)

    dpsi  = torch.autograd.grad(psi, x_col, grad_outputs=torch.ones_like(psi), create_graph=True, retain_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi, x_col, grad_outputs=torch.ones_like(dpsi), create_graph=True, retain_graph=True)[0]

    V      = V_torch(x_col)
    Hpsi   = -0.5 * d2psi + V * psi + g * psi.abs()**2 * psi
    l_res  = torch.mean((Hpsi - model.E * psi)**2)

    dx_col = (X_MAX - X_MIN) / (len(x_col) - 1)
    l_norm = (torch.sum(psi**2) * dx_col - 1.0)**2

    if w_sym > 0:
        n2    = len(x_col) // 2
        l_sym = torch.mean((psi[:n2].flip(0) - psi[-n2:])**2)
    else:
        l_sym = torch.tensor(0.0, dtype=torch.float64)

    return 1.0 * l_res + 250.0 * l_norm + w_sym * l_sym, l_res

# ─── Entrenamiento ────────────────────────────────────────────────────────────
def train_pinn(g: float, w_sym: float, seed: int = 42, E_init: float = 2.0) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    model = PINN(E_init).to(DEVICE)
    x_col = torch.linspace(X_MIN, X_MAX, 300, device=DEVICE).view(-1, 1)

    opt_adam = optim.Adam([{"params": model.net.parameters(), "lr": 1e-3}, {"params": [model.E], "lr": 1e-3}])
    for _ in range(2000):
        opt_adam.zero_grad()
        L, _ = loss_fn(model, x_col, g, w_sym)
        L.backward(); opt_adam.step()

    opt_lb = optim.LBFGS(model.parameters(), lr=1.0, max_iter=1500, history_size=100, line_search_fn="strong_wolfe")
    def closure():
        opt_lb.zero_grad()
        L, _ = loss_fn(model, x_col, g, w_sym)
        L.backward(); return L
    opt_lb.step(closure)

    model.eval()
    x_dense = torch.linspace(X_MIN, X_MAX, N_DENSE, device=DEVICE).view(-1, 1)
    with torch.no_grad():
        psi = model(x_dense).cpu().numpy().flatten()
    psi /= np.sqrt(np.sum(psi**2) * (x_dense[1].item() - x_dense[0].item()))
    return psi

def align_wells(psi_ite, psi_pinn, dx):
    x = np.linspace(X_MIN, X_MAX, len(psi_ite))
    cm_ite  = np.sum(x * psi_ite**2)  * dx
    cm_pinn = np.sum(x * psi_pinn**2) * dx
    if cm_ite * cm_pinn < 0:
        psi_pinn = np.flip(psi_pinn)
    return psi_pinn

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    dx = (X_MAX - X_MIN) / N_DENSE
    x_grid = np.linspace(X_MIN, X_MAX, N_DENSE)
    V_full = V_np(x_grid)

    print("Calculando referencias espectrales (ITE)...")
    _, psi_ite_att = solve_ite(g=-1.0, asymmetric_init=True)
    _, psi_ite_rep = solve_ite(g=1.0,  asymmetric_init=False)

    print("Entrenando configuraciones PINN...")
    psi_pinn_att = train_pinn(g=-1.0, w_sym=0.0, E_init=1.5)
    psi_pinn_att = align_wells(psi_ite_att, psi_pinn_att, dx)
    
    psi_pinn_rep = train_pinn(g=1.0, w_sym=10.0, E_init=3.0)

    # ─── Diseño Gráfico e Inyección de Estilo Editorial ───────────────────────
    plt.rcParams.update({
        "font.family":       "serif",
        "mathtext.fontset":  "cm",
        "axes.labelsize":    12,
        "legend.fontsize":   10,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "axes.linewidth":    0.8,
        "lines.linewidth":   1.8,
        "figure.dpi":        200,
    })

    C_ITE  = "black"        
    C_PINN = "0.40"         
    C_POT  = "0.50"         # Gris medio para una silueta visible del potencial

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)

    panels = [
        dict(ax=axes[0], target=psi_ite_att**2, pred=psi_pinn_att**2, lbl=r"$g = -1$"),
        dict(ax=axes[1], target=psi_ite_rep**2, pred=psi_pinn_rep**2, lbl=r"$g = +1$")
    ]

    for p in panels:
        ax = p["ax"]
        
        # ITE target
        ax.plot(x_grid, p["target"], color=C_ITE, lw=1.8, label="Target (ITE)", zorder=3)
        ax.fill_between(x_grid, 0, p["target"], color=C_ITE, alpha=0.06, zorder=2)

        # PINN markers
        ax.plot(x_grid[::12], p["pred"][::12], color=C_PINN, marker="o", ms=4.0,
                ls="none", zorder=5, markeredgewidth=0.5, markeredgecolor="black", label="Predicted (PINN)")

        # Eje secundario para el potencial de fondo (Modificado para elevarlo)
        ax2 = ax.twinx()
        ax2.plot(x_grid, V_full, color=C_POT, ls="--", lw=1.0, alpha=0.55, zorder=1)
        ax2.set_ylim(0, 32.0)  # Techo controlado para centrar las funciones de onda en el fondo de los valles
        ax2.set_yticks([])
        if ax == axes[1]:
            ax2.set_ylabel(r" ", color=C_POT, fontsize=10, labelpad=5)

        # Ejes principales limpios (Sin títulos superiores)
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-0.02, 0.75 if p["lbl"] == r"$g = +1$" else 1.35)
        ax.set_xlabel(r"$x$ [a.u.]")
        ax.set_ylabel(r"$|\psi(x)|^2$")
        ax.grid(True, ls=":", lw=0.5, alpha=0.40)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        
        # Leyenda estrictamente en la esquina superior izquierda
        ax.legend(loc="upper left", framealpha=0.95, frameon=True, handlelength=1.5)

    out_path = os.path.join(FIG_DIR, "fig_density_profiles.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\n[ÉXITO] Perfiles alineados físicamente y guardados en: {out_path}")

if __name__ == "__main__":
    main()
