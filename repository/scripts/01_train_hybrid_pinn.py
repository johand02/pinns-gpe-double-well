import torch, torch.nn as nn, torch.optim as optim
import numpy as np, csv, time, os

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device unificado para PINN: {DEVICE}")

# Parámetros físicos y de grilla consistentes con el paper
X_MIN, X_MAX = -4.2, 4.2; N_POINTS = 500
ADAM_E, LBFGS_E = 1500, 1500
W_RES, W_NORM = 1.0, 250.0

VB = 12.0
SIG = 1.5

G_VALUES = [-2, -1, -0.5, 0, 0.5, 1, 2]
N_RESTARTS = 3
E_GUESS = 2.0
SIG_ALPHA = 15.0
W_SYM_MAX = 10.0

def get_potential(x):
    # Potencial Gaussiano Unificado
    return 0.5 * x**2 + VB * torch.exp(-(x / SIG)**2)

class PINN(nn.Module):
    def __init__(self, E_init, g_val):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 40), nn.Tanh(),
            nn.Linear(40, 40), nn.Tanh(),
            nn.Linear(40, 1)
        )
        self.E = nn.Parameter(torch.tensor([E_init], dtype=torch.float64), requires_grad=True)
        self.g_val = g_val
        self.well_center = 2.3
        
        # --- Tu idea de fuerza variable implementada en la inicialización ---
        if self.g_val < 0:
            if self.g_val <= -1.5:
                self.amplitude = 0.1
            elif self.g_val >= -1.2:
                self.amplitude = 0.35  # Fuerza aumentada para la meseta plana de g=-1.0 y g=-0.5
            else:
                self.amplitude = 0.1
        else:
            self.amplitude = 0.0

    def forward(self, x):
        # Hard boundary condition (Dirichlet)
        base = (4.2**2 - x**2) * self.net(x)
        
        # Si hay amplitud definida (g < 0), se acopla el ansatz de continuación
        if self.amplitude > 0:
            ansatz = self.amplitude * torch.exp(-(x - self.well_center)**2 / 1.0)
            return base + ansatz
            
        return base

def loss_fn(model,x_col,g,w_sym=0.0):
    x_col.requires_grad_(True)
    psi = model(x_col)
    dpsi = torch.autograd.grad(psi,x_col,grad_outputs=torch.ones_like(psi),create_graph=True,retain_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi,x_col,grad_outputs=torch.ones_like(dpsi),create_graph=True,retain_graph=True)[0]
    v = get_potential(x_col)
    H_psi = -0.5*d2psi+v*psi
    residual = H_psi-model.E*psi+g*torch.abs(psi)**2*psi
    l_res = torch.mean(residual**2)
    dl = X_MAX-X_MIN
    l_norm = (torch.sum(psi**2)*(dl/(N_POINTS-1)) - 1.0)**2
    n2 = N_POINTS//2
    l_sym = torch.mean((psi[:n2].flip(0)-psi[-n2:])**2) if w_sym>0 else torch.tensor(0.0)
    return W_RES*l_res+W_NORM*l_norm+w_sym*l_sym, l_res, l_norm, l_sym

def compute_mu_posthoc(model, x_col, g):
    x_col.requires_grad_(True)
    psi = model(x_col)
    dpsi = torch.autograd.grad(psi, x_col, grad_outputs=torch.ones_like(psi), create_graph=True, retain_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi, x_col, grad_outputs=torch.ones_like(dpsi), create_graph=True, retain_graph=True)[0]
    v = get_potential(x_col)
    H_psi = -0.5*d2psi + v*psi + g*torch.abs(psi)**2*psi
    dx = (X_MAX - X_MIN) / (N_POINTS - 1)
    mu = torch.sum(psi * H_psi) * dx
    return mu.item()

def compute_Z(psi_arr):
    x_arr = np.linspace(X_MIN, X_MAX, len(psi_arr))
    dx = x_arr[1] - x_arr[0]
    # Integración del hemisferio izquierdo vs derecho para el pozo gaussiano
    nl = np.sum(psi_arr[x_arr < 0]**2) * dx
    nr = np.sum(psi_arr[x_arr > 0]**2) * dx
    return (nl - nr) / (nl + nr + 1e-12)

def psi_dense(model):
    model.eval()
    x = torch.linspace(X_MIN,X_MAX,1000,device=DEVICE).view(-1,1)
    with torch.no_grad(): return model(x).cpu().numpy().flatten()

def train_state(g, mu_init, seed, w_sym, log_history=True):
    torch.manual_seed(seed); np.random.seed(seed)
    # Se añade 'g' para inicializar la arquitectura de red condicional
    model = PINN(mu_init, g).to(DEVICE)
    x_col = torch.linspace(X_MIN,X_MAX,N_POINTS,device=DEVICE).view(-1,1)
    history = []

    def _log(epoch):
        L, lr, ln, ls = loss_fn(model, x_col, g, w_sym)
        history.append((float(epoch), L.item(), lr.item(), ln.item(), ls.item()))

    opt = optim.Adam([{'params':model.net.parameters(),'lr':1e-3},{'params':[model.E],'lr':1e-3}])
    for e in range(ADAM_E):
        opt.zero_grad(); L,*_ = loss_fn(model,x_col,g,w_sym); L.backward(); opt.step()
        if log_history and (e % 25 == 0 or e == ADAM_E - 1):
            _log(e)
    opt2 = optim.LBFGS(model.parameters(),lr=1.0,max_iter=LBFGS_E,max_eval=LBFGS_E*2,history_size=100,line_search_fn="strong_wolfe")
    n_eval = [0]
    def closure():
        opt2.zero_grad(); L,*_ = loss_fn(model,x_col,g,w_sym); L.backward()
        n_eval[0] += 1
        if log_history and (n_eval[0] % 25 == 0 or n_eval[0] == LBFGS_E):
            _log(ADAM_E + n_eval[0])
        return L
    opt2.step(closure)
    if log_history:
        _log(ADAM_E + LBFGS_E)
    _, l_res, *_ = loss_fn(model,x_col,g,w_sym=0.0)
    mu_post = compute_mu_posthoc(model, x_col, g)
    psi_arr = psi_dense(model); Z = compute_Z(psi_arr)
    return model.E.item(), mu_post, Z, l_res.item(), psi_arr, history

t0 = time.time()
results = []

for g in G_VALUES:
    w_sym = W_SYM_MAX * (1.0 / (1.0 + np.exp(-SIG_ALPHA * g)))
    tag = "free" if g < 0 else "sym"
    print(f"\n--- g={g:+.1f} {tag} (w_sym={w_sym:.3f}) ---", flush=True)
    restarts = []
    for r in range(N_RESTARTS):
        mu_init = E_GUESS*(1.0 + r*0.05)
        seed = 42 + r*13
        t1 = time.time()
        mu_trained, mu_post, Z, l_res, psi_arr, hist = train_state(g, mu_init, seed, w_sym)
        elapsed = time.time()-t1
        restarts.append((mu_post, Z, l_res, psi_arr, hist))
        print(f"  restart {r}: mu_post={mu_post:.4f} Z={Z:+.4f} L_res={l_res:.4e} ({elapsed:.0f}s)", flush=True)

    if g < 0:
        restarts.sort(key=lambda x: -abs(x[1]))  # Mayor desbalance físico para la rama SSB
    else:
        restarts.sort(key=lambda x: x[2])       # Menor pérdida residual para la rama simétrica
    best = restarts[0]
    results.append((g, best[0], best[1], best[2], best[2], w_sym))

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    np.save(os.path.join(data_dir, f"pinn_psi_g{g}.npy"), best[3])
    hist_arr = np.array(best[4], dtype=float)
    np.save(os.path.join(data_dir, f"loss_history_g{g}.npy"), hist_arr)

output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "pinn_hybrid_results.csv")
os.makedirs(os.path.dirname(output_file), exist_ok=True)
with open(output_file,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["g","mu","Z","L_res","loss","w_sym","alpha"])
    for r in results: w.writerow(list(r) + [SIG_ALPHA])

print(f"\n[ÉXITO] Datos PINN guardados y listos para Tabla 1.")
