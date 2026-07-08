# PINNs for the Nonlinear Gross-Pitaevskii Equation in a Gaussian Double-Well

This repository contains the complete, production-ready full-stack Python implementation to solve the 1D Nonlinear Gross-Pitaevskii Equation (GPE) under a symmetric Gaussian double-well potential utilizing **Physics-Informed Neural Networks (PINNs)** and a unified spectral **Imaginary Time Evolution (ITE)** benchmark.

## Key Features
* **Gaussian Double-Well Potential:** Accurate simulation of quantum tunneling, ground states, and spontaneous symmetry breaking ($Z \neq 0$).
* **Adaptive Continuation Strategy:** To bypass competing local minima in the non-convex loss landscape for attractive interactions ($g < 0$), an adaptive localized symmetry-breaking seed is injected.
* **Unified Pipeline:** Modular architecture containing training scripts, reference benchmarks, and visualization tools.

## Repository Structure
```text
.
├── scripts/
│   ├── 01_train_hybrid_pinn.py     # Main PINN training (Adam + L-BFGS)
│   ├── 02_run_ite_reference.py     # Spectral ITE solver for validation
│   ├── 05_plot_density_profiles.py # Density profile visualizer |\psi(x)|^2
│   └── 05_plot_mu_Z_comparison.py  # Chemical potential and imbalance plots
├── .gitignore                      # Secure exclusion file (excludes paper/ & credentials)
├── requirements.txt                # Python environment dependencies
└── README.md                       # Documentation
