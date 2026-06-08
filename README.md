# Chemical Dispersion in an Industrial Mixing Device

**Computational Statistics — Assignment 2**

## Problem Description

A company uses a system of three rotating cylinders to control the concentration of a chemical in a mixing chamber. The 2D cross-section of the chamber is modelled as:

$$\Omega = (0,3) \times (0,2) \setminus (C_1 \cup C_2 \cup C_3)$$

where each $C_i$ is the $i$-th cylinder. At stationary regime, the chemical concentration $u : \Omega \to \mathbb{R}$ satisfies an **advection-diffusion equation**:

$$-\epsilon \Delta u + \boldsymbol{b}_{\boldsymbol{\mu}} \cdot \nabla u = 0 \quad \text{in } \Omega$$

with Dirichlet inflow $g(x,y) = \exp(-25(y-1)^2)$ on the left boundary and homogeneous Neumann conditions elsewhere. The diffusion coefficient is fixed at $\epsilon = 2.5 \times 10^{-3}$.

The transport field $\boldsymbol{b}_{\boldsymbol{\mu}}$ depends on the rotational velocities $\boldsymbol{\mu} = [\omega_1, \omega_2, \omega_3]^\top \in [-5,5]^3$ of the three cylinders, governed by **Stokes' equations**.

The dataset contains $N = 200$ pre-computed FEM solutions with $N_h = 2763$ degrees of freedom, obtained by sampling $\boldsymbol{\mu}$ uniformly at random in the parameter space.

---

## Tasks

### i) POD Basis via SVD
Using 150 training simulations, a **Proper Orthogonal Decomposition (POD)** basis $V \in \mathbb{R}^{N_h \times n}$ is extracted via SVD. The number of modes $n = 15$ is chosen to achieve a projection error of ~2.2% (in the FEM $L^2$ norm) on the 50 test samples.

### ii–iii) POD-GP Surrogate
A **Gaussian Process** $G_i$ is fitted independently for each of the $n$ POD coefficients:

$$c_i \approx G_i(\boldsymbol{\mu})$$

The surrogate reconstruction is:

$$\tilde{u}_{\boldsymbol{\mu}} = V \cdot [\bar{c}_{\boldsymbol{\mu}}^{(1)}, \ldots, \bar{c}_{\boldsymbol{\mu}}^{(n)}]^\top$$

**Average relative $L^2$ error on the test set: ~2.95%.**

Each GP uses an ARD-RBF kernel with a white noise component, fitted with `scikit-learn`'s `GaussianProcessRegressor`.

### iv) Uncertainty Quantification at $\boldsymbol{\mu}_0$
For $\boldsymbol{\mu}_0 = [0, -4.92, -4.92]^\top$, the stacked GP prediction is distributed as:

$$\tilde{u}_{\boldsymbol{\mu}_0} \sim \mathcal{N}(\bar{\boldsymbol{c}}_{\boldsymbol{\mu}_0},\, \Sigma_{\boldsymbol{\mu}_0})$$

The mean prediction and the pointwise predictive standard deviation (propagated through the POD basis assuming independent coefficients) are visualised to highlight spatially uncertain regions.

### v) Bonus — POD-NN
A **POD Neural Network** (feed-forward, 3 layers, GELU activations) is trained to map $\boldsymbol{\mu} \mapsto \boldsymbol{c}$ using the `dlroms` library.

**Average relative $L^2$ error on the test set: ~2.82%.**

---

## Results Summary

| Method | Avg. relative $L^2$ error (test) |
|--------|----------------------------------|
| POD projection (oracle) | 2.21% |
| POD-GP | 2.95% |
| POD-NN (bonus) | 2.82% |

---

## Repository Structure

```
.
├── chemical_dispersion_pod_gp.ipynb   # Main notebook
├── Assignments - Part 2-1-1.pdf       # Assignment sheet
└── README.md
```

> **Note:** The dataset file `mixer.npz` is downloaded automatically inside the notebook via `gdown` and is not tracked by git.

---

## Dependencies

- Python 3.x
- `numpy`, `scipy`, `matplotlib`
- `scikit-learn` (Gaussian Process Regression)
- `torch`
- [`dlroms`](https://github.com/NicolaRFranco/dlroms) (FEM utilities, POD-NN building blocks)
- `gdown` (dataset download)

Install `dlroms` with:

```bash
pip install --no-deps git+https://github.com/NicolaRFranco/dlroms.git
```

All other dependencies are installed automatically by the notebook's first cell if missing.
