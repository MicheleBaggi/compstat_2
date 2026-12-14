# POD-GP surrogate for a parametric advection–diffusion problem

Project for the Computational Statistics course at Politecnico di Milano.

## Problem

A chemical is mixed in a 2D chamber $`\Omega = (0,3)\times(0,2)`$ with three rotating cylinders removed. At steady state the concentration $`u`$ solves

```math
-\varepsilon \Delta u + b_\mu \cdot \nabla u = 0 \quad \text{in } \Omega, \qquad \varepsilon = 2.5\cdot 10^{-3},
```

with inflow $`u = e^{-25(y-1)^2}`$ on the left side and zero Neumann conditions elsewhere. The velocity field $`b_\mu`$ comes from a Stokes problem and depends on the angular velocities of the cylinders, $`\mu = (\omega_1, \omega_2, \omega_3) \in [-5, 5]^3`$.

The data are 200 finite element solutions (P1, $`N_h = 2763`$ dofs) for random values of $`\mu`$. I used 150 for training and 50 for testing.

## What I did

1. **POD.** SVD of the training snapshots. I looked at the decay of the singular values and at the projection error on the test set: about 5% with 7 modes, 3% with 10, 2.21% with 15. I kept $`n = 15`$.
2. **POD-GP.** The POD coefficients $`c = V^\top u`$ are regressed on $`\mu`$ with one Gaussian process per coefficient (scikit-learn, constant × anisotropic RBF kernel + white noise, hyperparameters by maximum likelihood with 5 restarts). The surrogate is $`\tilde u_\mu = V \bar c_\mu`$, where $`\bar c_\mu`$ are the GP means.
3. **Uncertainty at a new point.** At $`\mu_0 = (0, -4.92, -4.92)`$ the GPs give a Gaussian for the coefficients, $`\mathcal{N}(\bar c_{\mu_0}, \Sigma_{\mu_0})`$ with diagonal $`\Sigma_{\mu_0}`$. Mapping it through $`V`$ gives the mean field and a pointwise standard deviation, which shows where the prediction is less reliable.
4. **POD-NN (bonus).** A small feed-forward network ($`3 \to 60 \to 60 \to 15`$, GELU) trained with `dlroms` to map $`\mu`$ to the same coefficients.

## Results

Average relative $`L^2`$ error on the 50 test samples:

| Method | Error |
|---|---|
| POD projection (best possible with 15 modes) | 2.21% |
| POD-GP | 2.95% |
| POD-NN | 2.82% |

Both surrogates end up close to the projection error, so most of the error comes from the basis rather than from the regression.

## Files

- `chemical_dispersion_pod_gp.ipynb`: the whole solution
- `Assignments - Part 2-1-1.pdf`: the assignment

## Running it

The notebook was run on Google Colab and downloads the dataset (`mixer.npz`) itself with `gdown`. It needs FEniCS and [`dlroms`](https://github.com/NicolaRFranco/dlroms):

```bash
pip install --no-deps git+https://github.com/NicolaRFranco/dlroms.git
```

plus `numpy`, `scipy`, `matplotlib`, `scikit-learn` and `torch`.
