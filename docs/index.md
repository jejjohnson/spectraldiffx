# SpectralDiffX

> Pseudospectral differentiation, filtering, and PDE solvers in [JAX](https://github.com/google/jax) — fully differentiable and JIT-compatible.

**SpectralDiffX** provides composable building blocks for pseudospectral methods built on JAX and [Equinox](https://github.com/patrick-kidger/equinox). It supports **Fourier**, **Chebyshev**, and **spherical harmonic** bases for grids, derivatives, spectral filters, and Helmholtz/Poisson solvers in 1D, 2D, and 3D.

**Scope.** spectraldiffx keeps what a model steps with: the derivatives, filters and solvers, and a dealiased product that a model needs inside its time step. Spectra of a field for analysis, such as the isotropic spectrum, energy and enstrophy spectra and spectral fluxes, belong to [`diagnostix.spectra`](https://github.com/jejjohnson/diagnostix), which runs on any array library.

---

## Features

| Module | Components | Dimensions |
|--------|-----------|------------|
| **Fourier** | `FourierGrid` | 1D, 2D, 3D |
| **Spectral Operators** | `SpectralDerivative`, `SpectralFilter`, `SpectralHelmholtzSolver` | 1D, 2D, 3D |
| **Chebyshev** | `ChebyshevGrid`, `ChebyshevDerivative`, `ChebyshevFilter` | 1D, 2D |
| **Chebyshev Solver** | `ChebyshevHelmholtzSolver` | 1D |
| **Spherical Harmonics** | `SphericalGrid`, `SphericalDerivative`, `SphericalFilter`, `SphericalHarmonicTransform`, `SphericalHelmholtzSolver`, `SphericalPoissonSolver` | 1D, 2D |

All classes are Equinox modules — fully pytree-compatible, immutable, and composable with `jax.jit`, `jax.vmap`, and `jax.grad`.

---

## Quick Start

```python
import jax.numpy as jnp
from spectraldiffx import FourierGrid1D, SpectralDerivative1D

# Create a 1D Fourier grid
grid = FourierGrid1D.from_N_L(N=64, L=2 * jnp.pi)

# Create a spectral derivative operator
deriv = SpectralDerivative1D(grid=grid)

# Compute the derivative of sin(x)
x = grid.x
u = jnp.sin(x)
du_dx = deriv(u, order=1)  # ≈ cos(x)
```

---

## Navigation

::::{grid} 1 2 2 3

:::{card} Installation
:link: installation.md
Install SpectralDiffX from GitHub or set up a development environment.
:::

:::{card} Quick Start
:link: quickstart.md
Get up and running with your first spectral computation in minutes.
:::

:::{card} Theory
:link: theory/overview.md
Rigorous mathematical background on Fourier, Chebyshev, and spherical harmonic methods.
:::

:::{card} Examples
:link: notebooks/demo_1d.ipynb
Worked examples including KdV solitons, 2D turbulence, and QG models.
:::

:::{card} Tutorials
:link: https://jejjohnson.github.io/gridax/tutorials/
Boxes, triangles and waves: a series, hosted by gridax, on spectral methods next to finite volumes and triangle meshes.
:::

:::{card} API Reference
:link: https://jejjohnson.github.io/spectraldiffx/reference/
Complete API documentation for all public classes and functions.
:::

::::
