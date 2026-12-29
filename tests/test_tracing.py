"""jit / vmap / grad smoke tests across the public API (gh-119).

Each case is a function of one real field ``u``. The three tests check:

* ``jax.jit(f)(u)`` equals ``f(u)``;
* ``jax.vmap(f)`` over a batch of three fields equals three separate calls;
* ``jax.grad(lambda u: sum(f(u)**2))`` matches a central finite difference
  along a random direction.

The directional-derivative tolerance is 1e-6 relative. A step of h = 1e-5 in
float64 leaves an O(h²) truncation error of ~1e-10 plus round-off of
~eps/h ≈ 1e-11, well below the bound.

Grids are small, and modules are closed over rather than passed as arguments,
because the jit-compatibility of module fields is tracked separately (#102).
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import spectraldiffx as sdx


def _real(f):
    return lambda u: jnp.real(f(u))


def _fourier2d():
    return sdx.FourierGrid2D.from_N_L(Nx=16, Ny=12, Lx=2 * np.pi, Ly=1.0)


def _cheb2d():
    return sdx.ChebyshevGrid2D.from_N_L(Nx=10, Ny=8, Lx=1.0, Ly=1.5)


def _sphere2d():
    return sdx.SphericalGrid2D.from_N_L(Nx=16, Ny=8)


def _capacitance():
    j, i = np.mgrid[:12, :10]
    mask = np.hypot(j - 5.5, i - 4.5) < 4.5
    return sdx.build_capacitance_solver(mask, 1.0, 0.8, lambda_=1.0)


# name -> (builder returning f, input shape)
CASES: dict[str, tuple[Callable[[], Callable], tuple[int, ...]]] = {
    "dctn": (lambda: lambda u: sdx.dctn(u, type=2, axes=[0, 1]), (6, 5)),
    "idstn": (lambda: lambda u: sdx.idstn(u, type=4, axes=[0, 1]), (6, 5)),
    "solve_helmholtz_2d-dirichlet-neumann": (
        lambda: (
            lambda u: sdx.solve_helmholtz_2d(
                u, 0.9, 0.6, bc_x="dirichlet", bc_y="neumann_stag", lambda_=0.5
            )
        ),
        (6, 7),
    ),
    "solve_poisson_fft": (
        lambda: lambda u: sdx.solve_poisson_fft(u, 0.9, 0.6),
        (6, 8),
    ),
    "solve_helmholtz_3d": (
        lambda: (
            lambda u: sdx.solve_helmholtz_3d(
                u, 1.0, 0.8, 0.6, bc_x="periodic", bc_y="dirichlet", lambda_=1.0
            )
        ),
        (4, 5, 6),
    ),
    "SpectralDerivative2D.laplacian": (
        lambda: _real(sdx.SpectralDerivative2D(_fourier2d()).laplacian),
        (12, 16),
    ),
    "SpectralDerivative2D.jacobian": (
        lambda: (lambda d: _real(lambda u: d.jacobian(u, jnp.cos(u))))(
            sdx.SpectralDerivative2D(_fourier2d())
        ),
        (12, 16),
    ),
    "SpectralFilter2D.exponential_filter": (
        lambda: _real(sdx.SpectralFilter2D(_fourier2d()).exponential_filter),
        (12, 16),
    ),
    "SpectralHelmholtzSolver2D": (
        lambda: _real(
            lambda u: sdx.SpectralHelmholtzSolver2D(_fourier2d()).solve(u, alpha=1.0)
        ),
        (12, 16),
    ),
    "build_capacitance_solver": (_capacitance, (12, 10)),
    "ChebyshevDerivative2D.laplacian": (
        lambda: sdx.ChebyshevDerivative2D(_cheb2d()).laplacian,
        (9, 11),
    ),
    "ChebyshevHelmholtzSolver2D": (
        lambda: lambda u: sdx.ChebyshevHelmholtzSolver2D(_cheb2d()).solve(u, alpha=2.0),
        (9, 11),
    ),
    "ChebyshevFilter2D.exponential_filter": (
        lambda: sdx.ChebyshevFilter2D(_cheb2d()).exponential_filter,
        (9, 11),
    ),
    "SphericalDerivative2D.laplacian": (
        lambda: _real(sdx.SphericalDerivative2D(_sphere2d()).laplacian),
        (8, 16),
    ),
    "SphericalFilter2D.exponential_filter": (
        lambda: _real(sdx.SphericalFilter2D(_sphere2d()).exponential_filter),
        (8, 16),
    ),
    "SphericalHelmholtzSolver": (
        lambda: _real(
            lambda u: sdx.SphericalHelmholtzSolver(_sphere2d()).solve(u, alpha=1.0)
        ),
        (8, 16),
    ),
    "SphericalVorticityInversionSolver": (
        lambda: (
            lambda u: jnp.real(
                sdx.SphericalVorticityInversionSolver(_sphere2d()).solve(u)[0]
            )
        ),
        (8, 16),
    ),
}


def _decompose(u):
    solver = sdx.SphericalHelmholtzDecomposition(_sphere2d())
    _, _, v_rot, v_div = solver.decompose(u, jnp.cos(u))
    return jnp.stack([*v_rot, *v_div])


CASES |= {
    "SphericalDivergenceInversionSolver": (
        lambda: (
            lambda u: sdx.SphericalDivergenceInversionSolver(_sphere2d()).solve(u)[1][0]
        ),
        (8, 16),
    ),
    "SphericalHelmholtzDecomposition": (lambda: _decompose, (8, 16)),
    "SphericalDerivative2D.advection_scalar": (
        lambda: (
            lambda u: sdx.SphericalDerivative2D(_sphere2d()).advection_scalar(
                jnp.sin(u), jnp.cos(u), u
            )
        ),
        (8, 16),
    ),
}


def _case(name):
    make, shape = CASES[name]
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    return make(), jnp.asarray(rng.standard_normal(shape)), rng


@pytest.fixture(params=list(CASES))
def case(request):
    return _case(request.param)


def _close(a, b, rtol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b).max() <= rtol * max(np.abs(b).max(), 1.0)


@pytest.mark.parametrize("name", CASES)
def test_jit(name):
    f, u, _ = _case(name)
    # Wrap in a lambda: jax.jit hashes its callable, and a module (or a bound
    # method of one) holding arrays is not hashable.
    assert _close(jax.jit(lambda v: f(v))(u), f(u))


@pytest.mark.slow
def test_vmap(case):
    f, u, rng = case
    batch = jnp.stack([u, 2.0 * u, jnp.asarray(rng.standard_normal(u.shape))])
    expected = jnp.stack([f(b) for b in batch])
    assert _close(jax.vmap(f)(batch), expected)


@pytest.mark.slow
def test_grad_matches_finite_difference(case):
    f, u, rng = case

    def loss(v):
        return jnp.sum(f(v) ** 2)

    direction = jnp.asarray(rng.standard_normal(u.shape))
    analytic = float(jnp.vdot(jax.grad(loss)(u), direction))
    h = 1e-5
    numeric = float((loss(u + h * direction) - loss(u - h * direction)) / (2 * h))
    assert abs(analytic - numeric) <= 1e-6 * max(abs(numeric), 1.0)


def test_traced_lambda_in_solve_helmholtz_2d():
    """λ may be a traced value (jit argument, grad variable)."""
    u = jnp.asarray(np.random.default_rng(3).standard_normal((6, 7)))

    def solve(lam):
        return sdx.solve_helmholtz_2d(u, 0.9, 0.6, "dirichlet", "periodic", lam)

    assert _close(jax.jit(solve)(0.5), solve(0.5))
    h = 1e-5
    fd = (jnp.sum(solve(0.5 + h)) - jnp.sum(solve(0.5 - h))) / (2 * h)
    ad = jax.grad(lambda lam: jnp.sum(solve(lam)))(0.5)
    assert abs(float(ad - fd)) <= 1e-6 * max(abs(float(fd)), 1.0)


@pytest.mark.parametrize(
    "f",
    [
        lambda u, a: sdx.SphericalHelmholtzSolver(_sphere2d()).solve(u, alpha=a),
        lambda u, a: sdx.SphericalFilter2D(_sphere2d()).exponential_filter(u, alpha=a),
        lambda u, a: sdx.SphericalFilter2D(_sphere2d()).hyperviscosity(u, a, dt=0.1),
        lambda u, a: sdx.SphericalFilter1D(
            sdx.SphericalGrid1D.from_N_L(8, np.pi)
        ).exponential_filter(u[:, 0], alpha=a),
        lambda u, a: sdx.SphericalFilter1D(
            sdx.SphericalGrid1D.from_N_L(8, np.pi)
        ).hyperviscosity(u[:, 0], a, dt=0.1),
    ],
    ids=["helmholtz", "exp2d", "hyper2d", "exp1d", "hyper1d"],
)
def test_spherical_coefficient_can_be_traced(f):
    """α and ν are validated only when concrete (gh-103)."""
    u = jnp.asarray(np.random.default_rng(0).standard_normal((8, 16)))
    assert _close(jax.jit(f)(u, 0.5), f(u, 0.5))
    for negative in (-0.5, np.float32(-0.5), jnp.asarray(-0.5)):
        with pytest.raises(ValueError, match=">= 0"):
            f(u, negative)
