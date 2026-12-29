"""Spherical operators on every real spherical harmonic with l ≤ 6 (gh-119).

The other spherical tests use zonal or even-m fields such as cos θ or
sin 2θ cos φ, which cannot see errors that only affect odd zonal wavenumber
m (gh-97). Here every Re Y_l^m with l ≤ 6 and 0 ≤ m ≤ l, from
``scipy.special.sph_harm_y``, is tested at radius R = 1 and at the Earth's
radius. The radius is set through ``Ly = πR``; ``Lx`` stays 2π, and
``grid.X`` is (φ, θ) in radians either way.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import sph_harm_y

import spectraldiffx as sdx


LMAX = 6
MODES = [(l, m) for l in range(LMAX + 1) for m in range(l + 1)]
RADII = [1.0, 6.371e6]


def _mode_id(lm):
    return f"l{lm[0]}m{lm[1]}"


@pytest.fixture(params=RADII, ids=["R=1", "R=earth"])
def sphere(request):
    radius = request.param
    grid = sdx.SphericalGrid2D.from_N_L(Nx=32, Ny=16, Lx=2 * np.pi, Ly=np.pi * radius)
    phi, theta = (np.asarray(a) for a in grid.X)
    return grid, radius, theta, phi


def _ylm(l, m, theta, phi):
    return np.real(sph_harm_y(l, m, theta, phi))


def _assert_close(got, expected, scale, rtol):
    got = np.real(np.asarray(got))
    assert np.abs(got - expected).max() <= rtol * scale


@pytest.mark.parametrize("lm", MODES, ids=_mode_id)
def test_transform_roundtrip(sphere, lm):
    grid, _, theta, phi = sphere
    y = _ylm(*lm, theta, phi)
    u = jnp.asarray(y)
    _assert_close(
        grid.transform(grid.transform(u), inverse=True), y, np.abs(y).max(), 1e-12
    )


@pytest.mark.parametrize("lm", MODES, ids=_mode_id)
def test_laplacian_eigenvalue(sphere, lm):
    grid, radius, theta, phi = sphere
    l, m = lm
    y = _ylm(l, m, theta, phi)
    eig = -l * (l + 1) / radius**2
    lap = sdx.SphericalDerivative2D(grid).laplacian(jnp.asarray(y))
    _assert_close(lap, eig * y, max(abs(eig), 1 / radius**2) * np.abs(y).max(), 1e-10)


@pytest.mark.parametrize("alpha_scale", [0.0, 3.0])
@pytest.mark.parametrize("lm", [lm for lm in MODES if lm[0] > 0], ids=_mode_id)
def test_helmholtz_solver_inverts_laplacian(sphere, lm, alpha_scale):
    grid, radius, theta, phi = sphere
    l, m = lm
    y = _ylm(l, m, theta, phi)
    alpha = alpha_scale / radius**2
    f = (-l * (l + 1) / radius**2 - alpha) * y
    solver = sdx.SphericalHelmholtzSolver(grid)
    _assert_close(solver.solve(jnp.asarray(f), alpha=alpha), y, np.abs(y).max(), 1e-10)


@pytest.mark.parametrize("lm", MODES, ids=_mode_id)
def test_gradient_phi(sphere, lm):
    grid, radius, theta, phi = sphere
    l, m = lm
    y = _ylm(l, m, theta, phi)
    # ∂φ Re(Y) = Re(i m Y); the φ component carries 1 / (R sin θ).
    expected = np.real(1j * m * sph_harm_y(l, m, theta, phi)) / (radius * np.sin(theta))
    _, grad_phi = sdx.SphericalDerivative2D(grid).gradient(jnp.asarray(y))
    _assert_close(grad_phi, expected, max(np.abs(expected).max(), 1 / radius), 1e-10)


@pytest.mark.parametrize("lm", MODES, ids=_mode_id)
def test_gradient_theta(sphere, lm):
    grid, radius, theta, phi = sphere
    l, m = lm
    y = _ylm(l, m, theta, phi)
    # Central difference of scipy's Y_l^m in θ: truncation ~h² ≈ 1e-12.
    h = 1e-6
    expected = (_ylm(l, m, theta + h, phi) - _ylm(l, m, theta - h, phi)) / (2 * h)
    expected /= radius
    grad_theta, _ = sdx.SphericalDerivative2D(grid).gradient(jnp.asarray(y))
    _assert_close(grad_theta, expected, max(np.abs(expected).max(), 1 / radius), 1e-8)


def _grad_ylm(l, m, radius, theta, phi):
    """∇Re(Y_l^m) from the exact ladder relation, in unit-vector components."""
    y = sph_harm_y(l, m, theta, phi)
    # ∂θ Y_l^m = m cot θ Y_l^m + √((l−m)(l+m+1)) e^{−iφ} Y_l^{m+1}
    dtheta = m / np.tan(theta) * y
    if m < l:
        ladder = np.sqrt((l - m) * (l + m + 1)) * np.exp(-1j * phi)
        dtheta = dtheta + ladder * sph_harm_y(l, m + 1, theta, phi)
    return np.real(dtheta) / radius, np.real(1j * m * y) / (radius * np.sin(theta))


@pytest.mark.parametrize("lm", [lm for lm in MODES if lm[0] > 0], ids=_mode_id)
def test_divergence_and_curl(sphere, lm):
    """div(∇Y) = curl(r̂×∇Y) = −l(l+1)/R² Y, and the two cross terms vanish."""
    grid, radius, theta, phi = sphere
    l, m = lm
    lap = -l * (l + 1) / radius**2 * _ylm(l, m, theta, phi)
    g_theta, g_phi = map(jnp.asarray, _grad_ylm(l, m, radius, theta, phi))
    deriv = sdx.SphericalDerivative2D(grid)
    scale = np.abs(lap).max()
    _assert_close(deriv.divergence(g_theta, g_phi), lap, scale, 1e-10)
    _assert_close(deriv.curl(-g_phi, g_theta), lap, scale, 1e-10)
    _assert_close(deriv.curl(g_theta, g_phi), 0.0, scale, 1e-10)
    _assert_close(deriv.divergence(-g_phi, g_theta), 0.0, scale, 1e-10)


@pytest.mark.parametrize("Ny", [16, 64])
def test_gradient_theta_at_the_highest_degree(Ny):
    """∂θ of degree l = Ny − 1 needs P̃ of degree Ny, one above the transform."""
    grid = sdx.SphericalGrid2D.from_N_L(Nx=2 * Ny, Ny=Ny)
    phi, theta = (np.asarray(a) for a in grid.X)
    deriv = sdx.SphericalDerivative2D(grid)
    for m in (1, Ny // 2, Ny - 1):
        expected, _ = _grad_ylm(Ny - 1, m, 1.0, theta, phi)
        got, _ = deriv.gradient(jnp.asarray(_ylm(Ny - 1, m, theta, phi)))
        _assert_close(got, expected, np.abs(expected).max(), 1e-10)


def test_vector_field_solvers_recover_the_velocity(sphere):
    """Decompose V = ∇χ + r̂×∇ψ with odd and even orders in both potentials."""
    grid, radius, theta, phi = sphere
    psi_t, psi_p = np.add(
        _grad_ylm(2, 1, radius, theta, phi), _grad_ylm(3, 2, radius, theta, phi)
    )
    chi_t, chi_p = np.add(
        _grad_ylm(3, 1, radius, theta, phi), _grad_ylm(4, 3, radius, theta, phi)
    )
    rot, div = (-psi_p, psi_t), (chi_t, chi_p)
    v_theta, v_phi = (jnp.asarray(r + d) for r, d in zip(rot, div, strict=True))
    _, _, v_rot, v_div = sdx.SphericalHelmholtzDecomposition(grid).decompose(
        v_theta, v_phi
    )
    scale = float(jnp.abs(v_phi).max())
    for got, expected in zip((*v_rot, *v_div), (*rot, *div), strict=True):
        _assert_close(got, expected, scale, 1e-10)


@pytest.mark.slow
def test_t127_roundtrip_is_finite():
    grid = sdx.SphericalGrid2D.from_N_L(Nx=256, Ny=128, Lx=2 * np.pi, Ly=np.pi)
    phi, theta = (np.asarray(a) for a in grid.X)
    y = _ylm(40, 17, theta, phi) + _ylm(100, 90, theta, phi)
    u_rec = grid.transform(grid.transform(jnp.asarray(y)), inverse=True)
    _assert_close(u_rec, y, np.abs(y).max(), 1e-10)
