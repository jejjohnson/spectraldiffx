"""
Tests for SphericalDerivative1D and SphericalDerivative2D.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from spectraldiffx._src.spherical.grid import SphericalGrid1D, SphericalGrid2D
from spectraldiffx._src.spherical.operators import (
    SphericalDerivative1D,
    SphericalDerivative2D,
)


# ---------------------------------------------------------------------------
# SphericalDerivative1D tests
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_spherical_deriv1d_transform_roundtrip():
    """to_spectral then from_spectral should recover the original field."""
    g = SphericalGrid1D.from_N_L(16, np.pi)
    d = SphericalDerivative1D(g)
    theta = g.x
    u = jnp.sin(theta) ** 2
    c = d.to_spectral(u)
    u_rec = d.from_spectral(c)
    assert jnp.allclose(u, u_rec, atol=1e-10)


def test_spherical_deriv1d_constant():
    """Gradient and Laplacian of a constant field should be zero."""
    N = 16
    g = SphericalGrid1D.from_N_L(N, np.pi)
    d = SphericalDerivative1D(g)
    u = jnp.ones(N)
    grad = d.gradient(u)
    lap = d.laplacian(u)
    assert jnp.allclose(grad, 0.0, atol=1e-10)
    assert jnp.allclose(lap, 0.0, atol=1e-10)


def test_spherical_deriv1d_laplacian_eigenvalue():
    """
    For P_l(cos(theta)), the spherical Laplacian should give -l*(l+1)*P_l.

    Tests l = 1, 2, 3, 5 (on unit sphere, R=1).
    """
    from scipy.special import eval_legendre

    N = 32
    g = SphericalGrid1D.from_N_L(N, np.pi)  # R = pi/pi = 1
    d = SphericalDerivative1D(g)
    mu = np.array(g.cos_theta)

    for l in [1, 2, 3, 5]:
        if l >= N:
            continue
        u = jnp.asarray(eval_legendre(l, mu))
        lap = d.laplacian(u)
        expected = -float(l * (l + 1)) * u
        assert jnp.allclose(lap, expected, atol=1e-8), (
            f"l={l}: max error = {float(jnp.max(jnp.abs(lap - expected)))}"
        )


def test_spherical_deriv1d_legendre_gradient():
    """
    d/d_theta P_2(cos(theta)) = -3 * sin(theta) * cos(theta) (analytic).

    Since P_2(mu) = (3mu^2 - 1)/2:
        d/d_theta P_2(cos(theta)) = d P_2/d_mu * (-sin(theta))
                                   = 3*cos(theta) * (-sin(theta))
                                   = -3*sin(theta)*cos(theta)
    """
    N = 32
    g = SphericalGrid1D.from_N_L(N, np.pi)
    d = SphericalDerivative1D(g)
    theta = g.x
    mu = g.cos_theta
    u = 0.5 * (3 * mu**2 - 1)  # P_2(cos(theta))
    grad = d.gradient(u)
    expected = -3.0 * jnp.sin(theta) * jnp.cos(theta)
    assert jnp.allclose(grad, expected, atol=1e-8), (
        f"Max gradient error: {float(jnp.max(jnp.abs(grad - expected)))}"
    )


# ---------------------------------------------------------------------------
# SphericalDerivative2D tests
# ---------------------------------------------------------------------------


def test_spherical_deriv2d_gradient_zonal():
    """
    For u = cos(theta) (zonal, no phi-dependence), the phi-gradient should be zero
    and the theta-gradient should match d(cos(theta))/d_theta = -sin(theta).
    """
    Nx, Ny = 32, 16
    g = SphericalGrid2D.from_N_L(Nx, Ny)
    d = SphericalDerivative2D(g)
    THETA = g.y[:, None] * jnp.ones((Ny, Nx))  # broadcast colatitude
    u = jnp.cos(THETA)
    grad_theta, grad_phi = d.gradient(u)

    R = g.Ly / np.pi  # R = 1
    expected_theta = -jnp.sin(THETA) / R
    assert jnp.allclose(grad_theta, expected_theta, atol=1e-8)
    assert jnp.allclose(grad_phi, 0.0, atol=1e-8)


def test_spherical_deriv2d_laplacian_harmonic():
    """
    For u proportional to Y_1^0 = P_1(cos(theta)) = cos(theta),
    nabla^2 u = -l*(l+1)/R^2 * u = -2/R^2 * u (l=1 eigenvalue).
    """
    Nx, Ny = 32, 16
    g = SphericalGrid2D.from_N_L(Nx, Ny)
    d = SphericalDerivative2D(g)
    R = g.Ly / np.pi  # R = 1
    THETA = g.y[:, None] * jnp.ones((Ny, Nx))
    u = jnp.cos(THETA)  # Y_1^0 ∝ P_1(cos(theta))
    lap = d.laplacian(u)
    expected = -2.0 / R**2 * u
    assert jnp.allclose(lap, expected, atol=1e-8)


def test_spherical_deriv2d_div_of_curl_zero():
    """curl(grad(u)) = 0 for any smooth scalar u — validates via a helper identity."""
    Nx, Ny = 32, 16
    g = SphericalGrid2D.from_N_L(Nx, Ny)
    d = SphericalDerivative2D(g)
    PHI, THETA = g.X
    # curl(grad(u)) = 0 (identity): compute directly using a smooth field
    u = jnp.sin(THETA) * jnp.cos(PHI)
    grad_theta_u, grad_phi_u = d.gradient(u)
    curl_of_grad = d.curl(grad_theta_u, grad_phi_u)
    assert jnp.allclose(curl_of_grad, 0.0, atol=1e-6)


def test_spherical_deriv2d_curl_of_gradient_zero():
    """curl(grad(u)) = 0 for any smooth scalar u (vector calculus identity)."""
    Nx, Ny = 32, 16
    g = SphericalGrid2D.from_N_L(Nx, Ny)
    d = SphericalDerivative2D(g)
    PHI, THETA = g.X
    u = jnp.sin(THETA) ** 2 * jnp.cos(PHI)
    grad_theta, grad_phi = d.gradient(u)
    zeta = d.curl(grad_theta, grad_phi)
    assert jnp.allclose(zeta, 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# SphericalDerivative2D.divergence tests
# ---------------------------------------------------------------------------


def test_spherical_deriv2d_divergence_of_zonal_gradient():
    """
    div(grad(cos(theta))) = laplacian(cos(theta)) for a zonal field.

    For a purely zonal field (no phi dependence), the theta-gradient is
    accurately computed by the 1D Legendre derivative, so div(grad(u))
    should match laplacian(u) from the eigenvalue computation.
    """
    Nx, Ny = 32, 16
    g = SphericalGrid2D.from_N_L(Nx, Ny)
    d = SphericalDerivative2D(g)
    THETA = g.y[:, None] * jnp.ones((Ny, Nx))

    u = jnp.cos(THETA)  # P_1(cos(theta)), l=1 eigenvalue -2/R^2
    grad_th, grad_ph = d.gradient(u)
    div_grad = d.divergence(grad_th, grad_ph)
    lap = d.laplacian(u)

    assert jnp.allclose(div_grad, lap, atol=1e-8), (
        f"div(grad(cos(theta))) vs laplacian: max error = "
        f"{float(jnp.max(jnp.abs(div_grad - lap))):.2e}"
    )


def test_spherical_deriv2d_divergence_free_streamfunction_velocity():
    """
    Velocity from a streamfunction with odd zonal wavenumber is divergence-free.

    For ψ = sin θ cos θ cos φ (a combination of Y_2^±1), V = r̂ × ∇ψ is
        V_θ = cos θ sin φ / R,  V_φ = cos 2θ cos φ / R.
    The field must be smooth at the poles: sin²θ cos φ, for one, is not.
    """
    g = SphericalGrid2D.from_N_L(32, 16)
    d = SphericalDerivative2D(g)
    PHI, THETA = g.X
    R = g.Ly / jnp.pi

    grad_theta, grad_phi = d.gradient(jnp.sin(THETA) * jnp.cos(THETA) * jnp.cos(PHI))
    v_theta, v_phi = -grad_phi, grad_theta

    assert jnp.allclose(v_theta, jnp.cos(THETA) * jnp.sin(PHI) / R, atol=1e-12)
    assert jnp.allclose(v_phi, jnp.cos(2 * THETA) * jnp.cos(PHI) / R, atol=1e-12)
    assert jnp.allclose(d.divergence(v_theta, v_phi), 0.0, atol=1e-10)


def test_spherical_deriv2d_divergence_known_div_free_field():
    """
    Analytically divergence-free field should have zero divergence.

    For V = (cos θ sin φ, cos 2θ cos φ):
        ∂(V_θ sin θ)/∂θ = cos 2θ sin φ
        ∂V_φ/∂φ = −cos 2θ sin φ
    They cancel, so div = 0.
    """
    g = SphericalGrid2D.from_N_L(32, 16)
    d = SphericalDerivative2D(g)
    PHI, THETA = g.X
    div_v = d.divergence(
        jnp.cos(THETA) * jnp.sin(PHI), jnp.cos(2 * THETA) * jnp.cos(PHI)
    )
    assert jnp.allclose(div_v, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# SphericalDerivative2D.advection_scalar tests
# ---------------------------------------------------------------------------


def test_spherical_deriv2d_advection_scalar_zero_velocity():
    """Zero velocity must give zero advection for any tracer field."""
    Nx, Ny = 32, 16
    g = SphericalGrid2D.from_N_L(Nx, Ny)
    d = SphericalDerivative2D(g)
    THETA = g.y[:, None] * jnp.ones((Ny, Nx))

    q = jnp.cos(THETA)
    zero = jnp.zeros((Ny, Nx))
    adv = d.advection_scalar(zero, zero, q)
    assert jnp.allclose(adv, 0.0, atol=1e-15), "Zero velocity must give zero advection"


def test_spherical_deriv2d_advection_scalar_meridional_flow():
    """V = (sin θ, 0) and q = cos θ give (V·∇)q = −sin²θ / R."""
    g = SphericalGrid2D.from_N_L(32, 16)
    _PHI, THETA = g.X
    adv = SphericalDerivative2D(g).advection_scalar(
        jnp.sin(THETA), jnp.zeros_like(THETA), jnp.cos(THETA)
    )
    R = g.Ly / jnp.pi
    assert jnp.allclose(adv, -(jnp.sin(THETA) ** 2) / R, atol=1e-10)


def test_spherical_deriv2d_advection_scalar_solid_body_rotation():
    """V = (0, sin θ) and q = sin θ cos φ give (V·∇)q = −sin θ sin φ / R."""
    g = SphericalGrid2D.from_N_L(32, 16)
    PHI, THETA = g.X
    adv = SphericalDerivative2D(g).advection_scalar(
        jnp.zeros_like(THETA), jnp.sin(THETA), jnp.sin(THETA) * jnp.cos(PHI)
    )
    R = g.Ly / jnp.pi
    assert jnp.allclose(adv, -jnp.sin(THETA) * jnp.sin(PHI) / R, atol=1e-10)


def test_spherical_deriv2d_advection_scalar_is_free_of_aliasing():
    """The kept modes of (V·∇)q match a grid twice as fine (gh-90 on the sphere).

    ψ and q fill every mode the 2/3 rule keeps, so the untruncated product
    reaches twice the cutoff. With dealias=None nothing is truncated.
    """
    coarse = SphericalGrid2D.from_N_L(48, 24)
    fine = SphericalGrid2D.from_N_L(96, 48)
    mask = np.asarray(coarse.dealias_filter()) > 0
    m = np.fft.fftfreq(48, 1 / 48).astype(int)
    rng = np.random.default_rng(0)
    # One smooth random field per role, from real coefficients û(l, m) = û(l, −m).
    amplitude = rng.standard_normal((2, 24, 25)) * mask[:, :25]

    def advect(grid):
        fields = []
        for a in amplitude:
            c = np.zeros((grid.Ny, grid.Nx))
            for col in np.flatnonzero(mask[0]):
                c[:24, m[col] % grid.Nx] = a[:, abs(m[col])] * grid.Nx
            fields.append(grid.transform(jnp.asarray(c), inverse=True))
        psi, q = fields
        d = SphericalDerivative2D(grid)
        grad_theta, grad_phi = d.gradient(psi)
        adv_hat = grid.transform(d.advection_scalar(-grad_phi, grad_theta, q))
        return np.asarray(adv_hat)[:24, m % grid.Nx] / grid.Nx

    got, expected = advect(coarse), advect(fine)
    np.testing.assert_allclose(
        got[mask], expected[mask], atol=1e-10 * np.abs(expected).max()
    )
    np.testing.assert_allclose(got[~mask], 0.0, atol=1e-10 * np.abs(expected).max())
