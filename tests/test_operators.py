import jax.numpy as jnp
import numpy as np

from spectraldiffx._src.fourier.grid import FourierGrid1D, FourierGrid2D, FourierGrid3D
from spectraldiffx._src.fourier.operators import (
    SpectralDerivative1D,
    SpectralDerivative2D,
    SpectralDerivative3D,
)


# --- 1D Tests ---


def test_deriv1d_gradient():
    """Verify du/dx for u = sin(x) -> exact = cos(x)."""
    grid = FourierGrid1D.from_N_L(64, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative1D(grid)
    u = jnp.sin(grid.x)
    du_dx = deriv.gradient(u)
    assert jnp.allclose(du_dx, jnp.cos(grid.x), atol=1e-5)


def test_deriv1d_laplacian():
    """Verify d^2u/dx^2 for u = sin(x) -> exact = -sin(x)."""
    grid = FourierGrid1D.from_N_L(64, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative1D(grid)
    u = jnp.sin(grid.x)
    d2u_dx2 = deriv.laplacian(u)
    assert jnp.allclose(d2u_dx2, -jnp.sin(grid.x), atol=1e-3, rtol=1e-3)


# --- 2D Tests ---


def test_deriv2d_gradient():
    """Check ∇u components for u = sin(x)cos(y)."""
    grid = FourierGrid2D.from_N_L(32, 32, 2 * jnp.pi, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    u = jnp.sin(X) * jnp.cos(Y)
    gx, gy = deriv.gradient(u)
    # ∂u/∂x = cos(x)cos(y), ∂u/∂y = -sin(x)sin(y)
    assert jnp.allclose(gx, jnp.cos(X) * jnp.cos(Y), atol=1e-5)
    assert jnp.allclose(gy, -jnp.sin(X) * jnp.sin(Y), atol=1e-5)


def test_deriv2d_divergence():
    """Check div(V) for V = (sin(x), cos(y))."""
    grid = FourierGrid2D.from_N_L(32, 32, 2 * jnp.pi, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    vx, vy = jnp.sin(X), jnp.cos(Y)
    div = deriv.divergence(vx, vy)
    # div = ∂vx/∂x + ∂vy/∂y = cos(x) - sin(y)
    assert jnp.allclose(div, jnp.cos(X) - jnp.sin(Y), atol=1e-5)


def test_deriv2d_curl():
    grid = FourierGrid2D.from_N_L(32, 32, 2 * jnp.pi, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    vx, vy = jnp.cos(Y), jnp.sin(X)
    curl = deriv.curl(vx, vy)
    # ∂vy/∂x - ∂vx/∂y = cos(X) - (-sin(Y))
    assert jnp.allclose(curl, jnp.cos(X) + jnp.sin(Y), atol=1e-5)


def test_deriv2d_laplacian():
    grid = FourierGrid2D.from_N_L(32, 32, 2 * jnp.pi, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    u = jnp.sin(X) * jnp.sin(Y)
    lap = deriv.laplacian(u)
    # Use rtol for relative comparison
    assert jnp.allclose(lap, -2 * jnp.sin(X) * jnp.sin(Y), atol=1e-4, rtol=1e-4)


def test_deriv2d_project_vector():
    """
    Check Leray Projection by decomposing a field into potential and solenoidal parts.
    V = grad(sin(x)sin(y)) [irrotational] + (-sin(y), cos(x)) [solenoidal]
    """
    grid = FourierGrid2D.from_N_L(32, 32, 2 * jnp.pi, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X

    vx = jnp.cos(X) * jnp.sin(Y) - jnp.sin(Y)
    vy = jnp.sin(X) * jnp.cos(Y) + jnp.cos(X)

    # Projecting should result in zero divergence
    vx_proj, vy_proj = deriv.project_vector(vx, vy)
    div = deriv.divergence(vx_proj, vy_proj)
    assert jnp.allclose(div, 0.0, atol=1e-5)


def test_deriv2d_advection():
    """Verify (u·∇)q for uniform advection u=1, v=0 -> exact = ∂q/∂x."""
    grid = FourierGrid2D.from_N_L(32, 32, 2 * jnp.pi, 2 * jnp.pi, dealias=None)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    u, v = jnp.ones_like(X), jnp.zeros_like(Y)
    q = jnp.sin(X)
    adv = deriv.advection_scalar(u, v, q)
    assert jnp.allclose(adv, jnp.cos(X), atol=1e-5)


# --- 3D Tests ---


def test_deriv3d_gradient():
    grid = FourierGrid3D.from_N_L(
        16, 16, 16, 2 * jnp.pi, 2 * jnp.pi, 2 * jnp.pi, dealias=None
    )
    deriv = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    u = jnp.sin(Z) * jnp.cos(Y) * jnp.sin(X)
    gz, gy, gx = deriv.gradient(u)
    assert jnp.allclose(gz, jnp.cos(Z) * jnp.cos(Y) * jnp.sin(X), atol=1e-5)
    assert jnp.allclose(gy, -jnp.sin(Z) * jnp.sin(Y) * jnp.sin(X), atol=1e-5)
    assert jnp.allclose(gx, jnp.sin(Z) * jnp.cos(Y) * jnp.cos(X), atol=1e-5)


def test_deriv3d_divergence():
    """Verify ∇·V for 3D vector field."""
    grid = FourierGrid3D.from_N_L(
        16, 16, 16, 2 * jnp.pi, 2 * jnp.pi, 2 * jnp.pi, dealias=None
    )
    deriv = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    vz, vy, vx = jnp.sin(Z), jnp.cos(Y), jnp.sin(X)
    div = deriv.divergence(vz, vy, vx)
    # div = cos(z) - sin(y) + cos(x)
    assert jnp.allclose(div, jnp.cos(Z) - jnp.sin(Y) + jnp.cos(X), atol=1e-5)


def test_deriv3d_curl():
    """Verify ∇ x V components."""
    grid = FourierGrid3D.from_N_L(
        16, 16, 16, 2 * jnp.pi, 2 * jnp.pi, 2 * jnp.pi, dealias=None
    )
    deriv = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    # Specific setup to isolate components
    vz, vy, vx = jnp.sin(Y), jnp.sin(X), jnp.sin(Z)
    wz, wy, wx = deriv.curl(vz, vy, vx)
    # ωz = ∂vy/∂x - ∂vx/∂y = cos(x) - 0
    assert jnp.allclose(wz, jnp.cos(X), atol=1e-5)
    # ωy = ∂vx/∂z - ∂vz/∂x = cos(z) - 0
    assert jnp.allclose(wy, jnp.cos(Z), atol=1e-5)
    # ωx = ∂vz/∂y - ∂vy/∂z = cos(y) - 0
    assert jnp.allclose(wx, jnp.cos(Y), atol=1e-5)


def test_deriv3d_laplacian():
    grid = FourierGrid3D.from_N_L(
        16, 16, 16, 2 * jnp.pi, 2 * jnp.pi, 2 * jnp.pi, dealias=None
    )
    deriv = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    u = jnp.sin(Z) * jnp.sin(Y) * jnp.sin(X)
    lap = deriv.laplacian(u)
    assert jnp.allclose(lap, -3 * jnp.sin(Z) * jnp.sin(Y) * jnp.sin(X), atol=1e-5)


def test_deriv3d_project_vector():
    grid = FourierGrid3D.from_N_L(
        16, 16, 16, 2 * jnp.pi, 2 * jnp.pi, 2 * jnp.pi, dealias=None
    )
    deriv = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    # Random vector field
    vz = jnp.sin(X + Y)
    vy = jnp.cos(Z)
    vx = jnp.sin(Y * Z)

    vz_p, vy_p, vx_p = deriv.project_vector(vz, vy, vx)
    div = deriv.divergence(vz_p, vy_p, vx_p)
    assert jnp.allclose(div, 0.0, atol=1e-5)


# --- 3D advection_scalar tests ---


def test_deriv3d_advection_scalar_unit_velocity_x():
    """(V·∇)q for V = (0, 0, vx=1), q = sin(x): result is cos(x)."""
    N = 32
    L = 2 * jnp.pi
    grid = FourierGrid3D.from_N_L(N, N, N, L, L, L, dealias=None)
    d = SpectralDerivative3D(grid)
    _Z, _Y, X = grid.X

    q = jnp.sin(X)
    vz = jnp.zeros((N, N, N))
    vy = jnp.zeros((N, N, N))
    vx = jnp.ones((N, N, N))

    adv = d.advection_scalar(vz, vy, vx, q)
    assert jnp.allclose(adv, jnp.cos(X), atol=1e-10)


def test_deriv3d_advection_scalar_unit_velocity_y():
    """(V·∇)q for V = (0, vy=1, 0), q = sin(y): result is cos(y)."""
    N = 32
    L = 2 * jnp.pi
    grid = FourierGrid3D.from_N_L(N, N, N, L, L, L, dealias=None)
    d = SpectralDerivative3D(grid)
    _Z, Y, _X = grid.X

    q = jnp.sin(Y)
    vz = jnp.zeros((N, N, N))
    vy = jnp.ones((N, N, N))
    vx = jnp.zeros((N, N, N))

    adv = d.advection_scalar(vz, vy, vx, q)
    assert jnp.allclose(adv, jnp.cos(Y), atol=1e-10)


def test_deriv3d_advection_scalar_unit_velocity_z():
    """(V·∇)q for V = (vz=1, 0, 0), q = sin(z): result is cos(z)."""
    N = 32
    L = 2 * jnp.pi
    grid = FourierGrid3D.from_N_L(N, N, N, L, L, L, dealias=None)
    d = SpectralDerivative3D(grid)
    Z, _Y, _X = grid.X

    q = jnp.sin(Z)
    vz = jnp.ones((N, N, N))
    vy = jnp.zeros((N, N, N))
    vx = jnp.zeros((N, N, N))

    adv = d.advection_scalar(vz, vy, vx, q)
    assert jnp.allclose(adv, jnp.cos(Z), atol=1e-10)


def test_deriv3d_advection_scalar_zero_velocity():
    """Zero velocity gives zero advection for any tracer."""
    N = 16
    L = 2 * jnp.pi
    grid = FourierGrid3D.from_N_L(N, N, N, L, L, L, dealias=None)
    d = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    q = jnp.sin(X) * jnp.cos(Y) * jnp.sin(Z)
    zero = jnp.zeros((N, N, N))
    adv = d.advection_scalar(zero, zero, zero, q)
    assert jnp.allclose(adv, 0.0, atol=1e-14)


# --- advection_scalar is dealiased like jacobian (gh-90) ---


def _band_limited(grid, deriv, seed, shape):
    rng = np.random.default_rng(seed)
    return deriv.apply_dealias(jnp.asarray(rng.standard_normal(shape)))


def _energy_outside_mask(grid, f):
    f_hat = jnp.abs(grid.transform(f)) ** 2
    mask = grid.dealias_filter()
    return float((f_hat * (1 - mask)).sum() / f_hat.sum())


def test_deriv2d_advection_scalar_matches_jacobian():
    N = 48
    grid = FourierGrid2D.from_N_L(Nx=N, Ny=N, Lx=2 * jnp.pi, Ly=2 * jnp.pi)
    deriv = SpectralDerivative2D(grid=grid)
    psi = _band_limited(grid, deriv, 0, (N, N))
    q = _band_limited(grid, deriv, 1, (N, N))
    u, v = deriv.velocity_from_streamfunction(psi)
    adv = deriv.advection_scalar(u, v, q)
    jac = deriv.jacobian(psi, q)
    scale = float(jnp.abs(jac).max())
    assert float(jnp.abs(adv - jac).max()) < 1e-10 * scale
    assert _energy_outside_mask(grid, adv) < 1e-14
    # The spectral=True input path gives the same result.
    adv_s = deriv.advection_scalar(u, v, grid.transform(q), spectral=True)
    assert float(jnp.abs(adv_s - adv).max()) < 1e-10 * scale


def test_deriv3d_advection_scalar_matches_horizontal_jacobian():
    grid = FourierGrid3D.from_N_L(
        Nz=24, Ny=16, Nx=32, Lz=2 * jnp.pi, Ly=2 * jnp.pi, Lx=2 * jnp.pi
    )
    deriv = SpectralDerivative3D(grid=grid)
    shape = (24, 16, 32)
    psi = _band_limited(grid, deriv, 2, shape)
    q = _band_limited(grid, deriv, 3, shape)
    _, KY, KX = grid.KX
    psi_hat = grid.transform(psi)
    u = -grid.transform(1j * KY * psi_hat, inverse=True).real
    v = grid.transform(1j * KX * psi_hat, inverse=True).real
    adv = deriv.advection_scalar(jnp.zeros(shape), v, u, q)
    jac = deriv.jacobian(psi, q)
    scale = float(jnp.abs(jac).max())
    assert float(jnp.abs(adv - jac).max()) < 1e-10 * scale
    assert _energy_outside_mask(grid, adv) < 1e-14


# --- Linear operators keep every resolved mode (gh-91) ---


def test_linear_operators_invert_on_high_modes_1d():
    grid = FourierGrid1D.from_N_L(64, 2 * jnp.pi)  # default dealias="2/3"
    deriv = SpectralDerivative1D(grid)
    u = jnp.cos(25 * grid.x)  # 25 > N/3 but resolved (< N/2)
    np.testing.assert_allclose(
        np.asarray(deriv.laplacian(deriv.inverse_laplacian(u))),
        np.asarray(u),
        atol=1e-10,
    )
    for k in range(1, 32):
        du = deriv.gradient(jnp.cos(k * grid.x))
        np.testing.assert_allclose(
            np.asarray(du), np.asarray(-k * jnp.sin(k * grid.x)), atol=1e-10 * k
        )


def test_linear_operators_invert_on_high_modes_2d():
    grid = FourierGrid2D.from_N_L(Nx=64, Ny=64, Lx=2 * jnp.pi, Ly=2 * jnp.pi)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    u = jnp.cos(25 * X) * jnp.sin(23 * Y)
    np.testing.assert_allclose(
        np.asarray(deriv.laplacian(deriv.inverse_laplacian(u))),
        np.asarray(u),
        atol=1e-10,
    )
    du_dx, du_dy = deriv.gradient(u)
    np.testing.assert_allclose(
        np.asarray(du_dx),
        np.asarray(-25 * jnp.sin(25 * X) * jnp.sin(23 * Y)),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(du_dy), np.asarray(23 * jnp.cos(25 * X) * jnp.cos(23 * Y)), atol=1e-9
    )


def test_linear_operators_invert_on_high_modes_3d():
    grid = FourierGrid3D.from_N_L(
        Nz=64, Ny=16, Nx=64, Lz=2 * jnp.pi, Ly=2 * jnp.pi, Lx=2 * jnp.pi
    )
    deriv = SpectralDerivative3D(grid)
    Z, Y, X = grid.X
    u = jnp.cos(25 * X) * jnp.cos(3 * Y) * jnp.sin(22 * Z)
    np.testing.assert_allclose(
        np.asarray(deriv.laplacian(deriv.inverse_laplacian(u))),
        np.asarray(u),
        atol=1e-10,
    )


def test_project_vector_agrees_with_linear_operators():
    """A high-mode solenoidal field passes through project_vector unchanged,
    and divergence (unmasked) sees it as divergence-free."""
    grid = FourierGrid2D.from_N_L(Nx=64, Ny=64, Lx=2 * jnp.pi, Ly=2 * jnp.pi)
    deriv = SpectralDerivative2D(grid)
    X, Y = grid.X
    psi = jnp.sin(25 * X) * jnp.cos(24 * Y)
    u, v = deriv.velocity_from_streamfunction(psi)
    assert float(jnp.abs(u).max()) > 1.0  # the high modes are kept
    pu, pv = deriv.project_vector(u, v)
    np.testing.assert_allclose(np.asarray(pu), np.asarray(u), atol=1e-10)
    np.testing.assert_allclose(np.asarray(pv), np.asarray(v), atol=1e-10)
    assert float(jnp.abs(deriv.divergence(u, v)).max()) < 1e-9
