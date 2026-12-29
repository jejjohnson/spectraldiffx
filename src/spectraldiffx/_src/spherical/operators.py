"""
Spherical Derivative Operators
================================

Pseudo-spectral derivative operators for scalar and vector fields on the
sphere.

Conventions
-----------
    θ   — colatitude in (0, π); θ = 0 at the North Pole, θ = π at the South.
    φ   — longitude in [0, 2π).
    μ   — cos θ, the natural argument of Legendre polynomials.
    R   — sphere radius, inferred as ``grid.Ly / π``.

Physical-space covariant gradient components (unit-vector frame):

    ∇_θ u = (1 / R) · ∂u/∂θ
    ∇_φ u = (1 / (R·sin θ)) · ∂u/∂φ

Divergence and scalar curl of a tangent field V = (V_θ, V_φ):

    ∇·V     = (1 / (R·sin θ)) · [∂(V_θ·sin θ)/∂θ + ∂V_φ/∂φ]
    (∇×V)·r̂ = (1 / (R·sin θ)) · [∂(V_φ·sin θ)/∂θ − ∂V_θ/∂φ]

Colatitude derivative, order by order in m (ε_l^m = √((l² − m²)/(4l² − 1))):

    sin θ · dP̃ₗᵐ/dθ = l·ε_{l+1}^m·P̃_{l+1}^m − (l+1)·ε_l^m·P̃_{l−1}^m

Laplace–Beltrami (scalar) eigenvalue relation:

    ∇² Yₗᵐ = −l(l+1)/R² · Yₗᵐ

The Gauss–Legendre colatitude nodes never include the poles, so sin θ > 0
everywhere and the 1/sin θ factor above is always finite.  Do not sample
fields at θ = 0 or π without explicit pole handling — physical-space
operators are singular there.

References
----------
[1] Boyd, J. P. (2001). Chebyshev and Fourier Spectral Methods.
[4] Durran, D. R. (2010). Numerical Methods for Fluid Dynamics.
[5] Schaeffer, N. (2013). Efficient spherical harmonic transforms aimed at
    pseudospectral numerical simulations. Geochem. Geophys. Geosyst. 14.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Num

from .grid import (
    SphericalGrid1D,
    SphericalGrid2D,
    _alp_matrix,
    _gauss_legendre_nodes_weights,
)


# Array-shape aliases used in this module:
#   "Nlat Nlon" — physical field on the Gauss–Legendre × Fourier grid
#   "Nl Nm"     — spectral SHT coefficients (Nl = Nlat, Nm = Nlon)
#   "N"         — 1D latitude-only field


def _gradient_alp_matrix(
    N: int,
    nodes_np: np.ndarray,
) -> np.ndarray:
    """
    Compute the normalised Associated Legendre Polynomial matrix for m=1,
    used in the colatitude-gradient reconstruction.

    Relation used (with scipy's Condon-Shortley phase convention):
        d/d_theta P_l_norm(cos(theta)) = +sqrt(l*(l+1)) * P_l^1_norm(cos(theta))

    Note on sign: the tables carry the Condon-Shortley phase, as scipy's
    lpmv does: lpmv(1, l, mu) = -sqrt(1-mu^2) * dP_l/dmu.  Using
    d/d_theta = -sin(theta) * d/dmu with sin(theta) = sqrt(1-mu^2) gives:
        d P_l(cos(theta)) / d_theta = lpmv(1, l, cos(theta))
    which, after normalisation, yields a positive coefficient here.

    where P_l^1_norm[l, j] = N_{l,1} * P_l^1(cos(theta_j))
    and   N_{l,1} = sqrt((2*l+1) / (2*l*(l+1)))  for l >= 1.

    Parameters
    ----------
    N : int
        Grid size (number of GL nodes).
    nodes_np : ndarray [N]
        Gauss-Legendre nodes (cos(theta)).

    Returns
    -------
    P1 : ndarray [N, N]
        Normalised m=1 ALP matrix.  Row 0 (l=0) is zero.
    """
    l_values = np.arange(N)
    return _alp_matrix(1, l_values, nodes_np)


# ============================================================================
# SphericalDerivative1D
# ============================================================================


class SphericalDerivative1D(eqx.Module):
    """
    1D spectral derivative operator on Gauss-Legendre latitude grid.

    Supports colatitude (theta) gradient and Laplacian using Legendre polynomial
    spectral coefficients.  Zonal (m = 0) fields only: a column of a field with
    odd zonal wavenumber is not a polynomial in cos(theta), so use
    :class:`SphericalDerivative2D` for fields that vary in longitude.

    Mathematical Formulation:
    -------------------------
    Expand u in normalised Legendre polynomials:
        u(theta) = sum_l c_l * P_l_norm(cos(theta))

    Colatitude gradient (dP_l(cos(theta))/d_theta = P_l^1(cos(theta)), with the
    Condon-Shortley phase in P_l^1):
        du/d_theta = sum_l c_l * sqrt(l*(l+1)) * P_l^1_norm(cos(theta))

    Laplacian on the unit sphere (eigenvalue relation):
        nabla^2_sphere u = -sum_l c_l * l*(l+1) / R^2 * P_l_norm(cos(theta))

    Attributes
    ----------
    grid : SphericalGrid1D
        The 1D Gauss-Legendre grid.
    """

    grid: SphericalGrid1D
    # Precomputed m=1 ALP matrix for gradient reconstruction
    _P1_matrix: Float[Array, "N N"]
    # Precomputed gradient coefficients: sqrt(l*(l+1))
    _grad_coeff: Float[Array, "N"]

    def __init__(self, grid: SphericalGrid1D):
        self.grid = grid
        N = grid.N
        nodes_np, _ = _gauss_legendre_nodes_weights(N)
        P1_np = _gradient_alp_matrix(N, nodes_np)
        self._P1_matrix = jnp.asarray(P1_np)
        l = np.arange(N, dtype=np.float64)
        self._grad_coeff = jnp.asarray(np.sqrt(l * (l + 1)))

    def to_spectral(self, u: Float[Array, "N"]) -> Float[Array, "N"]:
        """
        Forward Discrete Legendre Transform.

        c_l = sum_j w_j * P_l_norm(cos(theta_j)) * u(theta_j)

        Parameters
        ----------
        u : Float[Array, "N"]
            Physical field at GL nodes.

        Returns
        -------
        c : Float[Array, "N"]
            Legendre spectral coefficients.
        """
        return self.grid.transform(u, inverse=False)

    def from_spectral(self, c: Float[Array, "N"]) -> Float[Array, "N"]:
        """
        Inverse Discrete Legendre Transform.

        u(theta_j) ≈ sum_l c_l * P_l_norm(cos(theta_j))

        Parameters
        ----------
        c : Float[Array, "N"]
            Legendre spectral coefficients.

        Returns
        -------
        u : Float[Array, "N"]
            Physical field at GL nodes.
        """
        return self.grid.transform(c, inverse=True)

    def gradient(
        self, u: Float[Array, "N"], spectral: bool = False
    ) -> Float[Array, "N"]:
        """
        Colatitude gradient: du/d_theta.

        Algorithm:
            1. Forward DLT: c_l = P_norm_matrix @ (w * u)
            2. Multiply:    c_grad_l = +sqrt(l*(l+1)) * c_l
            3. Reconstruct: du/d_theta = P1_norm_matrix.T @ c_grad

        Parameters
        ----------
        u : Float[Array, "N"]
            Physical field or spectral coefficients (if spectral=True).
        spectral : bool
            If True, u contains Legendre coefficients.

        Returns
        -------
        du_dtheta : Float[Array, "N"]
            Colatitude derivative du/d_theta at GL nodes.
        """
        c = u if spectral else self.to_spectral(u)
        # The tables use the Condon-Shortley phase (-1)^m, as scipy's lpmv does.
        # For m=1, P_l^1(mu) = -sqrt(1-mu^2) * dP_l/dmu, so the stored
        # P1 matrix already carries the negative sign for nodes with mu > 0.
        # Consequently d P_l_norm / d_theta = +sqrt(l*(l+1)) * P_l^1_norm
        # (no additional minus sign needed here).
        c_grad = self._grad_coeff * c
        return self._P1_matrix.T @ c_grad

    def laplacian(
        self, u: Float[Array, "N"], spectral: bool = False
    ) -> Float[Array, "N"]:
        """
        Spherical Laplacian: (1/sin(theta)) * d/d_theta [sin(theta) * du/d_theta]
        (zonal, m=0 case): nabla^2_sphere u = -l*(l+1)/R^2 * u in spectral space.

        Parameters
        ----------
        u : Float[Array, "N"]
            Physical field or spectral coefficients.
        spectral : bool
            If True, u contains Legendre coefficients.

        Returns
        -------
        lap_u : Float[Array, "N"]
            Laplacian at GL nodes.
        """
        R = self.grid.L / jnp.pi  # sphere radius
        c = u if spectral else self.to_spectral(u)
        l = self.grid.l
        c_lap = -(l * (l + 1)) / (R**2) * c
        return self.from_spectral(c_lap)

    def __call__(
        self, u: Float[Array, "N"], order: int = 1, spectral: bool = False
    ) -> Float[Array, "N"]:
        """
        Apply derivative operator.

        Parameters
        ----------
        u : Float[Array, "N"]
            Physical field or spectral coefficients.
        order : int
            1 = gradient (du/d_theta), 2 = Laplacian.
        spectral : bool
            If True, u contains Legendre coefficients.

        Returns
        -------
        Array [N]
        """
        if order == 1:
            return self.gradient(u, spectral=spectral)
        elif order == 2:
            return self.laplacian(u, spectral=spectral)
        raise ValueError(f"order must be 1 or 2, got {order}")


# ============================================================================
# SphericalDerivative2D
# ============================================================================


class SphericalDerivative2D(eqx.Module):
    """
    2D pseudo-spectral derivative operators on the sphere.

    Computes physical-space differential operators (gradient, divergence, curl,
    Laplacian) for a field u(theta, phi) on the sphere using the full Spherical
    Harmonic Transform.

    Mathematical Formulation:
    -------------------------
    For a field u(theta, phi) on a sphere of radius R = Ly / pi:

        Gradient (covariant components):
            grad_theta u = (1/R) * du/d_theta
            grad_phi   u = 1 / (R * sin(theta)) * du/d_phi

        Divergence of vector (V_theta, V_phi) (in physical coordinates):
            div V = 1/(R*sin(theta)) * [d(V_theta*sin(theta))/d_theta + d(V_phi)/d_phi]

        Scalar curl (vertical component of curl):
            curl V = 1/(R*sin(theta)) * [d(V_phi*sin(theta))/d_theta - d(V_theta)/d_phi]

        Laplacian (via eigenvalue in spectral space):
            nabla^2 u = sum_{l,m} -l*(l+1)/R^2 * u_hat(l,m) * Y_l^m

    Divergence and curl are exact for fields built from potentials of degree
    l <= Ny - 2. At l = Ny - 1, V_theta*sin(theta) has degree Ny, one more than
    the transform holds. The '2/3' rule stays well below that.

    Attributes
    ----------
    grid : SphericalGrid2D
        The full lat-lon grid.
    """

    grid: SphericalGrid2D

    @property
    def deriv_theta(self) -> SphericalDerivative1D:
        """1D operator on the same latitudes, for zonal (m = 0) fields."""
        return SphericalDerivative1D(
            SphericalGrid1D(
                N=self.grid.Ny,
                L=self.grid.Ly,
                dx=self.grid.dy,
                dealias=self.grid.dealias,
            )
        )

    def _d_dtheta(
        self, u: Num[Array, "Ny Nx"], spectral: bool = False
    ) -> Float[Array, "Ny Nx"]:
        """Colatitude derivative ∂u/∂θ, each zonal wavenumber in its own basis.

        With u = Σₗₘ cₗᵐ P̃ₗᵐ e^{imφ} and ε_l^m = √((l² − m²)/(4l² − 1)),

            sin θ · ∂u/∂θ = Σₗₘ bₗᵐ P̃ₗᵐ e^{imφ},
            bₗᵐ = (l−1)·ε_l^m·c_{l−1}^m − (l+2)·ε_{l+1}^m·c_{l+1}^m,

        for l = 0, …, Ny (Schaeffer 2013).  A field of odd m carries a factor
        sin θ, so expanding its columns in the m = 0 basis does not converge
        (gh-97).
        """
        grid = self.grid
        c = u if spectral else grid.transform(u)  # (Nl, Nm)

        l = np.arange(grid.Ny + 1)[:, None]  # (Nl + 1, 1)
        m = np.fft.fftfreq(grid.Nx, 1.0 / grid.Nx)  # (Nm,)
        eps = np.sqrt(np.maximum(l**2 - m**2, 0.0) / np.abs(4 * l**2 - 1))
        up = jnp.asarray(((l - 1) * eps)[1:])  # l = 1, …, Ny
        down = jnp.asarray((l + 2)[:-2] * eps[1:-1])  # l = 0, …, Ny − 2

        b = jnp.zeros((grid.Ny + 1, grid.Nx), dtype=c.dtype)  # (Nl + 1, Nm)
        b = b.at[1:].add(up * c).at[:-2].add(-down * c[1:])

        b_m = jnp.einsum("mlj,lm->jm", grid._P_lm, b[:-1])  # (Nlat, Nm)
        b_m = b_m + grid._P_top.T * b[-1]
        return jnp.fft.ifft(b_m, axis=-1).real / jnp.sin(grid.y)[:, None]

    def _d_dphi(self, u: Num[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
        """Longitude derivative ∂u/∂φ by FFT."""
        u_hat = jnp.fft.fft(u, axis=-1)
        return jnp.fft.ifft(1j * self.grid.m * u_hat, axis=-1).real

    def gradient(
        self, u: Float[Array, "Ny Nx"], spectral: bool = False
    ) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
        """
        Compute the gradient of u on the sphere.

            grad_theta u = (1/R) * du/d_theta
            grad_phi   u = 1 / (R * sin(theta)) * du/d_phi

        Parameters
        ----------
        u : Float[Array, "Ny Nx"]
            Physical field.
        spectral : bool
            If True, u is already in spectral (SHT) space.

        Returns
        -------
        (grad_theta, grad_phi) : tuple of Float[Array, "Ny Nx"]
            Covariant gradient components.
        """
        R = self.grid.Ly / jnp.pi

        u_phys = self.grid.transform(u, inverse=True) if spectral else u
        du_dtheta = self._d_dtheta(u, spectral=spectral)  # (Ny, Nx)
        du_dphi = self._d_dphi(u_phys)  # (Ny, Nx)

        # Apply metric factors
        sin_theta = jnp.sin(self.grid.y)[:, None]  # (Ny, 1)
        grad_theta = du_dtheta / R
        grad_phi = du_dphi / (R * sin_theta)
        return grad_theta, grad_phi

    def divergence(
        self,
        v_theta: Float[Array, "Ny Nx"],
        v_phi: Float[Array, "Ny Nx"],
        spectral: bool = False,
    ) -> Float[Array, "Ny Nx"]:
        """
        Divergence of a vector field (V_theta, V_phi) on the sphere.

            div V = 1/(R*sin(theta)) * [d(V_theta*sin(theta))/d_theta + dV_phi/d_phi]

        Parameters
        ----------
        v_theta : Float[Array, "Ny Nx"]
            Colatitude component (physical space).
        v_phi : Float[Array, "Ny Nx"]
            Longitude component (physical space).
        spectral : bool
            Unused (reserved for API consistency; inputs expected in physical space).

        Returns
        -------
        div : Float[Array, "Ny Nx"]
            Scalar divergence field.
        """
        R = self.grid.Ly / jnp.pi
        sin_theta = jnp.sin(self.grid.y)[:, None]  # (Ny, 1)

        d_vs_dtheta = self._d_dtheta(v_theta * sin_theta)  # (Ny, Nx)
        d_vp_dphi = self._d_dphi(v_phi)  # (Ny, Nx)

        return (d_vs_dtheta + d_vp_dphi) / (R * sin_theta)

    def curl(
        self,
        v_theta: Num[Array, "Nlat Nlon"],
        v_phi: Num[Array, "Nlat Nlon"],
        spectral: bool = False,
    ) -> Float[Array, "Nlat Nlon"]:
        """Scalar (radial) vorticity (∇×V)·r̂ of a tangent field V on the sphere.

            (∇×V)·r̂ = (1 / (R·sin θ)) · [∂(V_φ·sin θ)/∂θ − ∂V_θ/∂φ]

        This is the standard GFD sign convention: for solid-body rotation
        V_φ = Ω R sin θ the formula returns the planetary vorticity
        2 Ω cos θ, positive in the northern hemisphere.

        Parameters
        ----------
        v_theta : Num[Array, "Nlat Nlon"]
            Colatitude component.
        v_phi : Num[Array, "Nlat Nlon"]
            Longitude component.
        spectral : bool
            Unused (reserved for API consistency).

        Returns
        -------
        Float[Array, "Nlat Nlon"]
            Scalar vorticity.
        """
        R = self.grid.Ly / jnp.pi
        sin_theta = jnp.sin(self.grid.y)[:, None]  # (Nlat, 1)

        d_vt_dphi = self._d_dphi(v_theta)
        d_vs_dtheta = self._d_dtheta(v_phi * sin_theta)

        # Standard curl convention (positive in NH for solid-body rotation):
        return (d_vs_dtheta - d_vt_dphi) / (R * sin_theta)

    def laplacian(
        self,
        u: Num[Array, "Nlat Nlon"],
        spectral: bool = False,
    ) -> Num[Array, "Nlat Nlon"]:
        """Scalar Laplace–Beltrami operator on the sphere.

        In spectral space:

            ∇² û(l, m) = −l(l+1)/R² · û(l, m)

        Parameters
        ----------
        u : Num[Array, "Nlat Nlon"]
            Physical field, or SHT coefficients if ``spectral=True``.
        spectral : bool
            If ``True``, ``u`` is already in spectral space.

        Returns
        -------
        Num[Array, "Nlat Nlon"]
            Real (float) array in physical space when ``spectral=False``;
            complex SHT coefficients when ``spectral=True``.
        """
        return self.iterated_laplacian(u, n=1, spectral=spectral)

    def iterated_laplacian(
        self,
        u: Num[Array, "Nlat Nlon"],
        n: int = 1,
        spectral: bool = False,
    ) -> Num[Array, "Nlat Nlon"]:
        """Iterated Laplacian ∇^(2n) — useful for hyperdiffusion.

        In spectral space:

            ∇^(2n) û(l, m) = [−l(l+1)/R²]ⁿ · û(l, m)

        Parameters
        ----------
        u : Num[Array, "Nlat Nlon"]
            Physical field or SHT coefficients.
        n : int
            Number of Laplacian applications (≥ 1).  ``n=2`` is the
            biharmonic ∇⁴, etc.
        spectral : bool
            If ``True``, ``u`` is already spectral and the result stays
            spectral; otherwise the function transforms to and from
            physical space.

        Returns
        -------
        Num[Array, "Nlat Nlon"]
            ∇^(2n) u.  Real-valued (float) when ``spectral=False``; complex
            SHT coefficients when ``spectral=True``.

        Examples
        --------
        >>> lap_u = deriv.iterated_laplacian(u, n=1)
        >>> bih_u = deriv.iterated_laplacian(u, n=2)  # biharmonic ∇⁴ u
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        R = self.grid.Ly / jnp.pi
        u_hat = u if spectral else self.grid.transform(u)
        l = self.grid.l  # (Nl,)
        lap_eig = -(l * (l + 1)) / (R**2)  # (Nl,)
        eig_n = lap_eig**n  # (Nl,)
        out_hat = eig_n[:, None] * u_hat  # (Nl, Nm)
        if spectral:
            return out_hat
        return self.grid.transform(out_hat, inverse=True)

    def biharmonic(
        self,
        u: Num[Array, "Nlat Nlon"],
        spectral: bool = False,
    ) -> Num[Array, "Nlat Nlon"]:
        """Biharmonic operator ∇⁴ u (alias for ``iterated_laplacian(u, n=2)``).

        ∇⁴ û(l, m) = [l(l+1)/R²]² · û(l, m)

        Returns a real (float) array when ``spectral=False`` and complex
        SHT coefficients when ``spectral=True``.
        """
        return self.iterated_laplacian(u, n=2, spectral=spectral)

    def advection_scalar(
        self,
        v_theta: Num[Array, "Nlat Nlon"],
        v_phi: Num[Array, "Nlat Nlon"],
        q: Num[Array, "Nlat Nlon"],
    ) -> Float[Array, "Nlat Nlon"]:
        """Pseudo-spectral scalar advection (V·∇) q.

        Evaluates the gradient of q spectrally, then multiplies by V
        in physical space:

            (V·∇) q = V_θ · ∇_θ q + V_φ · ∇_φ q

        With ``grid.dealias="2/3"``, q and the product are truncated with
        ``grid.dealias_filter()``.  V is used as given, because its components
        are not smooth scalars on the sphere: the result is free of aliasing
        when V comes from a truncated ψ and χ.  With ``dealias=None`` nothing
        is truncated.
        """
        if self.grid.dealias is None:
            grad_theta_q, grad_phi_q = self.gradient(q)
            return v_theta * grad_theta_q + v_phi * grad_phi_q
        mask = self.grid.dealias_filter()
        q_hat = mask * self.grid.transform(q)
        grad_theta_q, grad_phi_q = self.gradient(q_hat, spectral=True)
        product = v_theta * grad_theta_q + v_phi * grad_phi_q
        product_hat = mask * self.grid.transform(product)
        return self.grid.transform(product_hat, inverse=True)
