"""Conservative Ni->Co ejecta to CSM coupling on the actual radiation steps."""

import numba
import numpy as np

from transfit.constants import C_LIGHT, EPSILON_NI, EPSILON_CO, TAU_NI, TAU_CO
from transfit.exceptions import NonPhysicalModelError
from . import nickel
from .csm_conservative import _implicit


def _decay_steps(t, mni, tg):
    """Integrate both decay exponentials exactly, and leakage by quadrature.

    Gauss nodes in emitted-energy coordinates keep very long late steps
    well behaved. Split at the gamma transition to resolve short early times.
    """
    edges = np.union1d(t, np.geomspace(tg / 8.0, tg * 32.0, 21))
    edges = edges[(edges >= t[0]) & (edges <= t[-1])]
    k = np.searchsorted(t, edges[1:]) - 1
    z, w = np.polynomial.legendre.leggauss(8)
    decay = np.zeros(len(edges) - 1)
    dep = np.zeros_like(decay)
    leak = np.zeros_like(decay)
    for power, tau in ((EPSILON_NI - EPSILON_CO, TAU_NI), (EPSILON_CO, TAU_CO)):
        interval = -np.expm1(-np.diff(edges) / tau)
        amount = mni * power * tau * np.exp(-edges[:-1] / tau) * interval
        sample = edges[:-1, None] - tau * np.log1p(-interval[:, None] * ((1.0 + z) / 2.0))
        depth = (tg / sample) ** 2
        decay += amount
        dep += amount * ((-np.expm1(-depth)) @ (0.5 * w))
        leak += amount * (np.exp(-depth) @ (0.5 * w))
    return tuple(np.bincount(k, weights=v, minlength=len(t) - 1) for v in (decay, dep, leak))


@numba.njit(cache=True)
def _evolve(dt, a, deposited, f, vol, density, centre, source, direct, count, edge, hist):
    """State u is in erg per dimensionless volume. Integrate a*u implicitly.

    First apply adiabatic losses to the previous state. Swept radiation
    leaves in this same interval, including the last disappearing cut cell.
    The ejecta has no external heating except deposited radioactive energy.
    """
    n = len(f) - 1
    u = np.zeros(n)
    g, rhs, ratio = np.empty(n), np.empty(n), np.empty(n)
    stored = np.zeros(len(dt))
    work = np.zeros_like(stored)
    diffused, swept = np.zeros_like(stored), np.zeros_like(stored)
    for k in range(len(dt)):
        i = k + 1
        m = count[i]
        norm = a[k] / a[i]
        if k:
            work[k] = stored[k - 1] * (1.0 - norm)
        for j in range(count[k]):
            swept[k] += norm * u[j] * (vol[k, j] - vol[i, j])
        if m:
            for j in range(m - 1):
                g[j] = (
                    2.0
                    * f[j + 1] ** 2
                    / ((density[i, j] + density[i, j + 1]) * (centre[i, j + 1] - centre[i, j]))
                )
            weight = np.dot(source[i, :m], vol[i, :m])
            coeff = deposited[k] * (1.0 - direct[k]) / weight if weight > 0.0 else 0.0
            for j in range(m):
                rhs[j] = vol[i, j] * (norm * u[j] + coeff * source[i, j])
            _implicit(rhs[:m], u[:m], ratio[:m], vol[i, :m], g[:m], edge[k], a[i] * dt[k])
            diffused[k] = a[i] * dt[k] * edge[k] * u[m - 1]
            stored[k] = np.dot(u[:m], vol[i, :m])
            if hist is not None:
                hist[i, :m] = u[:m] * vol[i, :m]
    return stored, work, diffused, swept


def transport(t, p, sc, ni, history):
    """Same finite profiles, mass mixing and receding photosphere as Nickel."""
    qmin = nickel._PROFILE_Q_MIN
    profile, delta, n = p["density_profile"], p["delta_inner"], p["n"]
    args = profile, delta, n
    mass, r0 = p["M_ej"], ni["R0"]
    tg = nickel._central_gamma_timescale(mass, np.sqrt(2.0 * p["E_sn"] / mass), ni["kg"], *args, qmin, 1.0)
    decay, dep, leak = _decay_steps(t, ni["mni"], tg)
    rho = mass / (4.0 * np.pi * r0**3 * nickel._q_profile_moment(qmin, 1.0, 2.0, *args))
    tau = rho * ni["kej"] * r0
    t_diff = 3.0 * tau * r0 / C_LIGHT
    a = 1.0 + t * sc["v_max"] / r0
    q_ph = nickel._q_photosphere_radius(a, tau, *args)
    q_heat = nickel._q_mass_fraction_to_radius(ni["fni"], qmin, *args)
    f = np.linspace(qmin, 1.0, p["N_x"] + 1)
    _, vol, density, centre, source, direct, count = nickel._photospheric_cell_geometry(
        f, q_heat, 1.0, q_ph, *args
    )
    # Marshak surface coefficient at the edge of the last active cell.
    centre_last = centre[np.arange(len(t)), np.maximum(count - 1, 0)]
    d = nickel._eta_q(q_ph, *args)
    edge = q_ph**2 / (d * np.maximum(q_ph - centre_last, 0.0) + 4.0 * a**2 / (3.0 * tau))
    energy_hist = np.zeros_like(vol) if history else None
    stored, work, diffused, swept = _evolve(
        np.diff(t) / t_diff,
        a,
        dep,
        f,
        vol,
        density,
        centre,
        source,
        direct[1:],
        count,
        edge[1:],
        energy_hist,
    )
    thin = dep * direct[1:]
    transfer = diffused + swept + thin
    err = stored + np.cumsum(work + transfer) - np.cumsum(dep)
    if (
        not np.isfinite(err).all()
        or np.max(abs(err)) > 1.0e-9 * dep.sum()
        or np.any(stored < 0.0)
        or np.any(transfer < 0.0)
        or np.max(abs(decay - dep - leak)) > 1.0e-12 * decay.sum()
    ):
        raise NonPhysicalModelError("Ejecta radiation budget failed.")
    return dict(
        dE_decay=decay,
        dE_gamma_escape=leak,
        dE_deposited=dep,
        dE_ej_diffused=diffused,
        dE_ej_swept=swept,
        dE_ej_thin=thin,
        E_ej=stored,
        dE_ej_pdv=work,
        dE_ni_transfer=transfer,
        ejecta_residual=err,
        ejecta_cell_energy=energy_hist,
        q_ph_ej=q_ph[1:],
        t_gamma_s=tg,
        density_profile=profile,
        L_ni_ejecta=transfer / np.diff(t),
        L_ni_injected=transfer / np.diff(t),
        L_ni_direct=np.zeros_like(dep),
    )
