"""A mixed swept CSM coupled to an outward diffusing, shrinking wind.

The single scalar behind the shock is radiation energy, not a second
hydrodynamic shell. Its specific energy is uniform in swept CSM mass. The
upstream interface is one-way for diffusion. Sweeping transfers energy in
the opposite direction through a separate geometric term.

Units: x = r/R_in, y = t/t_d, energy = 4*pi*R_in**3*u0. At exit the original
mass distribution is retained as the reference mesh for homologous cooling.
"""

import numba
import numpy as np

from . import csm
from .csm_conservative import _implicit
from .csm_remap import _times, _vol


@numba.njit(cache=True)
def _interaction(dy, radius, heat, outer, slope, beta, cells, history):
    """Backward Euler ALE control volumes. Cell 0 is the swept energy pool.

    Across a moving face the fitted relative transfer is
    g*(u_left-u_right) - dV*u_right. Only the first face restricts the
    diffusive term to be nonnegative. The same signed transfer appears
    with opposite signs in the two balances. At zero remaining width the
    upstream energy enters the pool and the Robin law acts directly on it.
    """
    n = len(dy)
    pool, ahead, surface = np.zeros(n), np.zeros(n), np.zeros(n)
    loss, capture = np.zeros(n), np.zeros(n)
    u = np.zeros(cells + 1)
    rhs = np.empty_like(u)
    ratio = np.empty_like(u)
    vol = np.empty_like(u)
    g = np.empty_like(u)
    sweep = np.zeros_like(u)
    prev = np.linspace(1.0, outer, cells + 1)
    faces = prev.copy()
    prev_pool = 0.0
    exp = 3.0 - slope
    for k in range(n):
        lo, hi = radius[k], radius[k + 1]
        dt = dy[k]
        width = (outer - hi) / cells
        # Pool energy = u_sh * M_swept / rho_sh.
        vol[0] = hi**slope * np.expm1(exp * np.log(hi)) / exp
        rhs[0] = prev_pool + heat[k]
        if hi == outer:
            captured = ahead[k - 1] if k else 0.0
            g0 = outer ** (4.0 + slope) / beta
            u[0] = (rhs[0] + captured) / (vol[0] + dt * g0)
            surface[k] = g0 * u[0]
            capture[k] = captured
            loss[k] = dt * surface[k]
            u[1:] = 0.0
        else:
            for j in range(cells):
                faces[j] = hi + j * width
                mid = (prev[j] + faces[j]) * 0.5
                swept = _vol(prev[j], faces[j])
                sweep[j] = swept
                spacing = (
                    0.5 * (outer - 0.5 * (lo + hi)) / cells if j == 0 else (outer - 0.5 * (lo + hi)) / cells
                )
                conductance = dt * outer**2 * mid ** (2.0 + slope) / spacing
                if swept > 0.0:
                    pe = swept / conductance
                    conductance = swept / np.expm1(pe) if pe < 700.0 else 0.0
                g[j] = conductance
                rhs[j + 1] = u[j + 1] * _vol(prev[j], prev[j + 1])
            for j in range(cells):
                vol[j + 1] = _vol(faces[j], faces[j + 1])
            surf = outer ** (4.0 + slope) / (beta + 0.5 * width)
            g[cells] = dt * surf
            # A trial with the open interface determines the sign. In the
            # closed branch only the geometric sweep persists. Before contact
            # the zero-capacity pool simply passes the incident Ni radiation.
            for trial in range(2):
                carry, sink = 0.0, 0.0
                for j in range(cells + 1):
                    sink += vol[j]
                    inv = 1.0 / (sink + g[j])
                    u[j] = (rhs[j] + carry) * inv
                    ratio[j] = (g[j] + sweep[j]) * inv
                    carry = g[j] * u[j]
                    sink *= ratio[j]
                for j in range(cells - 1, -1, -1):
                    u[j] += ratio[j] * u[j + 1]
                if u[0] >= u[1] or vol[0] == 0.0 or g[0] == 0.0:
                    break
                g[0] = 0.0
            capture[k] = sweep[0] * u[1]
            loss[k] = g[0] * (u[0] - u[1]) if hi > 1.0 else heat[k]
            surface[k] = surf * u[-1]
            ahead[k] = np.dot(vol[1:], u[1:])
            prev[:] = faces
        pool[k] = vol[0] * u[0]
        prev_pool = pool[k]
        if history is not None:
            history[k + 1] = u
    return pool, ahead, surface, loss, capture


def _cooling_mesh(outer, slope, cells):
    # Mass-based integration weights. The final node lies on the emitting
    # surface, so constant specific energy gives exactly the pool trace there.
    z = np.linspace(-1.0, 1.0, cells + 1)
    edges = 1.0 + (outer - 1.0) * 0.5 * (1.0 + np.tanh(5.0 * z) / np.tanh(5.0))
    edges[0], edges[-1] = 1.0, outer
    x = 0.5 * (edges[1:] + edges[:-1])
    x[-1] = outer
    exp = 3.0 - slope
    mass = edges[:-1] ** exp * np.expm1(exp * np.log1p(np.diff(edges) / edges[:-1])) / exp
    weights = mass * x**slope
    face = outer**2 * edges[1:-1] ** (2.0 + slope) / np.diff(x)
    return edges, x, mass, weights, face


@numba.njit(cache=True)
def _cool(dy, a, weights, face, boundary, initial, injection, history):
    """Evolve a^4 u with a prescribed Ni input through the inner face."""
    q = initial.copy()
    ratio, rhs = np.empty_like(q), np.empty_like(q)
    stored = np.empty(len(dy) + 1)
    flux = np.empty_like(stored)
    stored[0] = np.dot(weights, q)
    flux[0] = boundary * q[-1]
    if history is not None:
        history[0] = q
    for k in range(len(dy)):
        step = a[k + 1]
        rhs[:] = weights * q
        rhs[0] += step * injection[k]
        edge = boundary / step**2
        _implicit(rhs, q, ratio, weights, face, edge, step * dy[k])
        stored[k + 1] = np.dot(weights, q) / step
        flux[k + 1] = edge * q[-1]
        if history is not None:
            history[k + 1] = q / step**4
    return stored, flux


def _grid(p, shock, offset, combined):
    sc = shock["scales"]
    timing = dict(exit_power=4, cooling_power=5, interaction_fraction=0.6)
    if not combined:
        return _times(p, shock, **timing), 0
    # Include the interval between explosion at R0 and first contact. Keep
    # this inside the same Ny budget, including in the zero-nickel control.
    count = max(1, p["N_t"] // 20)
    reduced = dict(p, N_t=p["N_t"] - count, t_max_days=p["t_max_days"] + offset / csm.DAY)
    y = _times(reduced, shock, **timing)
    start = offset / sc["t_d"]
    pre = start + (y[0] - start) * np.linspace(0.0, 1.0, count + 1)[:-1] ** 2
    return np.r_[pre, y], count


def _check_budget(label, residual, scale):
    if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 1.0e-8 * scale:
        raise csm.NonPhysicalModelError(f"moving_shell {label} balance failed.")


def _shock_heat(p, shock, radius):
    """Integrate mechanical fluxes independently of the CSM radiation steps.

    Use the ODE derivatives for cubic interpolation on its own knots. Split
    at each radiation sample and ODE knot before Simpson integration. All
    returned increments are in erg, prior to radiative efficiency factors.
    """
    from scipy.interpolate import CubicHermiteSpline

    sc = shock["scales"]
    if shock["solver_kind"] == "numba":
        x, t, z, w = (shock[k + "_sh_grid"] for k in ("x", "y", "z", "w"))
    else:
        x, z, w = shock["solver"].y
        t = shock["solver"].t
    dx = np.diff(x)
    if np.any(dx <= 0.0) or np.any(w <= 0.0):
        raise csm.NonPhysicalModelError("Shock trajectory must be strictly outward.")
    rhs = csm._shock_rhs(y_sh=t, state=(x, z, w), p=p, scales=sc)
    knots = np.union1d(x[(x > 1.0) & (x < p["x_max"])], radius)
    sample = np.empty(2 * len(knots) - 1)
    sample[::2], sample[1::2] = knots, 0.5 * (knots[:-1] + knots[1:])
    slopes = np.column_stack((1.0 / w, rhs[1] / w, rhs[2] / w))
    clock, shell, speed = CubicHermiteSpline(x, np.column_stack((t, z, w)), slopes)(sample).T
    if np.any(speed <= 0.0) or np.any(shell <= 0.0):
        raise csm.NonPhysicalModelError("Invalid interpolated shock trajectory.")
    velocity = sample / clock
    rel = np.maximum(velocity - speed, 0.0)
    mass = 4.0 * np.pi * p["R_in"] ** 3 * sc["rho_0"]
    kin = 0.5 * mass * sc["v_max"] ** 2
    dm = sc["A1"] * sample**2 * csm._f_rho_ej(sample, clock, p, sc) * rel / speed
    index = np.searchsorted(radius, knots[1:]) - 1

    def integrate(v):
        integral = kin * np.diff(knots) * (v[:-1:2] + 4.0 * v[1::2] + v[2::2]) / 6.0
        return np.bincount(index, weights=integral, minlength=len(radius) - 1)

    i = 2 * np.searchsorted(knots, radius)
    return (
        integrate(sample ** (2.0 - p["s"]) * speed**2),
        integrate(dm * rel**2),
        integrate(dm * velocity**2),
        kin * shell[i] * speed[i] ** 2,
    )


def solve_shell(p, theta, return_full, *, store_history=False, nickel=None):
    if store_history and not return_full:
        raise ValueError("store_history requires return_full=True.")
    if p["shock_kernel_cells"] != 2 or p["shock_kernel_width"] != 0.0:
        raise ValueError("Shock deposition kernels do not apply to moving_shell.")
    if nickel is not None:
        p = csm._finite_shock_params(p, pure_csm=False)
    shock = csm._solve_shock_ode(p)
    sc = shock["scales"]
    rin, outer, slope = p["R_in"], p["x_max"], p["s"]
    cells, td = p["N_x"], sc["t_d"]
    unit = 4.0 * csm.PI * rin**3 * sc["u0"]
    beta = sc["beta_int"]
    offset = nickel["R0"] / sc["v_max"] if nickel else 0.0
    y, contact = _grid(p, shock, offset, nickel is not None)
    end = np.searchsorted(y, shock["y_end"])
    a, _, _, r, z, w = csm._build_expansion_profile(y, shock, p, sc)
    r = np.clip(r, 1.0, outer)
    r[: contact + 1], r[end:] = 1.0, outer
    times = y * td - offset
    if nickel:
        times[0] = 0.0
    dt = np.diff(times)
    dy = dt / td
    if np.any(dt <= 0.0) or np.any(np.diff(r) < 0.0) or end <= contact:
        raise csm.NonPhysicalModelError("Unresolved shock or time grid.")
    edges, x, mass, weights, face = _cooling_mesh(outer, slope, cells)
    fs, rs, incident, kinetic = _shock_heat(p, shock, r[contact : end + 1])

    def pad(increments):
        return np.pad(increments, (contact, len(dt) - end))

    forward = pad(fs * p["eps_sh"])
    reverse = pad(rs * p.get("eps_rs", p["eps_sh"])) if p["reverse_shock"] else np.zeros_like(dt)
    heat = forward + reverse
    kinetic_err = kinetic[1:] - kinetic[0] + np.cumsum(fs + rs - incident)
    if (
        not np.all(np.isfinite(kinetic_err))
        or np.max(np.abs(kinetic_err)) > 1.0e-5 * p["E_sn"]
        or heat.sum() > p["E_sn"] * (1.0 + 1.0e-6)
    ):
        raise csm.NonPhysicalModelError("Invalid shock energy budget.")
    ni = {}
    if nickel:
        from .csm_shell_ni import transport

        ni = transport(times, p, sc, nickel, store_history)
    transfer = ni.get("dE_ni_transfer", np.zeros_like(dt))
    inputs = heat + transfer
    hist = np.zeros((end + 1, cells + 1)) if store_history else None
    pool, upstream, surface, loss, capture = _interaction(
        dy[:end], r[: end + 1], inputs[:end] / unit, outer, slope, beta, cells, hist
    )
    initial = pool[-1] / mass.sum() * x ** (-slope)
    cool_hist = np.zeros((len(y) - end, cells)) if store_history else None
    energy, cool_flux = _cool(
        dy[end:],
        a[end:],
        weights,
        face,
        outer ** (4.0 + slope) / beta,
        initial,
        transfer[end:] / unit,
        cool_hist,
    )
    stored = np.r_[pool + upstream, energy[1:]] * unit
    lum = np.r_[surface, cool_flux[1:]] * (unit / td)
    escaped = dt * lum
    work = np.zeros_like(dt)
    work[end:] = unit * energy[:-1] * (np.diff(a[end:]) / a[end + 1 :])
    residual = stored + np.cumsum(escaped) + np.cumsum(work) - np.cumsum(inputs)
    scale = inputs.sum()
    pool_err = np.diff(np.r_[0.0, pool]) * unit - inputs[:end] + (loss - capture) * unit
    front_err = np.diff(np.r_[0.0, upstream]) * unit + escaped[:end] - (loss - capture) * unit
    _check_budget("pool", pool_err, scale)
    _check_budget("upstream", front_err, scale)
    _check_budget("CSM", residual, scale)
    _check_budget("CSM steps", np.diff(np.r_[0.0, stored]) + escaped + work - inputs, scale)
    _check_budget("handoff", np.array([energy[0] - pool[-1]]), scale / unit)
    _check_budget("flux", np.array([cool_flux[0] - surface[-1]]), surface[-1])
    if (
        not np.isfinite(lum).all()
        or min(lum.min(), pool.min(), upstream.min(), stored.min(), loss.min(), capture.min()) < 0.0
    ):
        raise csm.NonPhysicalModelError("Invalid moving_shell energy or luminosity.")
    phase = np.where(y[1:] > y[end], 2, (y[1:] > shock["y_diff_end"]).astype(np.int8))
    temp, ph, rout = csm._photosphere(lum, a[1:], r[1:], phase, p, sc)
    temp[lum == 0.0] = 0.0
    ph[lum == 0.0] = rout[lum == 0.0]
    decay = ni.get("dE_decay", np.zeros_like(dt))
    gamma = ni.get("dE_gamma_escape", np.zeros_like(dt))
    ej = ni.get("E_ej", np.zeros_like(dt))
    ej_work = ni.get("dE_ej_pdv", np.zeros_like(dt))
    total = stored + ej + np.cumsum(escaped + gamma + work + ej_work) - np.cumsum(heat + decay)
    _check_budget("total", total, heat.sum() + decay.sum())
    if not return_full:
        return times[1:], lum, temp, ph
    active = (y >= y[contact]) & (y <= y[end])
    powers = csm._precompute_sources(y, edges, p, sc, active, r, w, power_only=True)
    handoff = dict(
        mapping="uniform_specific_energy",
        E_heat_erg=heat.sum(),
        E_ni_transfer_erg=transfer[:end].sum(),
        E_escaped_erg=escaped[:end].sum(),
        E_remaining_erg=stored[end - 1],
        E_before_erg=stored[end - 1],
        E_after_erg=energy[0] * unit,
        L_before_erg_s=lum[end - 1],
        L_after_erg_s=cool_flux[0] * unit / td,
    )
    interaction = dict(
        E_pool=pool * unit,
        E_ahead=upstream * unit,
        E_remaining=stored[:end],
        dE_outward=loss * unit,
        dE_swept=capture * unit,
        pool_residual=pool_err,
        ahead_residual=front_err,
        E_heat=np.cumsum(heat[:end]),
        E_escaped=np.cumsum(escaped[:end]),
        E_ni_transfer=np.cumsum(transfer[:end]),
        residual=residual[:end],
    )
    return dict(
        solver_mode="moving_shell",
        theta=tuple(theta),
        params=p,
        scales=sc,
        t_s=times[1:],
        initial_time_s=times[0],
        t_day=times[1:] / csm.DAY,
        y_grid=y[1:],
        x_grid=x,
        extra_steps=len(dt) - p["N_t"],
        dt_s=dt,
        shock_start_day=times[contact] / csm.DAY,
        shock_end_day=times[end] / csm.DAY,
        shock_end_index=end - 1,
        precontact_steps=contact,
        shock_active=active[1:],
        diffusion_boundary_crossing_day=(shock["t_diff_end_days"] - offset / csm.DAY),
        L_bol=lum,
        L_surface=lum,
        L_outer_grid=lum,
        R_ph=ph,
        R_out=rout,
        T_eff=temp,
        expansion_factor=a[1:],
        radiative_phase_code=phase,
        cooling_phase=phase == 2,
        x_sh=r[1:],
        z_sh=z[1:],
        R_sh=rin * r[1:] * a[1:],
        v_sh=w[1:] * sc["v_max"],
        reverse_shock=p["reverse_shock"],
        L_sh_step_average=heat / dt,
        L_sh_heat=powers["L_sh_heat"][1:],
        L_forward_shock=powers["L_forward_shock"][1:],
        L_reverse_shock=powers["L_reverse_shock"][1:],
        dynamics=dict(
            K_shell=kinetic,
            dK_incident=incident,
            dE_fs_diss=fs,
            dE_rs_diss=rs,
            dE_nonthermalized=fs + rs - heat[contact:end],
            residual=kinetic_err,
        ),
        dE_fs=forward,
        dE_rs=reverse,
        dE_escaped=escaped,
        dE_pdv=work,
        E_heat=np.cumsum(heat),
        E_rad=stored,
        E_escaped=np.cumsum(escaped),
        E_injected=np.cumsum(inputs),
        E_pdv=np.cumsum(work),
        energy_residual=residual,
        E_ad=np.cumsum(work),
        E_ni_transfer=np.cumsum(transfer),
        E_decay=np.cumsum(decay),
        E_gamma_escape=np.cumsum(gamma),
        E_ej_pdv=np.cumsum(ej_work),
        L_bol_diffusion=lum,
        L_fs=powers["L_forward_shock"][1:],
        L_rs=powers["L_reverse_shock"][1:],
        diffusion_phase=phase == 0,
        shock_following_phase=phase == 1,
        relative_energy_residual=residual / np.maximum(np.cumsum(inputs), 1.0e-300),
        step_residual=np.diff(np.r_[0.0, stored]) + escaped + work - inputs,
        global_residual=total,
        global_step_residual=(
            np.diff(np.r_[0.0, stored + ej]) + escaped + gamma + work + ej_work - heat - decay
        ),
        interaction=interaction,
        handoff=handoff,
        interaction_e_hist=hist,
        cooling_e_hist=cool_hist,
        exit_profile=dict(
            faces_cm=edges * rin,
            e=initial,
            energy_erg=initial * weights * unit,
            mass_g=p["M_csm"] * mass / mass.sum(),
            weights=weights,
            rho_g_cm3=sc["rho_0"] * x ** (-slope),
        ),
        **ni,
    )
