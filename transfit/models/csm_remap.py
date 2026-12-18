"""Pure CSM with a moving shock and a conservative full-wind cooling handoff.

The upstream domain ends at the physical outer edge. Only this domain diffuses
during interaction. Track total heating minus radiative escape at every step.
Only legacy overlap mapping records swept shells.
Units: x=r/R_in, y=t/t_d, e=u/u0, energy in 4*pi*R_in**3*u0.
"""
import math

import numba
import numpy as np

from . import csm


@numba.njit(cache=True, inline="always")
def _vol(a, b):
    return (b - a) * (a*a + a*b + b*b) / 3.


@numba.njit(cache=True)
def _advance(y, shock_x, heat, outer, slope, beta, photo, cells, history,
             record_sweep=False, residual=None):
    """Implicit moving finite volumes. The final volumes may vanish exactly.

    The integrated relative flux at an interior face is
    g*(e_left-e_right) - swept_volume*e_right. Exponential fitting resolves
    the advective limit. The shock prescribes lab-frame flux. Only the
    optional legacy overlap map needs the moving-face transfer history.
    """
    n = len(y)
    active, surface, observed = np.zeros(n), np.zeros(n), np.zeros(n)
    swept = np.zeros(n) if record_sweep else None
    edges = np.linspace(shock_x[0], outer, cells + 1)
    volumes = _vol(edges[:-1], edges[1:])
    u = np.zeros(cells)
    ratio = np.empty(cells)
    for k in range(1, n):
        dt = y[k] - y[k-1]
        lo, hi = shock_x[k-1], shock_x[k]
        mid = (lo + hi) * .5
        dx = (outer - mid) / cells
        width = (outer - hi) / cells
        if dx <= 0.:
            raise ValueError("Degenerate interaction interval before shock exit.")
        # Eliminate the boundary trace using the same exponential fit on
        # the inner half-cell. The deposited heat is split only once.
        dv = _vol(lo, hi)
        pe0 = dv * (.5 * dx) / (dt * outer**2 * mid**(2. + slope))
        to_front = heat[k-1] * np.exp(-pe0)
        edges[0] = hi
        left, sink_left, rhs_left = 0., dv, 0.
        for i in range(cells):
            if i + 1 == cells:
                face = outer
                motion = 0.
                g = dt * outer**(4. + slope) / (beta + .5*dx)
            else:
                face = hi + (i+1)*width
                motion = _vol(edges[i+1], face)
                x = mid + (i+1)*dx
                g = dt * outer**2 * x**(2. + slope) / dx
                if motion > 0.:
                    pe = motion / g
                    g = motion / np.expm1(pe) if pe < 700. else 0.
            rhs = volumes[i]*u[i] + left*rhs_left
            if i == 0:
                rhs += to_front
            volumes[i] = _vol(edges[i], face)
            edges[i+1] = face
            # Thomas elimination with the non-diffusive diagonal kept
            # separately to avoid cancellation as the domain collapses.
            sink = volumes[i] + sink_left
            inv = 1. / (sink + g)
            u[i] = rhs * inv
            ratio[i] = (g + motion) * inv
            sink_left = sink * ratio[i]
            left, rhs_left = g, u[i]
        for i in range(cells-2, -1, -1):
            u[i] += ratio[i]*u[i+1]
        if swept is not None:
            swept[k] = dv*u[0] + heat[k-1]*(-np.expm1(-pe0))
        active[k] = np.dot(volumes, u)
        surface[k] = g*u[-1]/dt
        if residual is not None:
            # Local finite-volume balance. The geometric flux dv*u[0] is
            # part of the moving boundary, not another radiative loss.
            residual[k-1] = (active[k] - active[k-1] + g*u[-1]
                             - (to_front - dv*u[0]))
        if history is not None:
            history[k] = u
        # Flux diagnostic only. The energy budget always uses the outer face.
        if photo >= outer or hi >= outer:
            observed[k] = surface[k]
        elif photo <= hi:
            observed[k] = heat[k-1]/dt
        else:
            pos = (photo - hi) / width
            j = min(int(pos), cells-1)
            f0 = heat[k-1]/dt if j == 0 else (
                outer**2 * (mid+j*dx)**(2.+slope) * (u[j-1]-u[j])/dx)
            f1 = surface[k] if j+1 == cells else (
                outer**2 * (mid+(j+1)*dx)**(2.+slope) * (u[j]-u[j+1])/dx)
            observed[k] = f0 + (pos-j)*(f1-f0)
    return active, swept, surface, observed


@numba.njit(cache=True)
def _remap(x, radius, swept, beta, slope, surface):
    """Integrate swept energy over the old cooling stencil's control volumes.

    Boundary nodes impose algebraic flux conditions and carry no independent
    energy. The adjacent interior nodes therefore include the end half-cells.
    """
    dx = x[1] - x[0]
    faces = np.empty(len(x)-1)
    faces[0], faces[-1] = x[0], x[-1]
    faces[1:-1] = .5*(x[1:-2] + x[2:-1])
    # A swept interval has constant mean energy density, hence interpolation
    # of cumulative energy is linear in r^3. Avoid subtracting large cumulative
    # energies for faint outer shells by integrating the overlaps directly.
    energy = np.zeros(len(x)-2)
    j = 0
    for k in range(1, len(radius)):
        a, b = radius[k-1], radius[k]
        if b <= a:
            continue
        density = swept[k] / _vol(a, b)
        while j+1 < len(energy) and faces[j+1] <= b:
            energy[j] += density * _vol(a, faces[j+1])
            a = faces[j+1]
            j += 1
        energy[j] += density * _vol(a, b)
    # The cooling Robin stencil fixes the last independent energy for a
    # given surface flux. Only exchange energy between the outer two bins.
    # If this would empty more than the adjacent bin, keep the overlap map.
    # Borrowing from deep layers artificially brightens the cooling tail.
    raw = energy.copy()
    target = surface * (beta + dx) / x[-1]**(4. + slope) * dx * x[-2]**2
    pair = raw[-2] + raw[-1]
    resolved = 0. <= target <= pair
    if resolved:
        energy[-2] = pair - target
        energy[-1] = target
    e = np.empty_like(x)
    e[1:-1] = energy / (dx * x[1:-1]**2)
    e[0] = e[1]
    e[-1] = e[-2] * beta / (beta + dx)
    return e, energy, faces, raw, resolved


def _mass_handoff(x, remaining, beta, slope, surface):
    """Keep the exit flux in the cooling stencil and mix the interior by mass.

    All energies here are in units of 4*pi*R_in**3*u0. The outer Robin
    boundary has no energy of its own. The last free node sets its flux.
    """
    dx = x[1] - x[0]
    faces = np.empty(len(x)-1)
    faces[0], faces[-1] = x[0], x[-1]
    faces[1:-1] = .5*(x[1:-2]+x[2:-1])
    exponent = 3. - slope
    weights = faces[:-1]**exponent * np.expm1(exponent*np.log1p(np.diff(faces)/faces[:-1]))
    mass = weights/weights.sum()
    raw = remaining*mass
    # At a=1 the surface luminosity in solver units is
    # x_out**(4+s) * e[-2] / (beta + dx).
    target = surface*(beta+dx)/x[-1]**(4.+slope)*dx*x[-2]**2
    if not np.isfinite(target) or target < 0. or target > remaining:
        raise csm.NonPhysicalModelError(
            "Exit flux requires more radiation than the available CSM energy "
            "or is invalid. Refine Nx to resolve the outer layer.")
    energy = np.empty_like(mass)
    energy[-1] = target
    energy[:-1] = (remaining-target)*(mass[:-1]/mass[:-1].sum())
    e = np.empty_like(x)
    e[1:-1] = energy/(dx*x[1:-1]**2)
    e[0] = e[1]
    e[-1] = e[-2]*beta/(beta+dx)
    return e, energy, faces, raw, mass


def _times(p, shock, *, exit_power=2, cooling_power=4, interaction_fraction=.5):
    sc = shock["scales"]
    start, exit_y = sc["y_in"], shock["y_end"]
    stop = max(exit_y, p["t_max_days"]*csm.DAY/sc["t_d"])
    steps = p["N_t"]
    pre = steps if stop == exit_y else int(steps*interaction_fraction)
    # Log sampling resolves early deceleration; cluster at both sides of exit.
    z = np.linspace(1., 0., pre+1)
    before = exit_y * np.exp(np.log(start/exit_y)*z**exit_power)
    before[0], before[-1] = start, exit_y
    post = np.linspace(0., 1., steps-pre+1)
    after = exit_y + (stop-exit_y)*post**cooling_power
    if cooling_power > 4 and stop > exit_y:
        # Keep adjacent physical timestamps distinguishable at high Ny.
        pad = min(.5*(stop-exit_y), (steps-pre)*16.*np.spacing(exit_y))
        after = exit_y + (stop-exit_y-pad)*post**cooling_power + pad*post
        after[-1] = stop
    photo = np.clip(shock["y_diff_end"], start, exit_y)
    y = np.unique(np.r_[before, photo, after])
    seconds = y * sc["t_d"]
    ulp = np.spacing(seconds)
    if np.any(np.diff(seconds) <= 4. * np.maximum(ulp[:-1], ulp[1:])):
        y = csm._coalesce_scaled_time_duplicates(y, sc["t_d"], [start, exit_y, stop])
    if exit_y not in y or y.size < 2:
        raise ValueError("Unresolved shock exit time.")
    return y


def _heat_segments(p, shock, x, radius, unit, *, split_cells=False):
    """Integrate L_sh/v_sh over radius, resolving rapid initial deceleration.

    Split quadrature at ODE nodes and radiation-step edges. No extra diffusion
    steps are taken. Begin at contact, excluding the pre-contact ODE segment.
    """
    sc = shock["scales"]
    if shock["solver_kind"] == "numba":
        nodes, times, speed = shock["x_sh_grid"], shock["y_sh_grid"], shock["w_sh_grid"]
    else:
        sol = shock["solver"]
        nodes, times, speed = sol.y[0], sol.t, sol.y[2]
    edges = np.union1d(radius, nodes[(nodes > 1.) & (nodes < x[-1])])
    if split_cells:
        edges = np.union1d(edges, x[1:-1])
    sample = np.empty(2*len(edges)-1)
    sample[::2] = edges
    sample[1::2] = .5*(edges[:-1] + edges[1:])
    w = np.interp(sample, nodes, speed)
    y = np.interp(sample, nodes, times)*sc["y_in"]
    power = csm._precompute_sources(
        y, x, p, sc, np.ones_like(y, dtype=bool), sample, w, power_only=True)["L_sh_heat"]
    f = power * p["R_in"] / (unit * sc["v_max"] * w)
    parts = np.diff(edges) * (f[:-1:2] + 4.*f[1::2] + f[2::2]) / 6.
    index = np.searchsorted(radius, edges[1:]) - 1
    return index, parts, edges, f


def _step_heat(p, shock, x, radius, unit):
    index, parts, _, _ = _heat_segments(p, shock, x, radius, unit)
    return np.bincount(index, weights=parts, minlength=len(radius)-1)


def _cooling_stencil(x, dx, outer, slope):
    left, right = csm._diffusion_stencil(x, dx, outer, slope)
    # The last free node loses exactly the Robin luminosity at R_out.
    right[-1] = outer**(4.+slope)/(dx*x[-2])**2
    return left, right


def _budget(interaction, a, dt, energy, mid, weights, lum, lfac, implicit):
    # H = a E is advanced by dH/dt = -a L. Independently integrate
    # E from the grid, radiation from surface flux and work from expansion.
    # CN uses the product rule for the midpoint means of a and E.
    denom = a[:-1] + a[1:]
    loss = dt*(a[:-1]*lum[:-1] + a[1:]*lum[1:])/denom
    work = np.diff(a)*(energy[:-1]+energy[1:])/denom
    loss[implicit] = (dt*lum[1:])[implicit]
    work[implicit] = (energy[:-1]*np.diff(a)/a[1:])[implicit]
    if dt.size:
        # The first interval consists of two implicit half steps.
        am = .5*(a[0]+a[1])
        em = am**3*np.dot(mid[1:-1], weights)
        lm = lfac*am**4*(mid[-2]-mid[-1])
        loss[0] = .5*dt[0]*(lm+lum[1])
        work[0] = energy[0]*(am-a[0])/am + em*(a[1]-am)/a[1]
    heat = np.r_[interaction["E_heat"], np.full(dt.size, interaction["E_heat"][-1])]
    out = interaction["E_escaped"]
    escaped = np.r_[out, out[-1]+np.cumsum(loss)]
    pdv = np.r_[np.zeros_like(out), np.cumsum(work)]
    internal = np.r_[interaction["E_remaining"], energy[1:]]
    err = internal + escaped + pdv - heat
    if (not np.all(np.isfinite(err)) or np.max(np.abs(err)) > 1.e-8*heat[-1]
            or np.any(energy < 0.) or np.any(lum < 0.)):
        raise csm.NonPhysicalModelError("CSM global radiation energy mismatch.")
    return dict(E_heat=heat, E_rad=internal, E_escaped=escaped, E_pdv=pdv,
                energy_residual=err, cooling_implicit_retry=implicit)


def solve_remap(p, theta, return_full, *, store_history=False, cooling_mapping="mass_matched"):
    if store_history and not return_full:
        raise ValueError("store_history requires return_full=True.")
    if p["shock_kernel_cells"] != 2 or p["shock_kernel_width"] != 0.:
        raise ValueError("Volume deposition kernels do not apply to moving_remap.")
    shock = csm._solve_shock_ode(p)
    sc = shock["scales"]
    outer, cells, s = p["x_max"], p["N_x"], p["s"]
    rin, td = p["R_in"], sc["t_d"]
    unit = 4.*csm.PI*rin**3*sc["u0"]
    x = np.linspace(1., outer, cells+1)
    dx = x[1] - x[0]
    y = _times(p, shock)
    t = y*td
    end = int(np.searchsorted(y, shock["y_end"]))
    a, beta, _, r, _, w = csm._build_expansion_profile(y, shock, p, sc)
    r = np.clip(r, 1., outer)
    r[end:] = outer
    if np.any(np.diff(r) < 0.):
        raise csm.NonPhysicalModelError("The forward shock must move outwards.")
    # Reuse the public model's power law, including its optional reverse shock.
    # Only the powers are used; no volume source enters the transport matrix.
    src = csm._precompute_sources(y, x, p, sc, y <= y[end], r, w, power_only=True)
    radius = r[:end+1]
    power = src["L_sh_heat"]
    heat = _step_heat(p, shock, x, radius, unit)
    hist = np.zeros((end+1, cells)) if store_history else None
    residual = np.empty(end)
    active, swept, surface, observed = _advance(
        y[:end+1], radius, heat, outer, s, sc["beta_int"], sc["x_diff_max"], cells, hist,
        record_sweep=cooling_mapping == "overlap", residual=residual)
    # Same right-endpoint quadrature as the implicit interaction solver.
    # Do not subtract the photospheric luminosity a second time.
    escaped_steps = surface[1:]*np.diff(y[:end+1])
    injected, escaped = np.cumsum(heat), np.cumsum(escaped_steps)
    injected[-1], escaped[-1] = math.fsum(heat), math.fsum(escaped_steps)
    injected_total = injected[-1]
    stored = injected - escaped
    # The grid contains only the material ahead of the moving shock.
    # Its balance is independent of the heat-minus-escape calculation.
    cumulative_error = np.cumsum(residual)
    tol = 1.e-9 * injected
    bad = (~np.isfinite(stored) | ~np.isfinite(active[1:]) |
           ~np.isfinite(cumulative_error) | (stored < -tol) |
           (stored + tol < active[1:]) | (np.abs(cumulative_error) > tol))
    if np.any(bad):
        k = np.flatnonzero(bad)[0]
        raise csm.NonPhysicalModelError(f"CSM interaction energy mismatch at step {k+1}")
    remaining = stored[-1]
    if cooling_mapping == "mass_matched":
        initial, energy, faces, raw, mass = _mass_handoff(
            x, remaining, sc["beta_int"], s, surface[-1])
        resolved = True
    elif cooling_mapping == "overlap":
        initial, energy, faces, raw, resolved = _remap(
            x, radius, swept, sc["beta_int"], s, surface[-1])
    else:
        raise ValueError("Unknown CSM cooling mapping.")
    weights = unit*dx*x[1:-1]**2
    mapped = np.dot(weights, initial[1:-1])
    if not np.isfinite(mapped) or abs(mapped-remaining*unit) > 1.e-9*injected_total*unit:
        raise csm.NonPhysicalModelError("CSM energy mismatch at cooling handoff.")
    # Keep the original full-grid density, expansion, PdV, Robin boundary and
    # Rannacher/CN solver. No rescaling of the resulting light curve.
    coeff = _cooling_stencil(x, dx, outer, s)
    dy = np.diff(y[end:])
    implicit = np.zeros(len(dy), dtype=np.bool_)
    mid = np.empty_like(initial)
    cooling_energy = np.empty(len(dy)+1)
    lfac = sc["L0"]*outer**(2.+s)/dx
    cool, cooling_hist = csm._fast_cooling_pde_loop(
        dy, a[end:], beta[end:], initial, *coeff, dx, lfac,
        store_history, first_midpoint=mid, implicit_steps=implicit,
        energy_trace=(weights, cooling_energy))
    lum = np.r_[observed*unit/td, cool[1:]]
    phases = csm._compose_radiative_phases(t, lum, power, shock)
    lum = phases["L_bol"]
    phase = phases["phase_code"]
    temp, ph, rout = csm._photosphere(lum, a, r, phase, p, sc)
    temp[lum == 0.] = 0.
    if p["photosphere_mode"] == "outer":
        ph[lum == 0.] = rout[lum == 0.]
    injected *= unit
    escaped *= unit
    stored *= unit
    interaction = dict(E_ahead=active[1:]*unit, E_escaped=escaped, E_heat=injected,
                       E_remaining=stored, residual=cumulative_error*unit,
                       dE_heat=heat*unit, dE_escaped=escaped_steps*unit)
    budget = _budget(interaction, a[end:], dy*td, cooling_energy, mid,
                     weights, cool, lfac, implicit)
    if not return_full:
        return t[1:], lum[1:], temp[1:], ph[1:]
    if cooling_mapping == "overlap":
        if abs(remaining - (active[-1]+math.fsum(swept))) > 1.e-10*injected_total:
            raise csm.NonPhysicalModelError("Exit energy disagrees with swept radiation.")
        interaction["E_frozen"] = np.cumsum(swept[1:])*unit
        mass = np.array([csm._integral_power_law(l, h, 2.-s)
                         for l, h in zip(faces[:-1], faces[1:])]) / sc["I_M_csm"]
    raw_key = "mass_mixed_energy_erg" if cooling_mapping == "mass_matched" else "overlap_energy_erg"
    return dict(
        solver_mode="moving_remap", params=p, scales=sc, theta=tuple(theta),
        t_s=t[1:], t_day=t[1:]/csm.DAY, y_grid=y[1:], x_grid=x, x_sh=r[1:],
        v_sh=w[1:]*sc["v_max"], expansion_factor=a[1:], L_bol=lum[1:],
        L_surface=np.r_[surface[1:]*unit/td, cool[1:]], T_eff=temp[1:], R_ph=ph[1:],
        R_out=rout[1:], L_sh_heat=power[1:], L_forward_shock=src["L_forward_shock"][1:],
        L_reverse_shock=src["L_reverse_shock"][1:], reverse_shock=p["reverse_shock"],
        shock_end_index=end-1, shock_end_day=t[end]/csm.DAY, radiative_phase_code=phase[1:],
        diffusion_boundary_crossing_day=shock["t_diff_end_days"], cooling_phase=phase[1:]==2,
        extra_steps=len(t)-1-p["N_t"], inner_face_R_cm=radius*rin,
        interaction_e_hist=hist, cooling_e_hist=cooling_hist if store_history else None,
        interaction=interaction, initial_time_s=t[0],
        **budget,
        cooling_mass_fraction=mass.sum(),
        exit_profile=dict(faces_cm=faces*rin, energy_erg=energy*unit, e=initial,
                          **{raw_key: raw*unit},
                          mass_g=mass*p["M_csm"], rho_g_cm3=sc["rho_0"]*x**(-s)),
        handoff=dict(mapping=cooling_mapping, E_heat_erg=injected[-1], E_escaped_erg=escaped[-1],
                     E_remaining_erg=remaining*unit, E_outer_erg=energy[-1]*unit,
                     E_before_erg=remaining*unit,
                     E_after_erg=mapped,
                     surface_resolved=resolved,
                     redistributed_fraction=abs(energy[-1]-raw[-1])/remaining if remaining else 0.,
                     L_before_erg_s=surface[-1]*unit/td, L_after_erg_s=cool[0]),
    )
