"""Moving shock source in a static CSM, followed by direct profile cooling."""
import numba
import numpy as np

from . import csm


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
        y, p, sc, np.ones_like(y, dtype=bool), sample, w)["L_sh_heat"]
    f = power * p["R_in"] / (unit * sc["v_max"] * w)
    parts = np.diff(edges) * (f[:-1:2] + 4.*f[1::2] + f[2::2]) / 6.
    index = np.searchsorted(radius, edges[1:]) - 1
    return index, parts, edges, f


def _deposition(p, shock, x, radius, unit, ni_power=None, dt=None, shock_steps=None, *, buffer=0.):
    """Integrate both energy and linear spatial weights over each swept segment."""
    # Integrate the physical power at the shock. Split the trajectory where
    # its displaced source crosses a mesh node, including the inner clamp.
    knots = x + buffer
    partition = np.r_[x[0], knots[(knots > x[0]) & (knots < x[-1])], x[-1]]
    step, heat, edges, f = _heat_segments(p, shock, partition, radius, unit, split_cells=True)
    # Integrate the first moment about the segment's left end with the same
    # Simpson nodes as the heat. Each segment lies within one grid interval.
    width = np.diff(edges)
    moment = width**2 * (2.*f[1::2] + f[2::2])/6.
    if ni_power is not None:
        # Keep the kinetic budget independent of radioactive heating,
        # even when the shock thermalization efficiencies are exactly zero.
        shock_steps[:len(radius)-1] = np.bincount(step, weights=heat, minlength=len(radius)-1)
        # Integrate linear Ni luminosity on each radiation step along the
        # same moving source. Split at the shock and cell nodes. The weights
        # sum to dt*(L_old+L_new)/2 regardless of the shock efficiency.
        dr = radius[step+1] - radius[step]
        start = (edges[:-1]-radius[step])/dr
        fraction = width/dr
        delta = ni_power[step+1]-ni_power[step]
        l0 = ni_power[step]+delta*start
        l1 = l0+delta*fraction
        duration = dt[step]*fraction/unit
        heat += duration*(l0+l1)/2.
        moment += duration*width*(l0+2.*l1)/6.
    left = np.maximum(np.searchsorted(knots, edges[:-1], side="right")-1, 0)
    right_heat = ((edges[:-1]-knots[left])*heat + moment)/(x[left+1]-x[left])
    right_heat = np.clip(right_heat, 0., heat)
    # Boundary nodes are algebraic. Their half cells belong to the nearest
    # independent node. Indices below refer to the interior vector only.
    lo = np.maximum(left-1, 0)
    hi = np.minimum(left, len(x)-3)
    if ni_power is not None:
        # Extremely short intervals can map to the same representable radius.
        # Deposit their Ni energy at the stationary position.
        fixed = np.flatnonzero(np.diff(radius) == 0.)
        if fixed.size:
            pos = np.maximum(radius[fixed]-buffer, x[0])
            left = np.searchsorted(x, pos, side="right").clip(1, len(x)-1)-1
            weight = (pos-x[left])/(x[left+1]-x[left])
            energy = .5*(ni_power[fixed]+ni_power[fixed+1])*dt[fixed]/unit
            idx = np.searchsorted(step, fixed)
            step = np.insert(step, idx, fixed)
            lo = np.insert(lo, idx, np.maximum(left-1, 0))
            hi = np.insert(hi, idx, np.minimum(left, len(x)-3))
            heat = np.insert(heat, idx, energy)
            right_heat = np.insert(right_heat, idx, weight*energy)
    offsets = np.searchsorted(step, np.arange(len(radius)))
    return offsets, lo, hi, heat, right_heat


@numba.njit(cache=True)
def _implicit(rhs, u, ratio, volume, face, boundary, dt):
    """Solve one diffusion stage with zero inner flux and a Robin outer face."""
    # Reduced Thomas diagonal avoids cancellation when dt*g >> cell volume.
    sink = 0.
    carry = 0.
    for i in range(len(u)):
        sink += volume[i]
        g = dt*(face[i] if i+1 < len(u) else boundary)
        inv = 1./(sink+g)
        u[i] = (rhs[i]+carry)*inv
        ratio[i] = g*inv
        carry = g*u[i]
        sink *= ratio[i]
    for i in range(len(u)-2, -1, -1):
        u[i] += ratio[i]*u[i+1]


def _sampling(x, target, buffer):
    """Interpolate outward face luminosities on the moving photosphere.

    Each node samples its outward face, as on the uniform reference mesh.
    Where a cell exceeds the source offset, start blending to the next face
    before the advancing two-node source can straddle the sampled face.
    """
    anchors = x[:-1].copy()
    anchors[1:] = np.minimum(anchors[1:], x[:-2]+buffer)
    j = np.clip(np.searchsorted(anchors, target, side="right")-1, 0, len(anchors)-2)
    w = np.clip((target-anchors[j])/(anchors[j+1]-anchors[j]), 0., 1.)
    return j, w, np.zeros_like(target)


@numba.njit(cache=True)
def _sample(q, face, surface, sampling, k):
    indices, weights, _ = sampling
    j = indices[k]
    w = weights[k]
    # Use the same geometric face factors as the finite-volume solve.
    left = 0. if j == 0 else face[j-1]*(q[j-1]-q[j])
    right = surface if j+1 == len(q) else face[j]*(q[j]-q[j+1])
    return (1.-w)*left + w*right


@numba.njit(cache=True)
def _diffuse(dy, a, volume, face, outer_factor, beta, dx, deposition, history,
             sampling=None, interaction_retry=None, terminal=None, contact_sample=None):
    """Conservative Crank-Nicolson for q=a**4 u. Sum(V*q) = a E.

    Use the original two backward Euler half steps at cooling onset.
    If a CN step produces negative energy, redo that interval with the
    same two half steps, preserving its integrated heating and flux budget.
    """
    offsets, lo, hi, heat, right = deposition
    end = len(offsets)-1
    q = np.zeros_like(volume)
    new = np.empty_like(q)
    mid = np.empty_like(q)
    rhs = np.empty_like(q)
    ratio = np.empty_like(q)
    source = np.zeros_like(q)
    stored = np.zeros_like(dy)
    surface = np.zeros_like(dy)
    injected = np.zeros_like(dy)
    escaped = np.zeros_like(dy)
    pdv = np.zeros_like(dy)
    retry = np.zeros(len(dy)-end, dtype=np.bool_)
    exit_q = np.zeros_like(q)
    for k in range(len(dy)):
        dt = dy[k]
        a0, a1 = a[k], a[k+1]
        g0 = outer_factor/(beta[k]+dx)
        g1 = outer_factor/(beta[k+1]+dx)
        source[:] = 0.
        if k < end:
            for j in range(offsets[k], offsets[k+1]):
                source[lo[j]] += heat[j]-right[j]
                source[hi[j]] += right[j]
                injected[k] += heat[j]
        elif terminal is not None:
            # Same comoving position and linear weights as the last moving source.
            left, right_cell, weight, energy = terminal
            source[left] += (1. - weight)*energy[k]
            source[right_cell] += weight*energy[k]
        old_energy = stored[k-1] if k else 0.
        rannacher = k == end
        if not rannacher:
            # Solve for z = q_new + (a0/a1)*q_old. The interior face terms
            # cancel in the RHS, avoiding differences of large stiff fluxes.
            scale = a0/a1
            rhs[:] = (1.+scale)*volume*q + .5*(a0+a1)*source
            rhs[-1] += .5*dt*a0*(g1-g0)*q[-1]
            _implicit(rhs, new, ratio, volume, face, g1, .5*dt*a1)
            new[:] -= scale*q
            if np.min(new) < 0.:
                rannacher = True
                if k >= end:
                    retry[k-end] = True
                elif interaction_retry is not None:
                    interaction_retry[k] = True
        if rannacher:
            am = .5*(a0+a1)
            gm = outer_factor/(beta[0]*am**2+dx)
            rhs[:] = volume*q + .5*am*source
            _implicit(rhs, mid, ratio, volume, face, gm, .5*dt*am)
            rhs[:] = volume*mid + .5*a1*source
            _implicit(rhs, new, ratio, volume, face, g1, .5*dt*a1)
            escaped[k] = .5*dt*(gm*mid[-1] + g1*new[-1])
            pdv[k] = (am-a0)*old_energy/am + (a1-am)*np.dot(volume, mid)/(am*a1)
        else:
            # Discrete product rule for (a E)' = -a L during cooling.
            escaped[k] = dt*(a0*g0*q[-1] + a1*g1*new[-1])/(a0+a1)
            pdv[k] = (a1-a0)*(old_energy + np.dot(volume, new)/a1)/(a0+a1)
        q, new = new, q
        stored[k] = np.dot(volume, q)/a1
        surface[k] = g1*q[-1]
        if k+1 == end:
            exit_q[:] = q
        if sampling is not None and k < end:
            new_flux = _sample(q, face, surface[k], sampling, k)
            if contact_sample is not None and k+1 == contact_sample[0]:
                contact_sample[1][0] = new_flux
            if terminal is not None:
                # After the swap, new holds the previous state. Sample both
                # endpoints at the same midpoint radius for moving Ni.
                old_flux = _sample(new, face, g0*new[-1], sampling, k)
                new_flux = .5*(old_flux + new_flux)
            sampling[-1][k] = new_flux
        if history is not None:
            history[k+1, 1:-1] = q/a1**4
            history[k+1, 0] = history[k+1, 1]
            history[k+1, -1] = history[k+1, -2]*beta[k+1]/(beta[k+1]+dx)
    return injected, stored, surface, escaped, pdv, exit_q, retry


def solve_source(p, theta, return_full, *, store_history=False,
                 nickel_luminosity=None, initial_ejecta_radius=0.):
    if store_history and not return_full:
        raise ValueError("store_history requires return_full=True.")
    if p["shock_kernel_cells"] != 2 or p["shock_kernel_width"] != 0.:
        raise ValueError("The CSM solver uses a local, trajectory-integrated source.")
    shock = csm._solve_shock_ode(p)
    sc = shock["scales"]
    td, outer, s = sc["t_d"], p["x_max"], p["s"]
    unit = 4.*csm.PI*p["R_in"]**3*sc["u0"]
    # A cubic stretch resolves the thin surface layer without sacrificing
    # the interior during the rise. The central width is ~2/N_x of the wind.
    zeta = np.linspace(-1., 1., p["N_x"]+1)
    edges = 1. + (outer-1.)*.5*(1.+np.tanh(2.*zeta + 5.*zeta**3)/np.tanh(7.))
    edges[0], edges[-1] = 1., outer
    x = np.r_[1., .5*(edges[:-1]+edges[1:]), outer]
    dx = x[-1]-x[-2]
    # Cluster on both sides of exit. The relaxation just after switch-off
    # is faster than the approach to the surface in compact, heavy winds.
    offset = initial_ejecta_radius / sc["v_max"]
    grid = dict(p, t_max_days=p["t_max_days"] + offset/csm.DAY)
    # Reserve part of Ny for diffusion from explosion to first contact.
    # Match the quadratic ejecta grid, with at most a quarter of the budget.
    contact = 0
    if initial_ejecta_radius > 0.:
        travel = (p["R_in"] - initial_ejecta_radius) / sc["v_max"]
        horizon = max(p["t_max_days"]*csm.DAY, td*shock["y_end"] - offset)
        contact = min(p["N_t"]//4, max(4, int(np.ceil(p["N_t"]*np.sqrt(travel/horizon)))))
        grid["N_t"] -= contact
    y = _times(grid, shock, exit_power=4, cooling_power=12)
    if contact:
        early = travel * (np.arange(contact)/contact)**2
        y = np.r_[(early + offset)/td, y]
    end = int(np.searchsorted(y, shock["y_end"]))
    a, beta, _, r, z, w = csm._build_expansion_profile(y, shock, p, sc)
    r = np.clip(r, 1., outer)
    r[end:] = outer
    if contact:
        # A stationary source at x=1 deposits only in the first volume.
        # Repeated radii have zero swept width and hence zero shock heat.
        r[:contact+1] = 1.
        z[:contact] = 0.
        w[:contact] = 0.
    if np.any(np.diff(r) < 0.):
        raise csm.NonPhysicalModelError("The forward shock must move outwards.")
    times = td*y - offset
    dy = np.diff(y)
    if contact:
        times[:contact] = early
        times[contact] = travel
        dy[:contact] = np.diff(times[:contact+1])/td
    ni_power = None
    shock_steps = None
    if nickel_luminosity is not None:
        ni_power = nickel_luminosity(times)
        shock_steps = np.zeros_like(dy)
    # The public CSM models deposit both shock and ejecta power 1% of the
    # original wind width behind the shock, independent of resolution.
    buffer = (outer-1.)/100.
    deposition = _deposition(p, shock, x, r[:end+1], unit, ni_power, td*dy,
                             shock_steps, buffer=buffer)
    terminal = None
    if ni_power is not None:
        ni_step = .5*(ni_power[:-1]+ni_power[1:]) * (td*dy)
        # Boundary half cells belong to the nearest independent volume.
        pos = outer - buffer
        left = int(np.clip(np.searchsorted(x, pos, side="right")-1, 0, len(x)-2))
        weight = (pos-x[left])/(x[left+1]-x[left])
        terminal = (max(left-1, 0), min(left, len(x)-3), weight, ni_step/unit)
    volume = np.diff(edges)*(edges[:-1]**2+edges[:-1]*edges[1:]+edges[1:]**2)/3.
    face = outer**2 * edges[1:-1]**(2.+s)/np.diff(x[1:-1])
    hist = np.zeros((len(y), len(x))) if store_history else None
    phase = np.where(y[1:] > y[end], 2, y[1:] > shock["y_diff_end"]).astype(np.int8)
    # Read the local flux for both public predictions and diagnostics.
    # The finite-volume budget always uses flux through the outer face.
    target = np.full_like(dy, outer)
    target[:end] = np.where(phase[:end] == 0, sc["x_diff_max"], r[1:end+1])
    target[end-1] = outer
    readout = target[:end]
    if ni_power is not None:
        readout = np.where(phase[:end] == 0, sc["x_diff_max"],
                           .5*(r[:end] + r[1:end+1]))
    sampling = _sampling(x, readout, buffer)
    interaction_retry = np.zeros(end, dtype=np.bool_)
    contact_sample = (contact, np.zeros(1)) if contact and ni_power is not None else None
    details = {}
    heat, stored, flux, escaped, work, u, retry = _diffuse(
        dy, a, volume, face, outer**(4.+s), beta, dx, deposition, hist, sampling, interaction_retry,
        terminal, contact_sample)
    injected = np.cumsum(heat)*unit
    if shock_steps is None:
        shock_steps = heat
        shock_energy = injected
    else:
        shock_energy = np.cumsum(shock_steps)*unit
        # Check the independently integrated input against the accumulated
        # finite-volume deposition, including the last step before exit.
        injected = shock_energy + np.cumsum(ni_step)
    if shock_energy[-1] > p["E_sn"]*(1. + 1.e-6):
        raise csm.NonPhysicalModelError("Integrated shock heating exceeds the ejecta kinetic energy.")
    radiated = np.cumsum(escaped)*unit
    pdv = np.cumsum(work)*unit
    internal = stored*unit
    residual = internal+radiated+pdv-injected
    if (not np.all(np.isfinite(residual)) or np.any(stored < 0.) or np.any(flux < 0.)
            or np.max(np.abs(residual)) > 1.e-8*injected[-1]):
        raise csm.NonPhysicalModelError("CSM source energy balance failed.")
    surface = flux*unit/td
    diffusion = surface.copy()
    if ni_power is None:
        diffusion[:end] = sampling[-1]*unit/td
    else:
        # Interpolate between neighboring midpoints on the nonuniform grid.
        # Leave the exit and cooling at the instantaneous outer flux.
        mid_flux = sampling[-1]
        weight = dy[:end-1] / (dy[:end-1] + dy[1:end])
        diffusion[:end-1] = ((1.-weight)*mid_flux[:-1] + weight*mid_flux[1:])*unit/td
    if contact_sample is not None:
        # Do not interpolate shock light backwards across first contact.
        diffusion[contact-1] = contact_sample[1][0]*unit/td
    diffusion[target == outer] = surface[target == outer]
    # Keep the signed diagnostic. Only outward luminosity powers the SED.
    lum = np.maximum(diffusion, 0.)
    t = times[1:]
    if ni_power is not None:
        details.update(ni_injection="moving", L_ni_ejecta=ni_power[1:],
                       L_ni_direct=np.zeros_like(lum), L_ni_injected=ni_power[1:],
                       ni_source_x=np.maximum(r[1:]-buffer, 1.),
                       dE_ni_injected=ni_step, shock_start_day=times[contact]/csm.DAY,
                       pre_contact=np.arange(len(dy)) < contact-1)
    if not np.all(np.isfinite(lum)):
        raise csm.NonPhysicalModelError("Non-finite CSM luminosity.")
    temp, ph, rout = csm._photosphere(lum, a[1:], r[1:], phase, p, sc)
    temp[lum == 0.] = 0.
    if not return_full:
        return t, lum, temp, ph
    active = (np.arange(len(y)) >= contact) & (y <= y[end])
    powers = csm._precompute_sources(y, p, sc, active, r, w)
    interaction = dict(dE_heat=unit*shock_steps[:end], E_injected=injected[:end], dE_escaped=unit*escaped[:end],
                       E_heat=shock_energy[:end], E_escaped=radiated[:end],
                       E_remaining=internal[:end], residual=residual[:end])
    weights = unit*volume
    initial = np.r_[u[0], u, u[-1]*beta[end]/(beta[end]+dx)]
    exit_flux = sc["L0"]*outer**(2.+s)*u[-1]/(beta[end]+dx)
    return dict(
        solver_mode="conservative_source", theta=tuple(theta), params=p, scales=sc,
        **details,
        t_s=t, t_day=t/csm.DAY, initial_time_s=times[0], x_grid=x, y_grid=y[1:],
        L_bol=lum, L_surface=surface, L_bol_diffusion=diffusion, luminosity_x=target,
        diffusion_phase=phase==0, shock_following_phase=phase==1,
        dE_escaped=escaped*unit, interaction_implicit_retry=interaction_retry,
        T_eff=temp, R_ph=ph, R_out=rout,
        L_sh_heat=powers["L_sh_heat"][1:], L_forward_shock=powers["L_forward_shock"][1:],
        L_reverse_shock=powers["L_reverse_shock"][1:], reverse_shock=p["reverse_shock"],
        L_sh_step_average=unit*shock_steps/(dy*td),
        shock_source_buffer_x=buffer, shock_source_x=np.maximum(r[1:]-buffer, 1.),
        x_sh=r[1:], z_sh=z[1:], w_sh=w[1:], v_sh=w[1:]*sc["v_max"], expansion_factor=a[1:],
        shock_active=active[1:],
        shock_end_index=end-1, shock_end_day=t[end-1]/csm.DAY,
        extra_steps=len(t)-p["N_t"], radiative_phase_code=phase, cooling_phase=phase==2,
        diffusion_boundary_crossing_day=shock["t_diff_end_days"]-offset/csm.DAY,
        interaction=interaction, E_heat=shock_energy, E_injected=injected, E_escaped=radiated, E_rad=internal,
        E_pdv=pdv, energy_residual=residual, cooling_implicit_retry=retry,
        interaction_e_hist=hist[:end+1] if store_history else None,
        cooling_e_hist=hist[end:] if store_history else None,
        exit_profile=dict(faces_cm=edges*p['R_in'], e=initial, energy_erg=u*weights, rho_g_cm3=sc["rho_0"]*x**(-s)),
        handoff=dict(mapping="direct", E_heat_erg=interaction["E_heat"][-1],
                     E_escaped_erg=interaction["E_escaped"][-1],
                     E_remaining_erg=internal[end-1], E_before_erg=internal[end-1],
                     E_after_erg=np.dot(weights, u), L_before_erg_s=lum[end-1], L_after_erg_s=exit_flux))
