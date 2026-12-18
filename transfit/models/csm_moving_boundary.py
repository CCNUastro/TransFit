"""Pure CSM diffusion outside a moving inner face, followed by wind cooling.

Use x = r / (a R_in), y = t / t_d and q = a**4 u_rad / u0. During interaction
a = 1. Positive flux points outwards. The dimensionless energy and power
units are 4 pi R_in**3 u0 and that energy divided by t_d, respectively.
"""

import numba
import numpy as np

from . import csm


def _time_grid(p, shock):
    """Resolve both sides of exit even for interactions much shorter than t_max."""
    td = shock["scales"]["t_d"]
    start, end = shock["scales"]["y_in"], shock["y_end"]
    stop = max(end, p["t_max_days"] * csm.DAY / td)
    steps = p["N_t"]
    n_pre = steps if stop == end else steps // 3
    # The thinning wind needs shorter steps near exit. The first steps of
    # cooling resolve the surface relaxation independently of the late tail.
    before = end - (end - start) * np.linspace(1.0, 0.0, n_pre + 1)**3
    before[0] = start
    after = end + (stop - end) * np.linspace(0.0, 1.0, steps - n_pre + 1)**4
    after[-1] = stop
    photo = np.clip(shock["y_diff_end"], start, end)
    grid = np.unique(np.r_[before, photo, after])
    seconds = grid * td
    ulp = np.spacing(seconds)
    if np.any(np.diff(seconds) <= 4 * np.maximum(ulp[:-1], ulp[1:])):
        # Keep exit even if another event rounds to the same physical time.
        grid = csm._coalesce_scaled_time_duplicates(grid, td, [start, end, stop])
    if grid.size < 2 or end not in grid:
        raise ValueError("CSM moving boundary requires a resolvable interaction interval.")
    return grid


@numba.njit(cache=True)
def _swept_segment(lo, hi, v0, v1, slope):
    """Integrate x**(2-s) v(x)**2 for the piecewise-linear shock trajectory."""
    if slope == 2.0:
        return (hi - lo) * (v0 * v0 + v0 * v1 + v1 * v1) / 3.0
    # Three-point Gauss-Legendre on each short ODE segment. Exact for s=0,1.
    m, d = 0.5 * (lo + hi), 0.5 * (hi - lo)
    v, dv = 0.5 * (v0 + v1), 0.5 * (v1 - v0)
    t = np.sqrt(3.0 / 5.0)
    return d / 9.0 * (
        5.0 * (m - t*d)**(2.0 - slope) * (v - t*dv)**2
        + 8.0 * m**(2.0 - slope) * v**2
        + 5.0 * (m + t*d)**(2.0 - slope) * (v + t*dv)**2
    )


@numba.njit(cache=True)
def _swept_heat(radius, nodes, speed, slope, coefficient, ceiling):
    """Cumulative epsilon/2 integral of v_sh**2 dM, starting at first contact."""
    heat = np.zeros(radius.size)
    j = 0
    total = 0.0
    for k in range(radius.size):
        x = min(radius[k], nodes[-1])
        if x <= 1.0:
            continue
        while j < nodes.size - 1:
            left = max(nodes[j], 1.0)
            right = min(nodes[j + 1], x)
            if right > left:
                gradient = (speed[j + 1] - speed[j]) / (nodes[j + 1] - nodes[j])
                v0 = speed[j] + gradient * (left - nodes[j])
                v1 = speed[j] + gradient * (right - nodes[j])
                part = _swept_segment(left, right, v0, v1, slope)
                if right == x:
                    heat[k] = min(coefficient * (total + part), ceiling)
                    break
                total += part
            j += 1
    return heat


@numba.njit(cache=True, inline="always")
def _volume(lo, hi):
    """Spherical volume divided by 4 pi, avoiding cancellation in thin cells."""
    return (hi - lo) * (hi*hi + hi*lo + lo*lo) / 3.0


@numba.njit(cache=True, inline="always")
def _area_diffusion(x, outer, slope):
    if slope == 2.0:
        return outer**2 * x**4
    return outer**2 * x**(2.0 + slope)


@numba.njit(cache=True)
def _interact(y, inner, outer, slope, beta, heat, emit, cells, stored, lab, history):
    """Backward Euler with a prescribed net input through the moving face.

    At an interior face the integrated flux is
    g*(u_left-u_right) - swept_volume*u_right. Exponential fitting
    (Scharfetter-Gummel) gives g = swept_volume / expm1(Pe) with
    Pe = swept_volume / (dy*area*D/dx). This reduces numerical diffusion
    as the boundary approaches the outer surface.
    The inner face instead receives exactly delta H. Its swept volume is
    already included in the relative flux, so it must not enter the RHS again.
    """
    faces = np.linspace(inner[0], outer, cells + 1)
    volume = _volume(faces[:-1], faces[1:])
    u = np.zeros(cells)
    ratio = np.empty(cells)
    surface = np.zeros(y.size)
    luminosity = np.zeros(y.size)
    exterior = _area_diffusion(outer, outer, slope)
    if history is not None:
        history[0] = u
    if stored is not None:
        stored[0] = 0.0
    for k in range(1, y.size):
        dt = y[k] - y[k - 1]
        dx = (outer - inner[k]) / cells
        if dx <= 0.0:
            raise ValueError("Unresolved CSM moving boundary at exit.")
        delta_heat = heat[k] - heat[k - 1]
        swept_inner = _volume(faces[0], inner[k])
        faces[0] = inner[k]
        left = 0.0
        reduced_sink = 0.0
        left_rhs = 0.0
        for i in range(cells):
            if i + 1 == cells:
                right_face = outer
                surface_coeff = exterior / (beta + 0.5 * (outer - faces[i]))
                conductance = dt * surface_coeff
                swept = 0.0
            else:
                right_face = inner[k] + dx * (i + 1)
                conductance = dt * _area_diffusion(right_face, outer, slope) / dx
                swept = _volume(faces[i + 1], right_face)
                if swept > 0.0:
                    pe = swept / conductance
                    conductance = swept / np.expm1(pe) if pe < 700.0 else 0.0
            rhs = volume[i] * u[i] + left * left_rhs
            if i == 0:
                rhs += delta_heat
            volume[i] = _volume(faces[i], right_face)
            faces[i + 1] = right_face
            # Thomas elimination with a nonnegative reduced diagonal. Carry
            # the sink separately to avoid subtracting large diffusion rates.
            sink = volume[i] + reduced_sink
            inv_diag = 1.0 / (sink + conductance)
            u[i] = rhs * inv_diag
            ratio[i] = (conductance + swept) * inv_diag
            reduced_sink = sink * ratio[i]
            left_rhs = u[i]
            left = conductance
        for i in range(cells - 2, -1, -1):
            u[i] += ratio[i] * u[i + 1]

        surface[k] = surface_coeff * u[-1]
        inner_lab = (delta_heat + swept_inner * u[0]) / dt
        if lab is not None:
            lab[k - 1] = inner_lab
        if history is not None:
            history[k] = u
        if stored is not None:
            stored[k] = np.dot(volume, u)
        # Interpolate lab-frame flux at the photosphere or shock. Exit is
        # exactly the physical surface, as is the entire cooling diagnostic.
        if emit[k] >= outer:
            luminosity[k] = surface[k]
        else:
            j = max(0, min(int((emit[k] - inner[k]) / dx), cells - 1))
            f0 = inner_lab if j == 0 else (
                _area_diffusion(faces[j], outer, slope) * (u[j - 1] - u[j]) / dx
            )
            f1 = surface[k] if j + 1 == cells else (
                _area_diffusion(faces[j + 1], outer, slope) * (u[j] - u[j + 1]) / dx
            )
            weight = (emit[k] - faces[j]) / (faces[j + 1] - faces[j])
            luminosity[k] = (1.0 - weight) * f0 + weight * f1
    return surface, luminosity, faces, u


@numba.njit(cache=True)
def _cool(y, expansion, faces, initial, slope, beta, stored, history):
    """Keep every exit cell. Seal the comoving inner face and let q diffuse."""
    volume = _volume(faces[:-1], faces[1:])
    outer = faces[-1]
    half_width = 0.5 * (outer - faces[-2])
    exterior = _area_diffusion(outer, outer, slope)
    dx = (outer - faces[0]) / initial.size
    conductance = np.empty(initial.size)
    for i in range(initial.size - 1):
        conductance[i] = _area_diffusion(faces[i + 1], outer, slope) / dx
    q = initial.copy()
    ratio = np.empty(q.size)
    luminosity = np.empty(y.size)
    for k in range(y.size):
        a = expansion[k]
        conductance[-1] = exterior / (beta * a**2 + half_width)
        if k > 0:
            dt_a = (y[k] - y[k - 1]) * a
            left, reduced_sink, left_rhs = 0.0, 0.0, 0.0
            for i in range(q.size):
                right = dt_a * conductance[i]
                sink = volume[i] + reduced_sink
                inv_diag = 1.0 / (sink + right)
                q[i] = (volume[i] * q[i] + left * left_rhs) * inv_diag
                ratio[i] = right * inv_diag
                reduced_sink = sink * ratio[i]
                left_rhs = q[i]
                left = right
            for i in range(q.size - 2, -1, -1):
                q[i] += ratio[i] * q[i + 1]
        luminosity[k] = conductance[-1] * q[-1]
        if stored is not None:
            stored[k] = np.dot(volume, q) / a
        if history is not None:
            history[k] = q / a**4
    return luminosity


def solve_moving_boundary(p, theta, return_full, *, buffer_fraction, store_history=False):
    """Inject the forward shock power through the inner face of the active wind."""
    if p["reverse_shock"] or p["shock_ode_solver"] != "numba":
        raise ValueError("CSM moving_boundary requires reverse_shock=False and shock_ode_solver='numba'.")
    if p["shock_kernel_cells"] != 2 or p["shock_kernel_width"] != 0.0:
        raise ValueError("Shock deposition kernels apply only to solver_mode='volume_source'.")
    if store_history and not return_full:
        raise ValueError("store_history requires return_full=True.")

    shock = csm._solve_shock_ode(p)
    scales = shock["scales"]
    td, rin, outer = scales["t_d"], p["R_in"], p["x_max"]
    slope, cells = p["s"], p["N_x"]
    energy_unit = 4.0 * csm.PI * rin**3 * scales["u0"]
    power_unit = energy_unit / td
    y = _time_grid(p, shock)
    t_s = y * td
    end = int(np.searchsorted(y, shock["y_end"]))
    interaction, cooling = slice(0, end + 1), slice(end, None)
    a, _, _, x, _, w = csm._build_expansion_profile(y, shock, p, scales)
    x[end:] = outer
    radius = x[interaction]
    # A boundary at the shock itself would leave zero volume at exit.
    inner = np.maximum(1.0, radius - buffer_fraction * (outer - 1.0))
    if (outer - inner[-1]) / cells <= 4.0 * np.spacing(outer):
        raise csm.NonPhysicalModelError("The residual wind layer is too narrow to resolve.")
    emit = np.maximum(radius, scales["x_diff_max"])
    emit[-1] = outer
    phase = np.zeros(y.size, dtype=np.int8)
    if p["photosphere_mode"] == "tau":
        phase[interaction] = y[interaction] > shock["y_diff_end"]
    phase[end + 1:] = 2

    # Integrate once against swept mass. In particular the first coarse
    # timestep does not give the fast pre-contact ejecta a full step of heat.
    heat = _swept_heat(
        radius, shock["x_sh_grid"], shock["w_sh_grid"], slope,
        2.0 * csm.PI * p["eps_sh"] * rin**3 * scales["rho_0"] * scales["v_max"]**2,
        p["E_sn"],
    )
    lab = np.empty(end) if return_full else None
    stored_pre = np.empty(end + 1) if return_full else None
    stored_post = np.empty(y.size - end) if return_full else None
    pre_history = np.empty((end + 1, cells)) if store_history else None
    post_history = np.empty((y.size - end, cells)) if store_history else None
    surface_pre, light_pre, faces, density = _interact(
        y[interaction], inner, outer, slope, scales["beta_int"], heat / energy_unit,
        emit, cells, stored_pre, lab, pre_history,
    )
    # The cooling operator evaluates its own t'=0 flux with the same Robin
    # condition. Never append an empty interior or rescale a luminosity point.
    surface_post = _cool(
        y[cooling], a[cooling], faces, density, slope, scales["beta_int"],
        stored_post, post_history,
    )
    luminosity = np.r_[light_pre, surface_post[1:]] * power_unit
    temperature, photosphere, r_out = csm._photosphere(luminosity, a, x, phase, p, scales)
    # A temperature floor and tiny effective radius would otherwise give
    # the blackbody evaluator a spurious nonzero area after underflow.
    dark = luminosity == 0.0
    temperature[dark] = 0.0
    if p["photosphere_mode"] == "outer":
        photosphere[dark] = r_out[dark]
    if not return_full:
        return t_s[1:], luminosity[1:], temperature[1:], photosphere[1:]

    surface = np.r_[surface_pre, surface_post[1:]] * power_unit
    stored = np.r_[stored_pre, stored_post[1:]] * energy_unit
    dt = np.diff(y) * td
    escaped = np.cumsum(dt * surface[1:])
    # Backward Euler evolves a*E. The exact expansion loss of the previous
    # state is E_old*(1-a_old/a_new), leaving dt*L_new to escape.
    pdv = np.cumsum(stored[:-1] * np.diff(a) / a[1:])
    cumulative_heat = np.r_[heat[1:], np.full(y.size - end - 1, heat[-1])]
    velocity = w * scales["v_max"]
    raw_heat = np.zeros(y.size)
    raw_heat[interaction] = (
        2.0 * csm.PI * p["eps_sh"] * rin**2 * scales["rho_0"]
        * radius**(2.0 - slope) * velocity[interaction]**3 * (radius >= 1.0)
    )
    volume = _volume(faces[:-1], faces[1:])
    # Cell-averaged density with the original normalization, not a rescaling
    # to put all swept-up mass into a numerical buffer.
    exponent = 3.0 - slope
    mass_integral = faces[:-1]**exponent * np.expm1(
        exponent * np.log1p(np.diff(faces) / faces[:-1])
    ) / exponent
    tau_exit = scales["tau_in"] * csm._integral_power_law(faces[0], outer, -slope)
    return {
        "theta": tuple(theta), "params": p, "scales": scales, "solver_mode": "moving_boundary",
        "t_s": t_s[1:], "t_day": t_s[1:] / csm.DAY, "initial_time_s": t_s[0],
        "y_grid": y[1:], "L_bol": luminosity[1:], "T_eff": temperature[1:],
        "R_ph": photosphere[1:], "L_surface": surface[1:], "R_out": r_out[1:],
        "x_sh": x[1:], "v_sh": velocity[1:], "w_sh": w[1:], "expansion_factor": a[1:],
        "shock_end_day": t_s[end] / csm.DAY, "shock_end_index": end - 1,
        "diffusion_boundary_crossing_day": shock["t_diff_end_days"],
        "radiative_phase_code": phase[1:], "cooling_phase": phase[1:] == 2,
        "L_sh_heat": np.where(cumulative_heat < p["E_sn"], raw_heat[1:], 0.0),
        "L_sh_heat_raw": raw_heat[1:], "L_forward_shock": raw_heat[1:],
        "L_reverse_shock": np.zeros(y.size - 1), "reverse_shock": False,
        "boundary_buffer_fraction": buffer_fraction,
        "inner_face_R_cm": inner * rin, "inner_step_dt_s": dt[:end],
        "L_inner_net_step_average": np.diff(heat) / dt[:end],
        "L_inner_lab_at_step_end": lab * power_unit,
        "cooling_inner_R_cm": faces[0] * rin * a[cooling],
        "cooling_tau": tau_exit / a[cooling]**2,
        "cooling_mass_fraction": mass_integral.sum() / scales["I_M_csm"],
        "E_rad": stored[1:], "E_heat": cumulative_heat, "E_escaped": escaped,
        "E_pdv": pdv, "energy_residual": stored[1:] + escaped + pdv - cumulative_heat,
        "handoff": {
            "E_before_erg": stored_pre[-1] * energy_unit,
            "E_after_erg": stored_post[0] * energy_unit,
            "L_before_erg_s": surface_pre[-1] * power_unit,
            "L_after_erg_s": surface_post[0] * power_unit,
            "first_cooling_dt_s": dt[end] if end < dt.size else np.nan,
            "first_cooling_L_erg_s": surface_post[1] * power_unit if surface_post.size > 1 else np.nan,
        },
        "exit_profile": {
            "faces_cm": faces * rin, "r_cm": 0.5 * (faces[1:] + faces[:-1]) * rin,
            "volume_cm3": volume * (4.0 * csm.PI * rin**3),
            "energy_erg": density * volume * energy_unit,
            "T_rad_K": (density * scales["u0"] * csm.C_LIGHT / (4.0 * csm.SIGMA_SB))**0.25,
            "rho_g_cm3": scales["rho_0"] * mass_integral / volume,
        },
        "interaction_e_hist": pre_history, "cooling_e_hist": post_history,
    }
