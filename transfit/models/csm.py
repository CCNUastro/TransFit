# CSM.py
# -*- coding: utf-8 -*-

import numpy as np
import numba
from scipy.integrate import solve_ivp
from transfit import constants
from transfit.exceptions import NonPhysicalModelError
from .nickel import (
    _BPL_Q_T,
    _EXPONENTIAL_Q_E,
    _PROFILE_Q_MIN,
    _PROFILE_Q_MAX,
    _finite_profile_scales,
    _q_profile_moment,
)

try:
    from transfit.modules.interp import interp_fit
except ImportError:
    def interp_fit(x_grid, y_grid, x_obs, yscale="linear", fill="edge", preserve_zero=False):
        x_grid = np.asarray(x_grid, dtype=float)
        y_grid = np.asarray(y_grid, dtype=float)
        x_obs = np.asarray(x_obs, dtype=float)
        if yscale == "log10":
            y_safe = np.maximum(y_grid, 1.0e-300)
            out = 10.0 ** np.interp(
                x_obs,
                x_grid,
                np.log10(y_safe),
                left=np.log10(y_safe[0]),
                right=np.log10(y_safe[-1]),
            )
            if preserve_zero and np.any(y_grid == 0.0):
                touches_zero = np.interp(x_obs, x_grid, (y_grid == 0.0).astype(float)) > 0.0
                out = np.where(touches_zero, np.interp(x_obs, x_grid, y_grid), out)
        else:
            out = np.interp(x_obs, x_grid, y_grid, left=y_grid[0], right=y_grid[-1])
        return float(out) if np.ndim(x_obs) == 0 else out


# CGS constants
PI = np.pi
C_LIGHT = 2.99792458e10
DAY = 86400.0
M_SUN = 1.98847e33
R_SUN = 6.957e10
SIGMA_SB = 5.670374419e-5

DEFAULT_NX = 100
DEFAULT_NY = 1000
DEFAULT_R_CSM_IN_RSUN = 100.0
DEFAULT_EJECTA_N = 10.0
DEFAULT_EJECTA_DELTA = 0.0

_LEGACY_EJECTA = 0
_FINITE_BPL_EJECTA = 1
_EXPONENTIAL_EJECTA = 2
_UNIFORM_EJECTA = 3


# -----------------------------------------------------------------------------
# Thin-shell dynamics and CSM shock heating
# -----------------------------------------------------------------------------

def _integral_power_law(x_lo, x_hi, power):
    if not (x_hi > x_lo > 0.0):
        raise ValueError("Integral bounds must satisfy x_hi > x_lo > 0.")
    if np.isclose(power, -1.0):
        return float(np.log(x_hi / x_lo))
    return float((x_hi ** (power + 1.0) - x_lo ** (power + 1.0)) / (power + 1.0))


def _find_photosphere_x(p, rho_0, tau_target=2.0 / 3.0):
    """Return the radius where the outward CSM optical depth is ``tau_target``."""
    tau_scale = p["kappa"] * float(rho_0) * p["R_in"]
    tau_total = tau_scale * _integral_power_law(
        1.0, p["x_max"], -p["s"]
    )
    if tau_total <= tau_target * (1.0 + 1.0e-12):
        raise NonPhysicalModelError(
            "The CSM is optically thin: total radial optical depth "
            f"{tau_total:.6g} does not enclose a diffusion region below "
            f"the photosphere depth {tau_target:.6g}."
        )

    low = 1.0
    high = float(p["x_max"])
    for _ in range(72):
        middle = 0.5 * (low + high)
        tau_above = tau_scale * _integral_power_law(
            middle, p["x_max"], -p["s"]
        )
        if tau_above > tau_target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high), float(tau_total)


def _build_params(
    theta,
    Nx,
    Ny,
    t_max_days,
    s,
    n,
    delta_inner,
    T_floor,
    rtol_ode,
    atol_ode,
    shock_max_step,
    shock_ode_solver,
    shock_rk_dx,
    shock_kernel_cells,
    shock_kernel_width_Rsun,
    photosphere_mode,
    reverse_shock,
):
    theta = tuple(theta)
    if len(theta) == 7:
        if float(theta[4]) <= 1.0:
            M_ej, E_sn, M_csm, R_csm, kappa, s, eps_sh = theta
            R_in = DEFAULT_R_CSM_IN_RSUN
        elif float(theta[3]) > float(theta[4]):
            M_ej, E_sn, M_csm, R_csm, R_in, kappa, eps_sh = theta
        else:
            M_csm, M_ej, E_sn, R_in, R_csm, kappa, eps_sh = theta
    elif len(theta) == 8:
        if float(theta[4]) <= 1.0:
            M_ej, E_sn, M_csm, R_csm, kappa, s, eps_sh, T_floor = theta
            R_in = DEFAULT_R_CSM_IN_RSUN
        elif float(theta[3]) > float(theta[4]):
            M_ej, E_sn, M_csm, R_csm, R_in, kappa, s, eps_sh = theta
        else:
            M_csm, M_ej, E_sn, R_in, R_csm, kappa, eps_sh, extra = theta
            if float(extra) > 100.0:
                T_floor = extra
            else:
                s = extra
    elif len(theta) == 9:
        if float(theta[3]) > float(theta[4]):
            M_ej, E_sn, M_csm, R_csm, R_in, kappa, s, eps_sh, T_floor = theta
        else:
            M_csm, M_ej, E_sn, R_in, R_csm, kappa, eps_sh, s, T_floor = theta
    elif len(theta) == 10:
        M_ej, E_sn, M_csm, R_csm, R_in, kappa, s, n, delta_inner, eps_sh = theta
    elif len(theta) == 11:
        M_ej, E_sn, M_csm, R_csm, R_in, kappa, s, n, delta_inner, eps_sh, T_floor = theta
    else:
        raise ValueError(
            "CSMModel theta must have length 7, 8, 9, 10, or 11. "
            "Public helpers accept named parameters. Advanced direct calls use "
            "(M_ej, E_sn, M_csm, R_csm_out, R_csm_in, kappa, s, n, "
            "delta, eps_sh[, T_floor]). "
            "Legacy shorter forms may omit s and/or T_floor."
        )

    p = {
        "M_csm": float(M_csm) * M_SUN,
        "M_ej": float(M_ej) * M_SUN,
        "E_sn": float(E_sn) * 1.0e51,
        "R_in": float(R_in) * R_SUN,
        "R_csm": float(R_csm) * R_SUN,
        "kappa": float(kappa),
        "eps_sh": float(eps_sh),
        "T_floor": float(T_floor),
        "s": float(s),
        "n": float(n),
        "delta_inner": float(delta_inner),
        "N_x": int(Nx),
        "N_t": int(Ny),
        "t_max_days": float(t_max_days),
        "rtol_ode": float(rtol_ode),
        "atol_ode": float(atol_ode),
        "shock_max_step": float(shock_max_step),
        "shock_ode_solver": str(shock_ode_solver).strip().lower(),
        "shock_rk_dx": float(shock_rk_dx),
        "shock_kernel_cells": int(shock_kernel_cells),
        "shock_kernel_width": float(shock_kernel_width_Rsun) * R_SUN,
        "photosphere_mode": str(photosphere_mode).strip().lower(),
        "reverse_shock": reverse_shock,
    }
    p["x_max"] = p["R_csm"] / p["R_in"]
    _validate_params(p)
    return p


def _validate_params(p):
    if not isinstance(p["reverse_shock"], (bool, np.bool_)):
        raise TypeError("reverse_shock must be a boolean.")
    for name, value in p.items():
        if name in {
            "N_x",
            "N_t",
            "shock_kernel_cells",
            "shock_ode_solver",
            "photosphere_mode",
            "reverse_shock",
        }:
            continue
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if not (p["x_max"] > 1.0):
        raise ValueError("R_csm must be larger than R_in.")
    if not (p["M_csm"] > 0.0 and p["M_ej"] > 0.0 and p["E_sn"] > 0.0):
        raise ValueError("M_csm, M_ej, and E_sn must be positive.")
    if not (p["kappa"] > 0.0):
        raise ValueError("kappa must be positive.")
    if not (0.0 <= p["eps_sh"] <= 1.0):
        raise ValueError("eps_sh must satisfy 0 <= eps_sh <= 1.")
    if not (0.0 <= p["s"] < 3.0):
        raise ValueError("s must satisfy 0 <= s < 3.")
    if not (p["n"] > 5.0 and p["n"] > p["s"]):
        raise ValueError("The ejecta/CSM model requires n > 5 and n > s.")
    if not (0.0 <= p["delta_inner"] < 3.0):
        raise ValueError("delta must satisfy 0 <= delta < 3.")
    if not (p["T_floor"] > 0.0):
        raise ValueError("T_floor must be positive.")
    if not (p["N_x"] >= 10 and p["N_t"] >= 10):
        raise ValueError("Nx and Ny must be at least 10.")
    if not (p["t_max_days"] > 0.0):
        raise ValueError("t_max_days must be positive.")
    if not (p["shock_max_step"] > 0.0):
        raise ValueError("shock_max_step must be positive.")
    if p["shock_ode_solver"] not in {"numba", "scipy"}:
        raise ValueError("shock_ode_solver must be 'numba' or 'scipy'.")
    if p["photosphere_mode"] != "tau":
        raise ValueError("photosphere_mode must be 'tau'.")
    if not (p["shock_rk_dx"] > 0.0):
        raise ValueError("shock_rk_dx must be positive.")
    if not (p["shock_kernel_cells"] >= 0):
        raise ValueError("shock_kernel_cells must be non-negative.")
    if not (p["shock_kernel_width"] >= 0.0):
        raise ValueError("shock_kernel_width_Rsun must be non-negative.")


def _compute_csm_scales(p):
    x_max = p["x_max"]
    I_M_csm = _integral_power_law(1.0, x_max, 2.0 - p["s"])
    rho_0 = p["M_csm"] / (4.0 * PI * p["R_in"] ** 3 * I_M_csm)
    tau_in = p["kappa"] * rho_0 * p["R_in"]
    x_diff_max, tau_total = _find_photosphere_x(p, rho_0)
    R_diff = p["R_in"] * x_diff_max
    photosphere_tau = 2.0 / 3.0
    boundary_tau = 0.0
    eddington_extrapolation_tau = boundary_tau + 2.0 / 3.0
    surface_flux_factor = 1.0 / (3.0 * eddington_extrapolation_tau)
    beta_int = eddington_extrapolation_tau / (
        tau_in * x_max ** (-p["s"])
    )
    t_d = 3.0 * p["kappa"] * rho_0 * p["R_csm"] ** 2 / C_LIGHT

    zeta = (p["n"] - 3.0) * (3.0 - p["delta_inner"])
    zeta /= 4.0 * PI * (p["n"] - p["delta_inner"])
    f_v = 2.0 * (5.0 - p["delta_inner"]) * (p["n"] - 5.0)
    f_v /= (3.0 - p["delta_inner"]) * (p["n"] - 3.0)
    v_tr = np.sqrt(f_v * p["E_sn"] / p["M_ej"])
    v_ej_mean = np.sqrt(2.0 * p["E_sn"] / p["M_ej"])
    v_max = 3.0 * v_tr

    alpha = 1.0 / (p["n"] - 3.0)
    eta_mass = p["M_csm"] / p["M_ej"]
    lambda_ = (p["n"] - 3.0) / (p["n"] - p["s"])
    t_se = eta_mass ** alpha * p["R_csm"] / v_ej_mean
    w_tr = v_tr / v_max
    rho_ej_tr = zeta * p["M_ej"] / p["R_in"] ** 3
    ejecta_kind = _LEGACY_EJECTA
    profile = p.get("density_profile")
    if profile is not None:
        ejecta_kind, w_tr = {
            "broken_power_law": (_FINITE_BPL_EJECTA, _BPL_Q_T),
            "exponential": (_EXPONENTIAL_EJECTA, _EXPONENTIAL_Q_E),
            "uniform": (_UNIFORM_EJECTA, 1.0),
        }[profile]
        if profile == "broken_power_law" and p["delta_inner"] > 1.:
            # Standalone CSM priors permit steeper inner slopes than the
            # Nickel engine. Normalize them on the same finite interval.
            mass_moment, energy_moment = (
                w_tr**p["delta_inner"]*_integral_power_law(
                    _PROFILE_Q_MIN, w_tr, order-p["delta_inner"])
                + w_tr**p["n"]*_integral_power_law(w_tr, _PROFILE_Q_MAX, order-p["n"])
                for order in (2, 4)
            )
        else:
            mass_moment, energy_moment = (
                _q_profile_moment(
                    _PROFILE_Q_MIN, _PROFILE_Q_MAX, order, profile, p["delta_inner"], p["n"]
                )
                for order in (2, 4)
            )
        rho_at_contact, v_max, _ = _finite_profile_scales(
            p["M_ej"], p["E_sn"], p["R_in"], _PROFILE_Q_MAX, mass_moment, energy_moment
        )
        if v_max >= C_LIGHT:
            raise NonPhysicalModelError("The ejecta outer velocity must be below the speed of light.")
        v_tr = w_tr * v_max
        rho_ej_tr = rho_at_contact * w_tr**3

    t_in = p["R_in"] / v_max
    y_in = t_in / t_d
    A1 = rho_ej_tr / rho_0

    u0 = t_d * rho_0 * v_max ** 3 / (2.0 * p["R_in"])
    L0 = 4.0 * PI * C_LIGHT * p["R_in"] * u0 / (3.0 * p["kappa"] * rho_0)

    return {
        "I_M_csm": I_M_csm,
        "rho_0": rho_0,
        "tau_in": tau_in,
        "tau_total": tau_total,
        "tau_photosphere": photosphere_tau,
        "boundary_tau": boundary_tau,
        "eddington_extrapolation_tau": eddington_extrapolation_tau,
        "surface_flux_factor": surface_flux_factor,
        "x_diff_max": x_diff_max,
        "R_diff": R_diff,
        "t_d": t_d,
        "zeta": zeta,
        "f_v": f_v,
        "v_tr": v_tr,
        "v_ej_mean": v_ej_mean,
        "v_max": v_max,
        "alpha": alpha,
        "eta_mass": eta_mass,
        "lambda_": lambda_,
        "t_se": t_se,
        "t_in": t_in,
        "y_in": y_in,
        "w_tr": w_tr,
        "ejecta_kind": ejecta_kind,
        "rho_ej_tr": rho_ej_tr,
        "A1": A1,
        "u0": u0,
        "beta_int": beta_int,
        "L0": L0,
    }


def _rho_csm_of_x(x, p, scales):
    x_arr = np.asarray(x, dtype=float)
    values = scales["rho_0"] * x_arr ** (-p["s"])
    return float(values) if np.ndim(x_arr) == 0 else values


def _f_rho_ej(x, y_sh, p, scales):
    x_arr = np.asarray(x, dtype=float)
    x_break = scales["w_tr"] * y_sh
    kind = scales["ejecta_kind"]
    ratio = np.maximum(x_arr / x_break, 1.0e-300)
    if kind == _EXPONENTIAL_EJECTA:
        eta = np.exp(-ratio)
    elif kind == _UNIFORM_EJECTA:
        eta = np.ones_like(x_arr)
    else:
        eta = ratio ** np.where(x_arr < x_break, -p["delta_inner"], -p["n"])
    values = x_break ** (-3.0) * eta
    if kind != _LEGACY_EJECTA:
        q = x_arr / y_sh
        values = np.where((q >= _PROFILE_Q_MIN) & (q <= _PROFILE_Q_MAX), values, 0.0)
    return float(values) if np.ndim(x_arr) == 0 else values


def _shock_rhs(y_sh, state, p, scales):
    x_sh, z, w = state
    z_eff = np.maximum(z, 1.0e-12)
    rel_speed = x_sh / y_sh - w
    f_ej = _f_rho_ej(x_sh, y_sh, p, scales)

    dx_dysh = w
    dz_dysh = scales["A1"] * x_sh ** 2 * f_ej * rel_speed + x_sh ** (2.0 - p["s"]) * w
    dw_dysh = (
        scales["A1"] * x_sh ** 2 * f_ej * rel_speed ** 2
        - x_sh ** (2.0 - p["s"]) * w ** 2
    ) / z_eff
    return np.array([dx_dysh, dz_dysh, dw_dysh], dtype=float)


@numba.njit(cache=True)
def _f_rho_ej_scalar_numba(x, y_sh, w_tr, n, delta_inner, ejecta_kind=_LEGACY_EJECTA):
    y_eff = y_sh
    if y_eff < 1.0e-12:
        y_eff = 1.0e-12
    x_break = w_tr * y_eff
    if x_break <= 0.0:
        return 0.0
    if ejecta_kind != _LEGACY_EJECTA:
        q = x / y_eff
        if q < _PROFILE_Q_MIN or q > _PROFILE_Q_MAX:
            return 0.0
    base = x_break ** -3.0
    ratio = x / x_break
    if ejecta_kind == _EXPONENTIAL_EJECTA:
        return base * np.exp(-ratio)
    if ejecta_kind == _UNIFORM_EJECTA:
        return base
    if ratio < 1.0e-300:
        ratio = 1.0e-300
    if x < x_break:
        return base * ratio ** (-delta_inner)
    return base * ratio ** (-n)


@numba.njit(cache=True)
def _shock_rhs_x_numba(x, y_sh, z, w, s, n, delta_inner, w_tr, A1, ejecta_kind):
    y_eff = y_sh
    if y_eff < 1.0e-12:
        y_eff = 1.0e-12
    w_eff = w
    if w_eff < 1.0e-12:
        w_eff = 1.0e-12
    z_eff = z
    if z_eff < 1.0e-12:
        z_eff = 1.0e-12

    rel_speed = x / y_eff - w
    f_ej = _f_rho_ej_scalar_numba(x, y_eff, w_tr, n, delta_inner, ejecta_kind)
    csm_term = x ** (2.0 - s)
    ejecta_term = A1 * x * x * f_ej

    dz_dysh = ejecta_term * rel_speed + csm_term * w
    dw_dysh = (ejecta_term * rel_speed * rel_speed - csm_term * w * w) / z_eff

    dy_dx = 1.0 / w_eff
    dz_dx = dz_dysh / w_eff
    dw_dx = dw_dysh / w_eff
    return dy_dx, dz_dx, dw_dx


@numba.njit(cache=True)
def _rk4_step_shock_x_numba(x, y, z, w, h, s, n, delta_inner, w_tr, A1, ejecta_kind):
    k1_y, k1_z, k1_w = _shock_rhs_x_numba(x, y, z, w, s, n, delta_inner, w_tr, A1, ejecta_kind)
    k2_y, k2_z, k2_w = _shock_rhs_x_numba(
        x + 0.5 * h,
        y + 0.5 * h * k1_y,
        z + 0.5 * h * k1_z,
        w + 0.5 * h * k1_w,
        s,
        n,
        delta_inner,
        w_tr,
        A1,
        ejecta_kind,
    )
    k3_y, k3_z, k3_w = _shock_rhs_x_numba(
        x + 0.5 * h,
        y + 0.5 * h * k2_y,
        z + 0.5 * h * k2_z,
        w + 0.5 * h * k2_w,
        s,
        n,
        delta_inner,
        w_tr,
        A1,
        ejecta_kind,
    )
    k4_y, k4_z, k4_w = _shock_rhs_x_numba(
        x + h,
        y + h * k3_y,
        z + h * k3_z,
        w + h * k3_w,
        s,
        n,
        delta_inner,
        w_tr,
        A1,
        ejecta_kind,
    )

    y_next = y + (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
    z_next = z + (h / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
    w_next = w + (h / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return y_next, z_next, w_next


@numba.njit(cache=True)
def _shock_step_error_norm(y_full, z_full, w_full, y_half, z_half, w_half, rtol, atol):
    err_y = abs(y_half - y_full) / (atol + rtol * max(abs(y_half), abs(y_full), 1.0))
    err_z = abs(z_half - z_full) / (atol + rtol * max(abs(z_half), abs(z_full), 1.0))
    err_w = abs(w_half - w_full) / (atol + rtol * max(abs(w_half), abs(w_full), 1.0))
    return max(err_y, err_z, err_w)


@numba.njit(cache=True)
def _shock_step_factor(err_norm):
    if err_norm <= 1.0e-16:
        return 5.0
    factor = 0.9 * err_norm ** -0.2
    if factor < 0.2:
        return 0.2
    if factor > 5.0:
        return 5.0
    return factor


@numba.njit(cache=True)
def _solve_shock_ode_numba_arrays(
    x_max, s, n, delta_inner, w_tr, A1, rk_dx, rtol, atol, ejecta_kind, initial_state
):
    x0, z0, w0 = initial_state
    y0 = 1.0

    base_steps = int(np.ceil((x_max - x0) / rk_dx))
    if base_steps < 1:
        base_steps = 1
    n_steps = base_steps * 8 + 1024
    if n_steps < 2048:
        n_steps = 2048
    if n_steps > 1000000:
        n_steps = 1000000

    x_values = np.empty(n_steps + 1, dtype=np.float64)
    y_values = np.empty(n_steps + 1, dtype=np.float64)
    z_values = np.empty(n_steps + 1, dtype=np.float64)
    w_values = np.empty(n_steps + 1, dtype=np.float64)

    x_values[0] = x0
    y_values[0] = y0
    z_values[0] = z0
    w_values[0] = w0

    x = x0
    y = y0
    z = z0
    w = w0

    status = 0
    used = 0
    h = min(rk_dx, max((x_max - x0) * 1.0e-4, 1.0e-5))
    min_h = max((x_max - x0) * 1.0e-14, 1.0e-12)

    while x < x_max:
        if used + 1 >= n_steps:
            status = -2
            break
        if x + h > x_max:
            h = x_max - x
        if h <= min_h:
            status = -3
            break

        y_full, z_full, w_full = _rk4_step_shock_x_numba(
            x, y, z, w, h, s, n, delta_inner, w_tr, A1, ejecta_kind
        )
        half_h = 0.5 * h
        y_mid, z_mid, w_mid = _rk4_step_shock_x_numba(
            x, y, z, w, half_h, s, n, delta_inner, w_tr, A1, ejecta_kind
        )
        y_half, z_half, w_half = _rk4_step_shock_x_numba(
            x + half_h,
            y_mid,
            z_mid,
            w_mid,
            half_h,
            s,
            n,
            delta_inner,
            w_tr,
            A1,
            ejecta_kind,
        )

        err_norm = _shock_step_error_norm(
            y_full, z_full, w_full, y_half, z_half, w_half, rtol, atol
        )

        if (
            not np.isfinite(err_norm)
            or not np.isfinite(y_half)
            or not np.isfinite(z_half)
            or not np.isfinite(w_half)
            or y_half <= 0.0
            or z_half <= 0.0
        ):
            h *= 0.25
            if h <= min_h:
                status = -1
                break
            continue

        factor = _shock_step_factor(err_norm)
        if err_norm > 1.0:
            h *= factor
            if h <= min_h:
                status = -3
                break
            continue

        x += h
        y = y_half
        z = z_half
        w = w_half

        used += 1
        x_values[used] = x
        y_values[used] = y
        z_values[used] = z
        w_values[used] = w

        h *= factor
        if h > rk_dx:
            h = rk_dx

    return status, used + 1, x_values, y_values, z_values, w_values


def _finite_shock_params(p, *, pure_csm):
    """Use the same finite ejecta and negligible seed for all CSM models."""
    if pure_csm:
        p = dict(p, M_ej=p["M_ej"]*constants.M_SUN/M_SUN,
                 M_csm=p["M_csm"]*constants.M_SUN/M_SUN,
                 R_in=p["R_in"]*constants.R_SUN/R_SUN,
                 R_csm=p["R_csm"]*constants.R_SUN/R_SUN,
                 density_profile="broken_power_law")
    # Start from ram-pressure balance with <= 1e-8 ejecta mass in the
    # numerical seed. The historical fixed dimensionless seed can itself
    # carry appreciable energy in a massive or very narrow wind.
    moment = _integral_power_law(1.0, p["x_max"], 2.0 - p["s"])
    return dict(
        p,
        shell_initial_z=min(1.0e-6, 1.0e-8 * moment * p["M_ej"] / p["M_csm"]),
        rtol_ode=min(p["rtol_ode"], 1.0e-9),
        atol_ode=min(p["atol_ode"], 1.0e-11),
    )


def _shock_initial_state(p, scales):
    if scales["ejecta_kind"] == _LEGACY_EJECTA:
        return 0.9999, 1.0e-3, 0.999

    # At first contact, solve ram pressure balance with the selected edge density.
    rho_ej = scales["rho_ej_tr"] * _f_rho_ej(1.0, 1.0, p, scales)
    sqrt_ej = np.sqrt(rho_ej)
    sqrt_csm = np.sqrt(scales["rho_0"])
    return 1.0, p.get("shell_initial_z", 1.0e-3), float(sqrt_ej / (sqrt_ej + sqrt_csm))


def _solve_shock_ode_numba(p):
    scales = _compute_csm_scales(p)
    status, n_used, x_values, y_values, z_values, w_values = _solve_shock_ode_numba_arrays(
        float(p["x_max"]),
        float(p["s"]),
        float(p["n"]),
        float(p["delta_inner"]),
        float(scales["w_tr"]),
        float(scales["A1"]),
        float(p["shock_rk_dx"]),
        float(p["rtol_ode"]),
        float(p["atol_ode"]),
        scales["ejecta_kind"],
        _shock_initial_state(p, scales),
    )
    if status < 0 or n_used < 2:
        raise RuntimeError("Numba shock ODE failed before reaching x_sh = R_csm / R_in.")

    x_values = np.asarray(x_values[:n_used], dtype=float)
    y_values = np.asarray(y_values[:n_used], dtype=float)
    z_values = np.asarray(z_values[:n_used], dtype=float)
    w_values = np.asarray(w_values[:n_used], dtype=float)

    y_sh_end = float(y_values[-1])
    y_end = float(scales["y_in"] * y_sh_end)
    t_end = float(scales["t_d"] * y_end)

    return {
        "solver": None,
        "solver_kind": "numba",
        "scales": scales,
        "x_sh_grid": x_values,
        "y_sh_grid": y_values,
        "z_sh_grid": z_values,
        "w_sh_grid": w_values,
        "y_sh_end": y_sh_end,
        "y_end": y_end,
        "t_end": t_end,
        "t_end_days": t_end / DAY,
        "x_end": float(x_values[-1]),
        "z_end": float(z_values[-1]),
        "w_end": float(w_values[-1]),
    }


def _solve_shock_ode_scipy(p):
    scales = _compute_csm_scales(p)

    def rhs(y_sh, state):
        return _shock_rhs(y_sh, state, p, scales)

    def event_xmax(y_sh, state):
        del y_sh
        return float(state[0] - p["x_max"])

    event_xmax.terminal = True
    event_xmax.direction = 1.0

    initial_state = _shock_initial_state(p, scales)
    sol = solve_ivp(
        rhs,
        (1.0, 1.0e5),
        initial_state,
        method="BDF",
        events=event_xmax,
        dense_output=True,
        rtol=p["rtol_ode"],
        atol=p["atol_ode"],
        max_step=p["shock_max_step"],
    )
    if sol.status < 0:
        raise RuntimeError(f"Shock ODE failed: {sol.message}")
    if sol.t_events[0].size == 0:
        raise RuntimeError("Shock ODE did not reach x_sh = R_csm / R_in.")
    if sol.sol is None:
        raise RuntimeError("Shock ODE did not return dense output.")

    y_sh_end = float(sol.t_events[0][0])
    final_state = np.asarray(sol.sol(y_sh_end), dtype=float)
    y_end = float(scales["y_in"] * y_sh_end)
    t_end = float(scales["t_d"] * y_end)

    return {
        "solver": sol,
        "solver_kind": "scipy",
        "scales": scales,
        "y_sh_end": y_sh_end,
        "y_end": y_end,
        "t_end": t_end,
        "t_end_days": t_end / DAY,
        "x_end": float(final_state[0]),
        "z_end": float(final_state[1]),
        "w_end": float(final_state[2]),
    }


def _attach_diffusion_boundary_crossing(shock, p):
    """Record when the forward shock crosses the tau-defined photosphere."""
    scales = shock["scales"]
    x_target = float(scales["x_diff_max"])
    if np.isclose(x_target, p["x_max"], rtol=1.0e-12, atol=1.0e-12):
        y_sh = float(shock["y_sh_end"])
        z_value = float(shock["z_end"])
        w_value = float(shock["w_end"])
    elif shock.get("solver_kind") == "numba":
        x_grid = np.asarray(shock["x_sh_grid"], dtype=float)
        y_grid = np.asarray(shock["y_sh_grid"], dtype=float)
        z_grid = np.asarray(shock["z_sh_grid"], dtype=float)
        w_grid = np.asarray(shock["w_sh_grid"], dtype=float)
        y_sh = float(np.interp(x_target, x_grid, y_grid))
        z_value = float(np.interp(x_target, x_grid, z_grid))
        w_value = float(np.interp(x_target, x_grid, w_grid))
    else:
        low = 1.0
        high = float(shock["y_sh_end"])
        solver = shock["solver"]
        for _ in range(72):
            middle = 0.5 * (low + high)
            x_middle = float(np.asarray(solver.sol(middle), dtype=float)[0])
            if x_middle < x_target:
                low = middle
            else:
                high = middle
        y_sh = 0.5 * (low + high)
        state = np.asarray(solver.sol(y_sh), dtype=float)
        z_value = float(state[1])
        w_value = float(state[2])

    y_diff_end = float(scales["y_in"] * y_sh)
    shock.update(
        {
            "x_diff_end": x_target,
            "y_sh_diff_end": y_sh,
            "y_diff_end": y_diff_end,
            "t_diff_end": float(scales["t_d"] * y_diff_end),
            "t_diff_end_days": float(scales["t_d"] * y_diff_end / DAY),
            "z_diff_end": z_value,
            "w_diff_end": w_value,
        }
    )
    return shock


def _solve_shock_ode(p):
    if p["shock_ode_solver"] == "scipy":
        shock = _solve_shock_ode_scipy(p)
    else:
        shock = _solve_shock_ode_numba(p)
    return _attach_diffusion_boundary_crossing(shock, p)


def _evaluate_shock_state(shock, y_sh_grid):
    if shock.get("solver_kind") == "numba":
        y_src = np.asarray(shock["y_sh_grid"], dtype=float)
        x_src = np.asarray(shock["x_sh_grid"], dtype=float)
        z_src = np.asarray(shock["z_sh_grid"], dtype=float)
        w_src = np.asarray(shock["w_sh_grid"], dtype=float)
        return np.vstack([
            np.interp(y_sh_grid, y_src, x_src),
            np.interp(y_sh_grid, y_src, z_src),
            np.interp(y_sh_grid, y_src, w_src),
        ])

    return np.asarray(shock["solver"].sol(y_sh_grid), dtype=float)


def _coalesce_scaled_time_duplicates(y_grid, time_scale, protected_points):
    """Merge y values separated by only a few physical-time ULPs.

    Event points are preferred over ordinary base-grid points so removing a
    machine-precision duplicate does not move a shock transition.
    """
    grid = np.asarray(y_grid, dtype=float)
    scale = float(time_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("CSM time-grid scale must be positive and finite.")

    scaled = grid * scale
    protected = {float(value) for value in protected_points}
    merged = [float(grid[0])]
    merged_scaled = [float(scaled[0])]
    for value, physical_time in zip(grid[1:], scaled[1:]):
        value = float(value)
        physical_time = float(physical_time)
        previous_time = merged_scaled[-1]
        separation = physical_time - previous_time
        resolution = 4.0 * max(
            abs(float(np.spacing(previous_time))),
            abs(float(np.spacing(physical_time))),
        )
        if separation > resolution:
            merged.append(value)
            merged_scaled.append(physical_time)
            continue
        if separation < 0.0:
            raise RuntimeError("Internal CSM physical time grid is decreasing.")
        if value in protected and merged[-1] not in protected:
            merged[-1] = value
            merged_scaled[-1] = physical_time

    out = np.asarray(merged, dtype=float)
    if out.size < 2 or np.any(np.diff(out * scale) <= 0.0):
        raise RuntimeError("Internal CSM physical time grid is not strictly increasing.")
    return out


def _build_expansion_profile(y_grid, shock, p, scales):
    y_end = float(shock["y_end"])
    y_sh_end = float(shock["y_sh_end"])
    w_end = max(float(shock["w_end"]), 1.0e-10)
    v_sh_end = scales["v_max"] * w_end
    t_sc = p["R_csm"] / v_sh_end
    cooling_rate = scales["t_d"] / t_sc

    expansion_factor = np.ones_like(y_grid, dtype=float)
    after_end = y_grid > y_end
    expansion_factor[after_end] = 1.0 + cooling_rate * (y_grid[after_end] - y_end)
    surface_beta = scales["beta_int"] * expansion_factor ** 2
    shock_active = y_grid <= (y_end + 1.0e-14)

    y_sh_grid = np.clip(y_grid / scales["y_in"], 1.0, y_sh_end)
    dense_state = _evaluate_shock_state(shock, y_sh_grid)
    x_sh = np.asarray(dense_state[0], dtype=float)
    z_sh = np.asarray(dense_state[1], dtype=float)
    w_sh = np.maximum(np.asarray(dense_state[2], dtype=float), 0.0)
    x_sh[~shock_active] = p["x_max"]
    z_sh[~shock_active] = float(shock["z_end"])
    w_sh[~shock_active] = w_end

    return (
        expansion_factor,
        surface_beta,
        shock_active,
        x_sh,
        z_sh,
        w_sh,
    )


@numba.njit(cache=True)
def _precompute_sources_numba(
    shock_active,
    x_sh,
    y_sh,
    w_sh,
    eps_sh,
    s,
    n,
    delta_inner,
    w_tr,
    A1,
    reverse_shock,
    R_in,
    rho_0,
    v_max,
    eps_rs,
    ejecta_kind,
):
    """Build the complete shock source history without Python time loops."""
    n_times = x_sh.size
    L_sh_heat_raw = np.zeros(n_times, dtype=np.float64)
    L_forward_shock_raw = np.zeros(n_times, dtype=np.float64)
    L_reverse_shock_raw = np.zeros(n_times, dtype=np.float64)

    for i in range(n_times):
        if not shock_active[i]:
            continue

        x_value = x_sh[i]
        y_value = max(y_sh[i], 1.0e-12)
        w_value = max(w_sh[i], 0.0)
        forward_amplitude = eps_sh * x_value ** (-s) * w_value ** 3
        reverse_amplitude = 0.0
        if reverse_shock:
            ejecta_speed = x_value / y_value
            relative_speed = max(ejecta_speed - w_value, 0.0)
            ejecta_density = _f_rho_ej_scalar_numba(
                x_value, y_value, w_tr, n, delta_inner, ejecta_kind,
            )
            reverse_amplitude = (
                eps_rs * A1 * ejecta_density * relative_speed ** 3
            )
        amplitude = forward_amplitude + reverse_amplitude
        dimensional_factor = (
            2.0 * PI * (R_in * x_value) ** 2 * rho_0 * v_max ** 3
        )
        L_forward_shock_raw[i] = dimensional_factor * forward_amplitude
        L_reverse_shock_raw[i] = dimensional_factor * reverse_amplitude
        L_sh_heat_raw[i] = dimensional_factor * amplitude

    return L_sh_heat_raw, L_forward_shock_raw, L_reverse_shock_raw


def _precompute_sources(
    y_grid,
    p,
    scales,
    shock_active,
    x_sh,
    w_sh,
):
    n_times = np.asarray(y_grid).size
    if not (
        np.asarray(shock_active).size == n_times
        and np.asarray(x_sh).size == n_times
        and np.asarray(w_sh).size == n_times
    ):
        raise ValueError("CSM shock source histories must share the time-grid length.")
    y_sh_values = np.asarray(y_grid, dtype=float) / float(scales["y_in"])
    (
        L_sh_heat_raw,
        L_forward_shock_raw,
        L_reverse_shock_raw,
    ) = _precompute_sources_numba(
        np.asarray(shock_active, dtype=np.bool_),
        np.asarray(x_sh, dtype=float),
        y_sh_values,
        np.asarray(w_sh, dtype=float),
        float(p["eps_sh"]),
        float(p["s"]),
        float(p["n"]),
        float(p["delta_inner"]),
        float(scales["w_tr"]),
        float(scales["A1"]),
        bool(p["reverse_shock"]),
        float(p["R_in"]),
        float(scales["rho_0"]),
        float(scales["v_max"]),
        float(p.get("eps_rs", p["eps_sh"])),
        int(scales.get("ejecta_kind", _LEGACY_EJECTA)),
    )

    return {
        "L_sh_heat": L_sh_heat_raw.copy(),
        "L_forward_shock": L_forward_shock_raw,
        "L_reverse_shock": L_reverse_shock_raw,
    }


def _photosphere(L_bol, expansion_factor, x_sh, radiative_phase_code, p, scales):
    R_out = p["R_csm"] * expansion_factor
    L_pos = np.maximum(np.asarray(L_bol, dtype=float), 1.0e-300)

    phase_code = np.asarray(radiative_phase_code, dtype=np.int8)
    R_ph = np.full(L_pos.shape, scales["R_diff"], dtype=float)
    shock_following = phase_code == 1
    cooling = phase_code == 2
    R_ph[shock_following] = (
        p["R_in"] * np.asarray(x_sh, dtype=float)[shock_following]
    )
    # After the forward shock exits the CSM, the shocked shell cools while
    # expanding homologously.  Its emitting radius follows the expanding
    # CSM outer radius; the luminosity comes from the cooling solution.
    R_ph[cooling] = R_out[cooling]
    T_eff = (
        L_pos
        / (4.0 * PI * SIGMA_SB * np.maximum(R_ph, 1.0e-300) ** 2)
    ) ** 0.25
    return T_eff, R_ph, R_out


class CSMModel:
    """
    Pure CSM-interaction light-curve model.

    Public API parameter order:
    (M_ej, E_sn, M_csm, R_csm_out, kappa, s, n, delta, eps_sh, T_floor)

    The public API inserts the internal R_csm_in value before calling this
    engine. Advanced direct calls use:
    (M_ej, E_sn, M_csm, R_csm_out, R_csm_in, kappa, s, n, delta, eps_sh,
    T_floor)

    Units:
    - M_csm, M_ej: solar mass
    - E_sn: 1e51 erg
    - R_csm_out: solar radius
    - kappa: cm^2 g^-1
    - s: CSM density power-law index
    - eps_sh: dimensionless

    Public API defaults:
    - R_csm_in = 100 R_sun
    - n = 10 and delta = 0 when omitted in forward calls
    - n = 10 and delta = 0 are fixed in fits unless explicit priors are supplied

    Legacy shorter theta:
    (M_csm, M_ej, E_sn_51, R_in, R_csm, kappa, eps_sh)
    (M_csm, M_ej, E_sn_51, R_in, R_csm, kappa, eps_sh, s)
    """

    _warmup_theta = (5.0, 1.0, 1.0, 10000.0, 0.34, 2.0, 1.0, 5000.0)
    _warmup_kwargs = {"Nx": 20, "Ny": 40, "t_max_days": 20.0}

    def __init__(self, *, warmup=False):
        if warmup:
            self.warmup()

    def warmup(self, **kwargs):
        warmup_kwargs = dict(self._warmup_kwargs)
        warmup_kwargs.update(kwargs)
        self.calculate_light_curve(self._warmup_theta, **warmup_kwargs)
        return self

    def _params_from_theta(
        self,
        theta,
        Nx,
        Ny,
        t_max_days,
        s=2.0,
        n=DEFAULT_EJECTA_N,
        delta_inner=DEFAULT_EJECTA_DELTA,
        T_floor=5000.0,
        rtol_ode=1.0e-6,
        atol_ode=1.0e-8,
        shock_max_step=0.8,
        shock_ode_solver="numba",
        shock_rk_dx=0.05,
        shock_kernel_cells=2,
        shock_kernel_width_Rsun=0.0,
        photosphere_mode="tau",
        reverse_shock=False,
    ):
        p = _build_params(
            theta,
            Nx,
            Ny,
            t_max_days,
            s,
            n,
            delta_inner,
            T_floor,
            rtol_ode,
            atol_ode,
            shock_max_step,
            shock_ode_solver,
            shock_rk_dx,
            shock_kernel_cells,
            shock_kernel_width_Rsun,
            photosphere_mode,
            reverse_shock,
        )
        return _finite_shock_params(p, pure_csm=True)

    def calculate_light_curve(
        self, theta, Nx=DEFAULT_NX, Ny=DEFAULT_NY, t_max_days=150.0, return_full=False, *,
        store_history=False, **kwargs,
    ):
        """Conservative moving heat source with direct profile cooling."""
        from .csm_conservative import solve_source

        p = self._params_from_theta(theta, Nx, Ny, t_max_days, **kwargs)
        return solve_source(p, theta, return_full, store_history=store_history)

    def calculate_shock_diagnostics(
        self, theta, Nx=DEFAULT_NX, Ny=DEFAULT_NY, t_max_days=150.0, **kwargs,
    ):
        """Return shock and optical-depth diagnostics without solving diffusion."""
        p = self._params_from_theta(theta, Nx, Ny, t_max_days, **kwargs)
        shock = _solve_shock_ode(p)
        scales = shock["scales"]
        radius_unit = constants.R_SUN if "density_profile" in p else R_SUN
        return {
            "tau_total": float(scales["tau_total"]),
            "x_ph": float(scales["x_diff_max"]),
            "R_ph_Rsun": float(scales["R_diff"] / radius_unit),
            "R_csm_out_Rsun": float(p["R_csm"] / radius_unit),
            "diffusion_boundary_crossing_day": float(shock["t_diff_end_days"]),
            "shock_end_day": float(shock["t_end_days"]),
            "reverse_shock": bool(p["reverse_shock"]),
            "v_ej_mean_km_s": float(scales["v_ej_mean"] / 1.0e5),
        }

    def calculate_dynamics(self, theta, Nx=DEFAULT_NX, Ny=DEFAULT_NY, t_max_days=150.0, **kwargs):
        result = self.calculate_light_curve(theta, Nx=Nx, Ny=Ny, t_max_days=t_max_days, return_full=True, **kwargs)
        return result["t_s"], result["v_sh"], result["L_sh_heat"]

    def L_bol(self, t_obs, theta, z=0.0, **kwargs):
        t_s, L_series, _, _ = self.calculate_light_curve(theta, **kwargs)
        t_obs_days = np.asarray(t_obs, dtype=float)
        t_obs_grid_days = (t_s * (1.0 + z)) / DAY
        return interp_fit(
            t_obs_grid_days,
            np.asarray(L_series, dtype=float),
            t_obs_days,
            yscale="log10",
            fill="edge",
            preserve_zero=True,
        )
