"""Radioactive ejecta coupled to a thin-shell and CSM radiation reservoir."""

import numpy as np

from transfit.constants import C_LIGHT, DAY, M_SUN, PI, R_SUN, SIGMA_SB
from transfit.exceptions import NonPhysicalModelError
from transfit.model_registry import CANONICAL_CSM_NI, csm_ni_density_profile
from transfit.modules.interp import interp_fit
from .csm import (
    DEFAULT_EJECTA_DELTA,
    DEFAULT_EJECTA_N,
    _build_expansion_profile,
    _build_params,
    _build_y_grid,
    _f_rho_ej,
    _integral_power_law,
    _rho_csm_of_x,
    _solve_shock_ode,
)
from .nickel import NickelModel


class CSMNiModel:
    """Use the Nickel engine and a common density profile for the shock upstream."""

    model_name = CANONICAL_CSM_NI
    _warmup_theta = (5., 1., .05, .5, 1., 100., 10000., .1, .2, .03, 2., .5, 0., 5000.)

    def __init__(self, *, warmup=False):
        self._nickel = NickelModel()
        if warmup:
            self.warmup()

    def warmup(self, **kwargs):
        options = {"Nx": 20, "Ny": 40, "t_max_days": 20., **kwargs}
        self.calculate_light_curve(self._warmup_theta, **options)
        return self

    def calculate_light_curve(
        self, theta, Nx=100, Ny=1000, t_max_days=150., return_full=False, *,
        density_profile=None, nickel_R0=None, shell_width_fraction=0.1,
        rtol_ode=1.e-6, atol_ode=1.e-8, shock_max_step=0.8,
        shock_ode_solver="numba", shock_rk_dx=0.05,
    ):
        values = tuple(map(float, theta))
        if len(values) == 14:
            values += (DEFAULT_EJECTA_DELTA, DEFAULT_EJECTA_N)
        if len(values) != 16 or not np.isfinite(values).all():
            raise ValueError("CSMNiModel requires 14 or 16 finite parameters.")
        (mej, esn, mni, fni, mcsm, rin, rout, kej, kcsm, kg, s, efs, ers,
         tfloor, delta, n) = values
        profile = csm_ni_density_profile(self.model_name, density_profile)
        if nickel_R0 is None:
            nickel_R0 = 0.01 if profile == "exponential" else 10.0
        if not (0. <= fni <= 1. and mni >= 0.):
            raise ValueError("f_ni must be in [0, 1] and M_ni must be nonnegative.")
        mixed_mass = fni * mej
        tolerance = 1.e-12 * max(abs(mni), abs(mixed_mass), 1.)
        if mni > mixed_mass + tolerance:
            raise NonPhysicalModelError("Nickel mass-coordinate mixing requires M_ni <= f_ni*M_ej.")
        if not (kej > 0. and kg > 0. and 0. <= ers <= 1. and 0. < shell_width_fraction <= 1.):
            raise ValueError("Invalid ejecta opacity, reverse shock efficiency, or shell width.")
        if profile == "broken_power_law" and not (0. <= delta <= 1.):
            raise ValueError("delta must be in [0, 1] for broken-power-law ejecta.")
        if not np.isfinite(nickel_R0) or nickel_R0 <= 0.:
            raise ValueError("nickel_R0 must be positive and finite.")
        if rin <= nickel_R0:
            raise NonPhysicalModelError("R_csm_in must exceed the ejecta initial radius nickel_R0.")
        if not 0. < rin < rout:
            raise NonPhysicalModelError("R_csm_out must exceed R_csm_in > 0.")

        p = _build_params(
            (mej, esn, mcsm, rout, rin, kcsm, s, n, delta, efs, tfloor),
            Nx, Ny, t_max_days, s, n, delta, tfloor, rtol_ode, atol_ode,
            shock_max_step, shock_ode_solver, shock_rk_dx, 2, 0., "outer", ers > 0.,
        )
        # The stand-alone CSM model has legacy solar units. Use the Nickel
        # engine's units throughout the combined model so both stages agree.
        p.update(
            M_ej=mej * M_SUN, M_csm=mcsm * M_SUN, R_in=rin * R_SUN, R_csm=rout * R_SUN,
            density_profile=profile,
        )
        shock = _solve_shock_ode(p)
        scales = shock["scales"]
        t_offset = nickel_R0 * R_SUN / scales["v_max"]
        t_contact = (rin - nickel_R0) * R_SUN / scales["v_max"]
        t_exit = shock["t_end"] - t_offset
        times = _build_y_grid(0., t_exit, t_max_days * DAY, 4 * int(Ny), y_extra=[t_contact])

        # The shock solver measures time from zero radius. Nickel transport
        # starts at R_0, so express both on the same time since explosion.
        age = times + t_offset
        y = np.maximum(age, scales["t_in"]) / scales["t_d"]
        expansion, _, _, xsh, zsh, wsh = _build_expansion_profile(y, shock, p, scales)
        before = times < t_contact
        active = ~before & (times <= t_exit)
        xsh[before] = 1.
        zsh[before] = 0.
        wsh[before] = 0.
        xsh[~before & ~active] = p["x_max"]

        v_rms = np.sqrt(2. * p["E_sn"] / p["M_ej"]) / 1.e9
        nickel_theta = (mej, v_rms, 0., mni, nickel_R0, fni, kej, kg, tfloor, delta, n)
        nickel = self._nickel.calculate_transport(
            nickel_theta, Nx=Nx, Ny=Ny, t_max_days=t_max_days, density_profile=profile,
        )
        Lni = np.interp(times, nickel.t_s, nickel.Lbol, left=0.)
        if np.any(~np.isfinite(Lni)) or np.any(Lni < 0.):
            raise NonPhysicalModelError("Nickel ejecta transport produced invalid luminosity.")

        R_out = p["R_csm"] * expansion
        Rsh = p["R_in"] * xsh
        Rsh[~active & ~before] = R_out[~active & ~before]
        vsh = scales["v_max"] * wsh
        area_factor = 2. * PI * Rsh[active]**2
        rho_csm = _rho_csm_of_x(xsh[active], p, scales)
        rho_ej = scales["rho_ej_tr"] * _f_rho_ej(
            xsh[active], age[active] / scales["t_in"], p, scales,
        )
        reverse_speed = np.maximum(Rsh[active] / age[active] - vsh[active], 0.)
        Lfs = np.zeros_like(times)
        Lrs = np.zeros_like(times)
        Lfs[active] = efs * area_factor * rho_csm * vsh[active]**3
        Lrs[active] = ers * area_factor * rho_ej * reverse_speed**3
        shock_power = Lfs + Lrs

        mass_scale = 4. * PI * scales["rho_0"] * p["R_in"]**3
        shell_mass = np.maximum(zsh * mass_scale, 0.)
        radius_ratio = np.clip(xsh, 1., p["x_max"])
        csm_column = np.array([
            _integral_power_law(x, p["x_max"], -s) if x < p["x_max"] else 0.
            for x in radius_ratio
        ])
        swept_mass = np.array([
            _integral_power_law(1., x, 2.-s) if x > 1. else 0.
            for x in radius_ratio
        ]) * mass_scale
        swept_mass = np.minimum(swept_mass, shell_mass)
        tau_csm = kcsm * scales["rho_0"] * p["R_in"] * csm_column
        tau_shell = (kcsm*swept_mass + kej*(shell_mass-swept_mass)) / (4. * PI * Rsh**2)
        shell_delay = 3. * tau_shell * shell_width_fraction * Rsh / C_LIGHT
        escape_time = (R_out - Rsh) * (1. + 3. * tau_csm) / C_LIGHT + shell_delay
        escape_rate = 1. / np.maximum(escape_time, 1.e-30)
        adiabatic_rate = shell_delay * escape_rate * vsh / Rsh

        # Backward Euler with the same step-integrated injection and losses.
        # A step ending at first contact has zero shock energy.
        shock_injection = np.where(before[:-1], 0., shock_power[1:])
        dt = np.diff(times)
        step_injected = dt * (Lni[1:] + shock_injection)
        stored = np.zeros_like(times)
        denominator = 1. + dt * (escape_rate[1:] + adiabatic_rate[1:])
        for i in range(dt.size):
            stored[i+1] = (stored[i] + step_injected[i]) / denominator[i]
        luminosity = stored[1:] * escape_rate[1:]
        Lsafe = np.maximum(luminosity, 1.e-300)
        outer_radius = R_out[1:]
        temperature = (Lsafe / (4. * PI * SIGMA_SB * outer_radius**2))**0.25
        rph = np.where(
            temperature < tfloor, np.sqrt(Lsafe / (4. * PI * SIGMA_SB * tfloor**4)), outer_radius,
        )
        teff = np.maximum(temperature, tfloor)
        if return_full:
            injected = np.cumsum(step_injected)
            escaped = np.cumsum(dt * luminosity)
            adiabatic = np.cumsum(dt * stored[1:] * adiabatic_rate[1:])
            residual = stored[1:] + escaped + adiabatic - injected
            return dict(
                t_s=times[1:], t_day=times[1:] / DAY, L_bol=Lsafe, T_eff=teff,
                R_ph=rph, R_sh=Rsh[1:], R_out=outer_radius, v_sh=vsh[1:],
                density_profile=profile, v_ej_max=scales["v_max"],
                shock_active=active[1:], shock_start_day=t_contact / DAY, shock_end_day=t_exit / DAY,
                L_ni_ejecta=Lni[1:], L_fs=Lfs[1:], L_rs=Lrs[1:], L_sh_heat=shock_power[1:],
                tau_csm=tau_csm[1:], tau_shell=tau_shell[1:], t_escape=escape_time[1:],
                E_rad=stored[1:], E_injected=injected, E_escaped=escaped, E_ad=adiabatic,
                energy_residual=residual,
                relative_energy_residual=residual / np.maximum(injected, 1.e-300),
            )
        return times[1:], Lsafe, teff, rph

    def calculate_dynamics(self, theta, **kwargs):
        kwargs.pop("return_full", None)
        state = self.calculate_light_curve(theta, return_full=True, **kwargs)
        return state["t_s"], state["v_sh"], state["L_sh_heat"]

    def L_bol(self, t_obs, theta, z=0., **kwargs):
        t, luminosity, _, _ = self.calculate_light_curve(theta, **kwargs)
        return interp_fit(t * (1. + float(z)) / DAY, luminosity, np.asarray(t_obs, float),
                          yscale="log10", fill="edge")
