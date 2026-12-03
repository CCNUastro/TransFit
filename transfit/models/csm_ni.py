"""Radioactive ejecta coupled to radial diffusion through the CSM."""

import warnings

import numpy as np

from transfit.constants import DAY, M_SUN, PI, R_SUN
from transfit.exceptions import NonPhysicalModelError
from transfit.model_registry import CANONICAL_CSM_NI, csm_ni_density_profile
from transfit.modules.interp import interp_fit
from .csm import (
    DEFAULT_EJECTA_DELTA,
    DEFAULT_EJECTA_N,
    CSMModel,
    _build_params,
    _diffusion_stencil,
    _integral_power_law,
)
from .nickel import NickelModel


def _energy_ledger(
    times, expansion, stored, injected_power, luminosity, exit_index, midpoint,
):
    """Evaluate the CSM diffusion energy balance with solver quadrature."""
    dt = np.diff(times)
    a_old, a_new = expansion[:-1], expansion[1:]
    average_a = 0.5 * (a_old + a_new)
    # The stationary interaction stage uses the source at both ends of each step.
    injected = np.zeros_like(dt)
    injected[:exit_index] = 0.5 * dt[:exit_index] * (
        injected_power[:exit_index] + injected_power[1:exit_index + 1]
    )
    # Discrete integration by parts in d(a E_rad)/dt gives cooling losses.
    escaped = 0.5 * dt * (
        a_old * luminosity[:-1] + a_new * luminosity[1:]
    ) / average_a
    adiabatic = 0.5 * (stored[:-1] + stored[1:]) * (a_new - a_old) / average_a
    if midpoint is not None:
        midpoint_energy, midpoint_luminosity = midpoint
        a_mid = average_a[exit_index]
        step = 0.5 * dt[exit_index]
        # The first cooling step consists of two backward-Euler half steps.
        escaped[exit_index] = step * (midpoint_luminosity + luminosity[exit_index + 1])
        adiabatic[exit_index] = (
            stored[exit_index] * (a_mid - a_old[exit_index]) / a_mid
            + midpoint_energy * (a_new[exit_index] - a_mid) / a_new[exit_index]
        )
    return np.cumsum(injected), np.cumsum(escaped), np.cumsum(adiabatic)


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
        density_profile=None, nickel_R0=None, shell_width_fraction=None,
        rtol_ode=1.e-6, atol_ode=1.e-8, shock_max_step=0.8,
        shock_ode_solver="numba", shock_rk_dx=0.05,
    ):
        """Solve the interaction and cooling stages on one radial CSM grid.

        In the full diagnostics, ``e_hist`` is the energy density in units of
        ``u0`` and ``t_escape`` is the instantaneous ratio of stored energy to
        outgoing luminosity. The energy ledger covers the CSM grid.
        """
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
        if not (kej > 0. and kg > 0. and 0. <= ers <= 1.):
            raise ValueError("Invalid ejecta opacity or reverse shock efficiency.")
        if shell_width_fraction is not None:
            if not 0. < shell_width_fraction <= 1.:
                raise ValueError("shell_width_fraction must be in (0, 1].")
            warnings.warn(
                "shell_width_fraction is deprecated. The radial CSM solver uses its own grid.",
                DeprecationWarning, stacklevel=2,
            )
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
            shock_max_step, shock_ode_solver, shock_rk_dx, 2, 0., "tau", ers > 0.,
        )
        # The stand-alone CSM model has legacy solar units. Use the Nickel
        # engine's units throughout the combined model so both stages agree.
        p.update(
            M_ej=mej * M_SUN, M_csm=mcsm * M_SUN, R_in=rin * R_SUN, R_csm=rout * R_SUN,
            density_profile=profile, eps_rs=ers,
        )
        v_rms = np.sqrt(2. * p["E_sn"] / p["M_ej"]) / 1.e9
        nickel_theta = (mej, v_rms, 0., mni, nickel_R0, fni, kej, kg, tfloor, delta, n)

        def radioactive_luminosity(times):
            if mni == 0.:
                return np.zeros_like(times)
            nickel = self._nickel.calculate_transport(
                nickel_theta, Nx=Nx, Ny=Ny, t_max_days=max(t_max_days, times[-1] / DAY),
                density_profile=profile,
            )
            luminosity = np.interp(times, nickel.t_s, nickel.Lbol, left=0.)
            if np.any(~np.isfinite(luminosity)) or np.any(luminosity < 0.):
                raise NonPhysicalModelError("Nickel ejecta transport produced invalid luminosity.")
            return luminosity

        state = CSMModel._solve_light_curve(
            p, values, return_full, nickel_luminosity=radioactive_luminosity,
            initial_ejecta_radius=nickel_R0 * R_SUN,
        )
        if not return_full:
            times, luminosity, temperature, radius = state
            return times, np.maximum(luminosity, 1.e-300), temperature, radius

        self._add_energy_diagnostics(state, kej)
        state["L_bol"] = np.maximum(state["L_bol"], 1.e-300)
        return state

    @staticmethod
    def _add_energy_diagnostics(state, kappa_ej):
        p, scales = state["params"], state["scales"]
        x_grid = state["x_grid"]
        dx = float(x_grid[1] - x_grid[0])
        mass_scale = 4. * PI * scales["rho_0"] * p["R_in"]**3
        shell_mass = np.maximum(state["z_sh"] * mass_scale, 0.)
        radius_ratio = np.clip(state["x_sh"], 1., p["x_max"])
        csm_column = np.array([
            _integral_power_law(x, p["x_max"], -p["s"]) if x < p["x_max"] else 0.
            for x in radius_ratio
        ])
        swept_mass = np.array([
            _integral_power_law(1., x, 2. - p["s"]) if x > 1. else 0.
            for x in radius_ratio
        ]) * mass_scale
        swept_mass = np.minimum(swept_mass, shell_mass)
        shock_radius = p["R_in"] * radius_ratio * state["expansion_factor"]
        shell_column = p["kappa"] * swept_mass + kappa_ej * (shell_mass - swept_mass)

        times = np.r_[state.pop("initial_time_s"), state["t_s"]]
        expansion = np.r_[1., state["expansion_factor"]]
        energy_per_cell = 4. * PI * p["R_in"]**3 * scales["u0"] * x_grid[1:-1]**2 * dx
        _, right = _diffusion_stencil(x_grid, dx, p["x_max"], p["s"])
        outer_flux_factor = energy_per_cell[-1] * right[-1] / scales["t_d"]
        e_hist = state["e_hist"]
        stored = np.r_[0., (e_hist[:, 1:-1] @ energy_per_cell) * expansion[1:]**3]
        # The photospheric diagnostic may be interior to the diffusion grid.
        # Conservation uses the flux through the actual grid boundary.
        outgoing = np.r_[0., outer_flux_factor * expansion[1:]**4 * (e_hist[:, -2] - e_hist[:, -1])]
        nickel_power = np.r_[state.pop("initial_nickel_luminosity"), state["L_ni_injected"]]
        shock_power = np.r_[state.pop("initial_shock_power"), state["L_sh_heat"]]
        exit_index = state.pop("shock_end_index")
        midpoint_profile = state.pop("first_cooling_midpoint")
        midpoint = None
        if midpoint_profile is not None:
            a_mid = 0.5 * (expansion[exit_index] + expansion[exit_index + 1])
            midpoint = (
                (midpoint_profile[1:-1] @ energy_per_cell) * a_mid**3,
                outer_flux_factor * a_mid**4 * (midpoint_profile[-2] - midpoint_profile[-1]),
            )
        injected, escaped, adiabatic = _energy_ledger(
            times, expansion, stored, nickel_power + shock_power, outgoing,
            exit_index, midpoint,
        )
        residual = stored[1:] + escaped + adiabatic - injected
        with np.errstate(over="ignore"):
            escape_time = np.divide(
                stored[1:], outgoing[1:], out=np.full_like(outgoing[1:], np.inf),
                where=outgoing[1:] > 0.,
            )
        state.update(
            R_sh=shock_radius, density_profile=p["density_profile"], v_ej_max=scales["v_max"],
            L_fs=state["L_forward_shock"], L_rs=state["L_reverse_shock"],
            tau_csm=scales["tau_in"] * csm_column,
            tau_shell=shell_column / (4. * PI * shock_radius**2),
            t_escape=escape_time, L_outer_grid=outgoing[1:], u0=scales["u0"],
            E_rad=stored[1:], E_injected=injected, E_escaped=escaped, E_ad=adiabatic,
            energy_residual=residual,
            relative_energy_residual=residual / np.maximum(injected, 1.e-300),
        )

    def calculate_dynamics(self, theta, **kwargs):
        kwargs.pop("return_full", None)
        state = self.calculate_light_curve(theta, return_full=True, **kwargs)
        return state["t_s"], state["v_sh"], state["L_sh_heat"]

    def L_bol(self, t_obs, theta, z=0., **kwargs):
        t, luminosity, _, _ = self.calculate_light_curve(theta, **kwargs)
        return interp_fit(t * (1. + float(z)) / DAY, luminosity, np.asarray(t_obs, float),
                          yscale="log10", fill="edge")
