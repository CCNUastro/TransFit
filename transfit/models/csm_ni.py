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
    _finite_shock_params,
    _build_params,
    _integral_power_law,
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
        density_profile=None, nickel_R0=None, shell_width_fraction=None,
        store_history=False, rtol_ode=1.e-6, atol_ode=1.e-8, shock_max_step=0.8,
        shock_ode_solver="numba", shock_rk_dx=0.05,
    ):
        """Transport ejecta light and shock heat through the same CSM grid."""
        return self._calculate_variant(
            theta, Nx, Ny, t_max_days, return_full, density_profile=density_profile,
            nickel_R0=nickel_R0, shell_width_fraction=shell_width_fraction,
            store_history=store_history, rtol_ode=rtol_ode, atol_ode=atol_ode,
            shock_max_step=shock_max_step, shock_ode_solver=shock_ode_solver,
            shock_rk_dx=shock_rk_dx,
        )

    def _calculate_variant(
        self, theta, Nx=100, Ny=1000, t_max_days=150., return_full=False, *,
        density_profile=None, nickel_R0=None, shell_width_fraction=None,
        solver_mode="conservative_source", store_history=False,
        rtol_ode=1.e-6, atol_ode=1.e-8, shock_max_step=0.8,
        shock_ode_solver="numba", shock_rk_dx=0.05,
    ):
        """Solve the interaction and cooling stages on one radial CSM grid.

        The CSM receives radioactive ejecta light through shock exit.
        During cooling add new ejecta light to the escaping CSM luminosity
        before evaluating the photosphere. The ledger covers only the CSM.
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
        if solver_mode == "moving_shell":
            from .csm_shell import solve_shell

            ni = dict(R0=nickel_R0*R_SUN, mni=mni*M_SUN, fni=fni, kej=kej, kg=kg)
            return solve_shell(p, values, return_full, store_history=store_history, nickel=ni)
        if solver_mode != "conservative_source":
            raise ValueError("Unsupported CSM+Ni solver_mode.")
        from .csm_conservative import solve_source

        p = _finite_shock_params(p, pure_csm=False)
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

        state = solve_source(
            p, values, return_full, store_history=store_history, nickel_luminosity=radioactive_luminosity,
            initial_ejecta_radius=nickel_R0 * R_SUN,
        )
        if return_full:
            self._add_energy_diagnostics(state, kej)
        return state

    @staticmethod
    def _add_energy_diagnostics(state, kappa_ej):
        p, scales = state["params"], state["scales"]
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

        outgoing = state["L_surface"]
        with np.errstate(over="ignore"):
            escape_time = np.divide(
                state["E_rad"], outgoing, out=np.full_like(outgoing, np.inf), where=outgoing > 0.,
            )
        state.update(
            R_sh=shock_radius, density_profile=p["density_profile"], v_ej_max=scales["v_max"],
            L_fs=state["L_forward_shock"], L_rs=state["L_reverse_shock"],
            tau_csm=scales["tau_in"] * csm_column,
            tau_shell=shell_column / (4. * PI * shock_radius**2),
            t_escape=escape_time, L_outer_grid=outgoing, u0=scales["u0"],
            E_ad=state["E_pdv"],
            relative_energy_residual=state["energy_residual"] / np.maximum(state["E_injected"], 1.e-300),
        )

    def calculate_dynamics(self, theta, **kwargs):
        kwargs.pop("return_full", None)
        state = self.calculate_light_curve(theta, return_full=True, **kwargs)
        return state["t_s"], state["v_sh"], state["L_sh_heat"]

    def L_bol(self, t_obs, theta, z=0., **kwargs):
        t, luminosity, _, _ = self.calculate_light_curve(theta, **kwargs)
        return interp_fit(t * (1. + float(z)) / DAY, luminosity, np.asarray(t_obs, float),
                          yscale="log10", fill="edge", preserve_zero=True)
