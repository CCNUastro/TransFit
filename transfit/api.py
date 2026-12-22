# transfit/api.py
from __future__ import annotations

from dataclasses import dataclass, replace
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Literal, Any, Tuple

import numpy as np

from .data import BolometricData, MultiBandData
from .modules.extinction import ExtinctionSpec, normalize_extinction, validate_extinction_spec
from .modules.filters import FilterProfile, normalize_filters, validate_filter_map
from .modules.interp import interp_fit
from .modules.labels import normalize_band_label
from .modules.likelihood import gaussian_lnlike_with_nuisance
from .modules.photometry import evaluate_multiband_observer_output, validate_observation_mode
from .modules.sed import BlackbodySED, sed_to_dict
from .exceptions import NonPhysicalModelError
from .model_registry import (
    CSM_NI_MODELS, canonical_model_name, csm_ni_density_profile, forward_param_defaults,
)
from .samplers import FitResult, run_emcee, run_zeus, run_dynesty
from .priors import MixedBoundsPrior, build_bounds
from .priors.nuisance import LIKELIHOOD_NUISANCE_PARAM_SPECS
from transfit.constants import DAY, MPC, PC


# -------------------------
# Internal forward metadata
# -------------------------

_BOL_INTERNAL_T_FLOOR = 1000.0
_FIT_T_MAX_DAYS_DEFAULT = 150.0
_FIT_T_MAX_DAYS_PADDING = 20.0
_CSM_INTERNAL_R_CSM_IN = 100.0


class _NonPhysicalModelOutput(ValueError):
    """Raised when a solved model state is not usable as a physical prediction."""


def _cosmo_luminosity_distance_cm(z: float) -> float:
    from astropy.cosmology import Planck15 as cosmo
    import astropy.units as u

    return cosmo.luminosity_distance(float(z)).to(u.cm).value


def _distance_cm_from_modulus(distance_modulus: float) -> float:
    return (10.0 ** ((float(distance_modulus) + 5.0) / 5.0)) * PC


def _distance_modulus_from_cm(distance_cm: float) -> float:
    d_pc = float(distance_cm) / PC
    return 5.0 * np.log10(d_pc) - 5.0


@dataclass(frozen=True)
class _Distance:
    z: Optional[float] = None
    DL_cm: Optional[float] = None
    source: Optional[str] = None

    def get_z(self) -> float:
        return float(self.z or 0.0)

    def get_DL_cm(self) -> float:
        if self.DL_cm is not None:
            dl = float(self.DL_cm)
            if self.z is not None:
                dl_cosmo = _cosmo_luminosity_distance_cm(float(self.z))
                if np.isfinite(dl_cosmo) and dl_cosmo > 0.0:
                    frac = abs(dl - dl_cosmo) / dl_cosmo
                    if frac > 0.05:
                        warnings.warn(
                            "Using a user-supplied explicit distance that differs from the Planck15 luminosity distance "
                            "implied by z by more than 5%. z is still used for time/frequency redshift terms.",
                            stacklevel=2,
                        )
            return dl
        if self.z is None:
            raise ValueError("Distance needs either an explicit distance or z.")
        return _cosmo_luminosity_distance_cm(float(self.z))


def _distance_from_public_inputs(
    *,
    z: Optional[float],
    distance_modulus: Optional[float],
    require_distance: bool,
) -> _Distance:
    z_norm = None if z is None else float(z)
    if z_norm is not None and not np.isfinite(z_norm):
        raise ValueError("z must be finite when provided.")
    if z_norm is not None and z_norm < 0.0:
        raise ValueError("z must be non-negative when provided.")

    dl_norm = None
    source = None
    if distance_modulus is not None:
        dl_norm = _distance_cm_from_modulus(float(distance_modulus))
        source = "distance_modulus"

    if dl_norm is not None and (not np.isfinite(dl_norm) or dl_norm <= 0.0):
        raise ValueError("Explicit distance must be positive and finite.")
    if require_distance and z_norm is None and dl_norm is None:
        raise ValueError(
            "Provide `z` or an explicit distance via `distance_modulus`."
        )
    if source is None and z_norm is not None:
        source = "from_z"
    return _Distance(z=z_norm, DL_cm=dl_norm, source=source)


@dataclass(frozen=True)
class _Context:
    """
    Internal context for forward-model evaluation.

    - Multi-band prediction: filters is required.
    """
    distance: _Distance
    filters: Optional[Dict[str, FilterProfile]] = None
    y_kind: Literal["mag", "flux"] = "mag"
    mag_system: Literal["ab", "vega"] = "ab"
    extinction: Optional[ExtinctionSpec] = None


def _effective_mag_system(y_kind: str, mag_system: str) -> str:
    return str(mag_system).strip().lower() if str(y_kind).strip().lower() == "mag" else "ab"


def _context_from_fit_inputs(
    *,
    z: Optional[float],
    distance_modulus: Optional[float],
    filters: Optional[Dict[str, Any]],
    y_kind: Literal["mag", "flux"],
    mag_system: Literal["ab", "vega"],
    extinction: Optional[Dict[str, Any] | ExtinctionSpec],
    require_filters: bool,
) -> _Context:
    """
    Build the internal Context used by fitting.

    Public fitting APIs accept direct scalar inputs instead of exposing
    Context/Distance as required user-facing concepts.
    """
    if require_filters and filters is None:
        raise ValueError(
            "filters is required for multiband fitting."
        )
    y_kind_n, mag_system_n = validate_observation_mode(y_kind, mag_system)
    return _Context(
        distance=_distance_from_public_inputs(
            z=z,
            distance_modulus=distance_modulus,
            require_distance=require_filters,
        ),
        filters=None if filters is None else normalize_filters(
            filters,
            mag_system=_effective_mag_system(y_kind_n, mag_system_n),
        ),
        y_kind=y_kind_n,
        mag_system=mag_system_n,
        extinction=normalize_extinction(extinction),
    )


def _context_from_forward_inputs(
    *,
    z: Optional[float],
    distance_modulus: Optional[float],
    filters: Optional[Dict[str, Any]],
    y_kind: Literal["mag", "flux"],
    mag_system: Literal["ab", "vega"],
    extinction: Optional[Dict[str, Any] | ExtinctionSpec],
    require_filters: bool,
    require_distance: bool,
) -> _Context:
    """
    Build internal forward metadata for public prediction/lightcurve helpers.

    Public forward APIs accept direct scalar inputs instead of requiring
    Context/Distance objects from users.
    """
    if require_filters and filters is None:
        raise ValueError("filters is required for multiband forward calculations.")
    y_kind_n, mag_system_n = validate_observation_mode(y_kind, mag_system)
    return _Context(
        distance=_distance_from_public_inputs(
            z=z,
            distance_modulus=distance_modulus,
            require_distance=require_distance,
        ),
        filters=None if filters is None else normalize_filters(
            filters,
            mag_system=_effective_mag_system(y_kind_n, mag_system_n),
        ),
        y_kind=y_kind_n,
        mag_system=mag_system_n,
        extinction=normalize_extinction(extinction),
    )



# -------------------------
# Light curve containers
# -------------------------

@dataclass(frozen=True)
class BolometricLC:
    t_days: np.ndarray
    Lbol: np.ndarray
    Teff: np.ndarray
    Rph: np.ndarray


@dataclass(frozen=True)
class MultiBandLC:
    t_days: np.ndarray
    bands: List[str]
    y: Dict[str, np.ndarray]                  # band -> mag/flux array


# -------------------------
# Small utilities
# -------------------------

def _as_1d_float(x, name: str) -> np.ndarray:
    arr = np.asarray(x, float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} is empty.")
    return arr


def _check_same_length(**arrays: np.ndarray) -> None:
    lens = {k: int(np.asarray(v).size) for k, v in arrays.items()}
    if len(set(lens.values())) != 1:
        raise ValueError(f"Input arrays must have the same length, got: {lens}")


def _apply_data_filter(data):
    """
    Apply container-level masking when available.

    This makes `mask` a first-class part of the public fitting API. Invalid
    unmasked values are validated later and must not be silently dropped.
    """
    if hasattr(data, "filtered"):
        return data.filtered()
    return data


def _validate_fit_time_and_errors(t_obs: np.ndarray, y_err: np.ndarray) -> None:
    if np.any(~np.isfinite(t_obs)):
        raise ValueError("data.t_days must be finite.")
    if np.any(~np.isfinite(y_err)) or np.any(y_err <= 0.0):
        raise ValueError("data.yerr must be finite and > 0.")


def _validate_multiband_fit_y(y_obs: np.ndarray, *, y_kind: str) -> None:
    kind = str(y_kind).strip().lower()
    if kind not in ("mag", "flux"):
        raise ValueError("y_kind must be 'mag' or 'flux'.")
    if np.any(~np.isfinite(y_obs)):
        raise ValueError(f"data.y must be finite when y_kind='{kind}'.")


def _validate_bolometric_fit_y(y_obs: np.ndarray) -> None:
    if np.any(~np.isfinite(y_obs)) or np.any(y_obs <= 0.0):
        raise ValueError("data.y must be positive and finite for bolometric fitting.")


# -------------------------
# Model registry
# -------------------------

_ENGINE_CACHE = {}

def _get_engine(model: str):
    m = canonical_model_name(model, warn_legacy=False)
    if m in _ENGINE_CACHE:
        return _ENGINE_CACHE[m]

    if m == "nickel":
        from .models.nickel import NickelModel
        eng = NickelModel()
        _ENGINE_CACHE[m] = eng
        return eng

    if m == "magnetar":
        from .models.magnetar import MagnetarModel
        eng = MagnetarModel()
        _ENGINE_CACHE[m] = eng
        return eng

    if m == "magnetar_ni":
        from .models.magnetar_ni import MagNiModel
        eng = MagNiModel()
        _ENGINE_CACHE[m] = eng
        return eng

    if m == "csm":
        from .models.csm import CSMModel
        eng = CSMModel()
        _ENGINE_CACHE[m] = eng
        return eng

    if m in CSM_NI_MODELS:
        from .models.csm_ni import CSMNiModel
        from .models.ia_csm import IaCSMModel
        eng = IaCSMModel() if m == "ia_csm" else CSMNiModel()
        _ENGINE_CACHE[m] = eng
        return eng

    raise ValueError(f"Unknown model='{model}'")


def model_param_names(model: str, *, include_t_shift: bool = False) -> List[str]:
    model = canonical_model_name(model, warn_legacy=True)
    names, _ = build_bounds(model, include_t_shift=include_t_shift)
    return list(names)


def param_template(
    model: str,
    *,
    include_t_shift: bool = False,
    fill_value: Any = None,
) -> Dict[str, Any]:
    model = canonical_model_name(model, warn_legacy=True)
    return {name: fill_value for name in model_param_names(model, include_t_shift=include_t_shift)}


def _model_vector_from_params(
    model: str,
    params: Dict[str, Any],
    *,
    allow_missing_tfloor: bool,
):
    if not isinstance(params, dict):
        raise TypeError("params must be a dict mapping parameter names to values.")

    values = dict(params)
    # Allow direct reuse of res.best_params / res.median_params in forward helpers.
    values.pop("t_shift", None)

    model = canonical_model_name(model, warn_legacy=False)
    defaults = forward_param_defaults(model)
    names = model_param_names(model, include_t_shift=False)
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise KeyError(f"Unknown parameter(s) for model='{model}': {unknown}. Allowed: {names}")

    missing = [
        n for n in names
        if n not in values and n not in defaults and not (allow_missing_tfloor and n == "T_floor")
    ]
    if missing:
        raise KeyError(f"Missing parameter(s) for model='{model}': {missing}. Required: {names}")

    model_vector = []
    for n in names:
        if n == "T_floor" and n not in values and allow_missing_tfloor:
            model_vector.append(_BOL_INTERNAL_T_FLOOR)
        elif n not in values and n in defaults:
            model_vector.append(float(defaults[n]))
        else:
            model_vector.append(float(values[n]))
    return tuple(model_vector)


_NONNEGATIVE_PARAMS = {"E_Th_in", "M_ni", "delta", "s", "t_shift"}
_POSITIVE_PARAMS = {
    "M_csm",
    "M_ej",
    "v_ej",
    "E_sn",
    "n",
    "R_0",
    "R_csm_in",
    "R_csm_out",
    "kappa",
    "kappa_ej",
    "kappa_csm",
    "kappa_gamma",
    "T_floor",
    "P_ms",
    "B14",
}
_UNIT_INTERVAL_PARAMS = {"eps_sh", "eps_fs", "eps_rs", "f_ni", "f_mag"}


def _model_values_from_vector(model: str, model_vector) -> Dict[str, float]:
    names = model_param_names(model, include_t_shift=False)
    values_t = tuple(model_vector)
    if len(values_t) != len(names):
        raise ValueError(
            f"Model parameter vector for model='{model}' must have length {len(names)}."
        )
    return {str(n): float(v) for n, v in zip(names, values_t)}


def _physical_constraint_reason(vals: Dict[str, float]) -> Optional[str]:
    """
    Return a short reason when a parameter set violates model-independent
    physical constraints, otherwise None.
    """
    values = {str(k): float(v) for k, v in dict(vals or {}).items()}

    for name, value in values.items():
        if not np.isfinite(value):
            return f"{name} must be finite."

    for name in sorted(_POSITIVE_PARAMS & set(values)):
        if not (values[name] > 0.0):
            return f"{name} must be > 0."

    for name in sorted(_NONNEGATIVE_PARAMS & set(values)):
        if not (values[name] >= 0.0):
            return f"{name} must be >= 0."

    for name in sorted(_UNIT_INTERVAL_PARAMS & set(values)):
        if not (0.0 <= values[name] <= 1.0):
            return f"{name} must be in [0, 1]."

    if "s" in values and not (values["s"] < 3.0):
        return "s must be < 3."

    if "n" in values:
        if not (values["n"] > 5.0):
            return "n must be > 5."
        if "s" in values and not (values["n"] > values["s"]):
            return "n must be > s."

    if "delta" in values and not (values["delta"] < 3.0):
        return "delta must be < 3."

    if "M_ni" in values and "M_ej" in values:
        if values["M_ni"] > values["M_ej"]:
            return "M_ni must be <= M_ej."

    if "R_csm_in" in values and "R_csm_out" in values:
        if not (values["R_csm_out"] > values["R_csm_in"]):
            return "R_csm_out must be > R_csm_in."
    elif "R_csm_out" in values:
        if not (values["R_csm_out"] > _CSM_INTERNAL_R_CSM_IN):
            return "R_csm_out must be > R_csm_in."

    return None


def _validate_physical_values(vals: Dict[str, float]) -> None:
    reason = _physical_constraint_reason(vals)
    if reason is not None:
        raise ValueError(f"Physical parameter constraints are invalid: {reason}")


def _validate_physical_model_vector(model: str, model_vector) -> None:
    _validate_physical_values(_model_values_from_vector(model, model_vector))


def _resolve_forward_params(
    model: str,
    *,
    params: Optional[Dict[str, Any]],
    allow_missing_tfloor: bool,
):
    if params is not None:
        model_vector = _model_vector_from_params(model, params, allow_missing_tfloor=allow_missing_tfloor)
        _validate_physical_model_vector(model, model_vector)
        return model_vector
    raise ValueError("Provide `params` for forward-model evaluation.")


def _observer_days_to_rest_days(t_days_obs: float, z: float) -> float:
    """
    Public APIs accept observer-frame day scales.
    Internal engines solve in rest-frame / physical time.
    """
    return float(t_days_obs) / (1.0 + float(z))


def _resolve_heating_profile(model: str, heating_profile: Optional[str]) -> Optional[str]:
    if heating_profile is None:
        return None
    if model not in {"magnetar", "magnetar_ni"}:
        raise ValueError(
            "heating_profile is only supported for model='magnetar' or "
            "model='magnetar_ni'."
        )
    profile = str(heating_profile).strip().lower().replace("-", "_")
    if profile == "tophat":
        profile = "top_hat"
    if profile not in {"top_hat", "arnett"}:
        raise ValueError(
            "heating_profile must be either 'top_hat' or 'arnett'."
        )
    return profile


def _solve_state(
    engine,
    model_vector,
    *,
    Nx: int,
    Ny: int,
    t_max_days_obs: float,
    z: float,
    heating_profile: Optional[str] = None,
    **solver_options,
):
    t_max_days_rest = _observer_days_to_rest_days(t_max_days_obs, z)
    kwargs = {"Nx": Nx, "Ny": Ny, "t_max_days": t_max_days_rest}
    if heating_profile is not None:
        kwargs["heating_profile"] = heating_profile
    return engine.calculate_light_curve(model_vector, **kwargs, **solver_options)


def _heating_profile_solve_kwargs(heating_profile: Optional[str]) -> Dict[str, str]:
    """Keep the legacy solver call signature unchanged for the default path."""
    if heating_profile is None:
        return {}
    return {"heating_profile": heating_profile}


def _apply_arnett_fit_contract(
    model: str,
    model_kwargs_pred: Dict[str, Any],
    priors_model: Dict[str, Any],
    fixed_model: Dict[str, float],
) -> Dict[str, float]:
    if model_kwargs_pred.get("heating_profile") != "arnett":
        return fixed_model
    if "f_mag" in priors_model:
        raise ValueError(
            "f_mag does not affect heating_profile='arnett'; remove its prior "
            "or use heating_profile='top_hat'."
        )
    if model == "magnetar":
        if "E_Th_in" in priors_model:
            raise ValueError(
                "heating_profile='arnett' currently requires E_Th_in=0; "
                "remove its prior."
            )
        fixed_model = dict(fixed_model)
        if float(fixed_model.get("E_Th_in", 0.0)) != 0.0:
            raise ValueError(
                "heating_profile='arnett' currently requires E_Th_in=0."
            )
        fixed_model["E_Th_in"] = 0.0
    return fixed_model


def _resolve_solver_kwargs(solver_kwargs: Optional[Dict[str, Any]], model=None) -> Dict[str, Any]:
    opts = dict(solver_kwargs or {})
    allowed = {"Nx", "Ny"}
    if model in CSM_NI_MODELS:
        allowed.update({"ni_injection", "density_profile"})
    unknown = sorted(set(opts) - allowed)
    if unknown:
        raise KeyError(f"Unknown solver_kwargs key(s): {unknown}. Allowed: {sorted(allowed)}")

    out = {
        "Nx": int(opts.get("Nx", 100)),
        "Ny": int(opts.get("Ny", 1000)),
    }
    for name, value in out.items():
        if value <= 0:
            raise ValueError(f"solver_kwargs['{name}'] must be a positive integer.")
    if model in CSM_NI_MODELS:
        mode = opts.get("ni_injection", "moving")
        if mode not in ("moving", "inner"):
            raise ValueError("ni_injection must be 'moving' or 'inner'.")
        out.update(ni_injection=mode, density_profile=csm_ni_density_profile(model, opts.get("density_profile")))
    return out


def _require_positive_finite(name: str, arr: np.ndarray, *, allow_zero=False) -> None:
    values = np.asarray(arr, float)
    if values.size == 0:
        raise _NonPhysicalModelOutput(f"Model produced an empty {name} grid.")
    bad = ~np.isfinite(values) | ((values < 0.0) if allow_zero else (values <= 0.0))
    if np.any(bad):
        first = float(values.reshape(-1)[int(np.where(bad.reshape(-1))[0][0])])
        raise _NonPhysicalModelOutput(
            f"Model produced non-positive or non-finite {name}; first invalid value is {first!r}."
        )


def _validate_solved_state(Lbol, Teff, Rph, *, allow_dark=False) -> None:
    _require_positive_finite("Lbol", Lbol, allow_zero=allow_dark)
    _require_positive_finite("Teff", Teff, allow_zero=allow_dark)
    _require_positive_finite("Rph", Rph)


def _t_grid_days_from_ts(t_s: np.ndarray, z: float) -> np.ndarray:
    # Public forward outputs use observer-frame days.
    return (np.asarray(t_s, float) * (1.0 + z)) / DAY


# -------------------------
# Forward model
# -------------------------

def lightcurve_bol(
    *,
    model: str,
    params: Optional[Dict[str, Any]] = None,
    z: Optional[float] = None,
    t_max_days: float = 150.0,
    heating_profile: Optional[Literal["top_hat", "arnett"]] = None,
    solver_kwargs: Optional[Dict[str, Any]] = None,
) -> BolometricLC:
    """
    Return a bolometric light curve on an observer-frame time grid.

    User-facing time arguments are observer-frame days.
    Internal model evolution is solved in rest-frame time.
    """
    model = canonical_model_name(model, warn_legacy=True)
    heating_profile = _resolve_heating_profile(model, heating_profile)
    ctx = _context_from_forward_inputs(
        z=z,
        distance_modulus=None,
        filters=None,
        y_kind="mag",
        mag_system="ab",
        extinction=None,
        require_filters=False,
        require_distance=False,
    )
    engine = _get_engine(model)
    model_vector = _resolve_forward_params(model, params=params, allow_missing_tfloor=True)
    solver = _resolve_solver_kwargs(solver_kwargs, model)
    z = ctx.distance.get_z()
    t_s, Lbol, Teff, Rph = _solve_state(
        engine,
        model_vector,
        **solver,
        t_max_days_obs=t_max_days,
        z=z,
        **_heating_profile_solve_kwargs(heating_profile),
    )
    _validate_solved_state(Lbol, Teff, Rph, allow_dark=model in CSM_NI_MODELS)
    t_days = _t_grid_days_from_ts(t_s, z=z)
    return BolometricLC(
        t_days=np.asarray(t_days, float),
        Lbol=np.asarray(Lbol, float),
        Teff=np.asarray(Teff, float),
        Rph=np.asarray(Rph, float),
    )


def predict_bol(
    *,
    model: str,
    params: Optional[Dict[str, Any]] = None,
    z: Optional[float] = None,
    t_days: np.ndarray,
    t_max_days: float = 150.0,
    interp_fill: Literal["edge", "nan", "raise"] = "nan",
    heating_profile: Optional[Literal["top_hat", "arnett"]] = None,
    solver_kwargs: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Predict a bolometric observable at observer-frame times `t_days`.

    `t_days` and `t_max_days` are interpreted in observer-frame days.
    Internal model evolution is solved in rest-frame time.
    """
    model = canonical_model_name(model, warn_legacy=True)
    heating_profile = _resolve_heating_profile(model, heating_profile)
    ctx = _context_from_forward_inputs(
        z=z,
        distance_modulus=None,
        filters=None,
        y_kind="mag",
        mag_system="ab",
        extinction=None,
        require_filters=False,
        require_distance=False,
    )
    engine = _get_engine(model)
    model_vector = _resolve_forward_params(model, params=params, allow_missing_tfloor=True)
    solver = _resolve_solver_kwargs(solver_kwargs, model)
    z = ctx.distance.get_z()
    t_s, Lbol, Teff, Rph = _solve_state(
        engine,
        model_vector,
        **solver,
        t_max_days_obs=t_max_days,
        z=z,
        **_heating_profile_solve_kwargs(heating_profile),
    )
    _validate_solved_state(Lbol, Teff, Rph, allow_dark=model in CSM_NI_MODELS)
    t_grid_days = _t_grid_days_from_ts(t_s, z=z)

    # Preserve truly dark epochs in the CSM transport models.
    return interp_fit(
        t_grid_days,
        np.asarray(Lbol, float),
        np.asarray(t_days, float),
        yscale="log10",
        preserve_zero=model in CSM_NI_MODELS,
        fill=interp_fill,
    )


def lightcurve_multiband(
    *,
    model: str,
    params: Optional[Dict[str, Any]] = None,
    z: Optional[float] = None,
    distance_modulus: Optional[float] = None,
    filters: Optional[Dict[str, Any]] = None,
    bands: Sequence[str],
    y_kind: Literal["mag", "flux"] = "mag",
    mag_system: Literal["ab", "vega"] = "ab",
    extinction: Optional[Dict[str, Any] | ExtinctionSpec] = None,
    t_max_days: float = 150.0,
    sed=None,
    heating_profile: Optional[Literal["top_hat", "arnett"]] = None,
    solver_kwargs: Optional[Dict[str, Any]] = None,
) -> MultiBandLC:
    """
    Return a multi-band light curve on an observer-frame time grid.

    User-facing time arguments are observer-frame days.
    Internal model evolution is solved in rest-frame time.
    """
    model = canonical_model_name(model, warn_legacy=True)
    heating_profile = _resolve_heating_profile(model, heating_profile)
    ctx = _context_from_forward_inputs(
        z=z,
        distance_modulus=distance_modulus,
        filters=filters,
        y_kind=y_kind,
        mag_system=mag_system,
        extinction=extinction,
        require_filters=True,
        require_distance=True,
    )
    sed = sed or BlackbodySED()
    bands = [normalize_band_label(b) for b in list(bands)]
    filter_map = validate_filter_map(
        ctx.filters or {},
        used_bands=bands,
        mag_system=_effective_mag_system(ctx.y_kind, ctx.mag_system),
    )
    z = ctx.distance.get_z()
    extinction_spec = validate_extinction_spec(
        ctx.extinction,
        used_bands=bands,
        filter_map=filter_map,
        z=z,
    )

    engine = _get_engine(model)
    model_vector = _resolve_forward_params(model, params=params, allow_missing_tfloor=False)
    solver = _resolve_solver_kwargs(solver_kwargs, model)
    DL_cm = ctx.distance.get_DL_cm()
    t_s, Lbol, Teff, Rph = _solve_state(
        engine,
        model_vector,
        **solver,
        t_max_days_obs=t_max_days,
        z=z,
        **_heating_profile_solve_kwargs(heating_profile),
    )
    _validate_solved_state(Lbol, Teff, Rph, allow_dark=model in CSM_NI_MODELS)
    t_days = _t_grid_days_from_ts(t_s, z=z)
    if model in CSM_NI_MODELS and type(sed) is BlackbodySED:
        sed = replace(sed, allow_zero_flux=True)
    y_grid = evaluate_multiband_observer_output(
        sed=sed,
        filter_map=filter_map,
        bands=bands,
        Teff_K=np.asarray(Teff, float),
        R_cm=np.asarray(Rph, float),
        DL_cm=DL_cm,
        z=z,
        y_kind=ctx.y_kind,
        mag_system=ctx.mag_system,
        extinction=extinction_spec,
    )

    y = {b: np.asarray(y_grid[i], float).copy() for i, b in enumerate(bands)}
    return MultiBandLC(t_days=np.asarray(t_days, float), bands=bands, y=y)


def predict_multiband(
    *,
    model: str,
    params: Optional[Dict[str, Any]] = None,
    z: Optional[float] = None,
    distance_modulus: Optional[float] = None,
    filters: Optional[Dict[str, Any]] = None,
    t_days: np.ndarray,
    band: np.ndarray,
    y_kind: Literal["mag", "flux"] = "mag",
    mag_system: Literal["ab", "vega"] = "ab",
    extinction: Optional[Dict[str, Any] | ExtinctionSpec] = None,
    t_max_days: float = 150.0,
    interp_fill: Literal["edge", "nan", "raise"] = "nan",
    sed=None,
    heating_profile: Optional[Literal["top_hat", "arnett"]] = None,
    solver_kwargs: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Predict multi-band observables at observer-frame times `t_days`.

    `t_days` and `t_max_days` are interpreted in observer-frame days.
    Internal model evolution is solved in rest-frame time.
    """
    model = canonical_model_name(model, warn_legacy=True)
    heating_profile = _resolve_heating_profile(model, heating_profile)
    ctx = _context_from_forward_inputs(
        z=z,
        distance_modulus=distance_modulus,
        filters=filters,
        y_kind=y_kind,
        mag_system=mag_system,
        extinction=extinction,
        require_filters=True,
        require_distance=True,
    )
    sed = sed or BlackbodySED()
    t_days = np.asarray(t_days, float).reshape(-1)

    # Keep band case; only strip whitespace.
    band = np.asarray([normalize_band_label(b) for b in np.asarray(band).reshape(-1)], dtype=object)
    _check_same_length(t_days=t_days, band=band)

    uniq = sorted(set(band.tolist()))
    filter_map = validate_filter_map(
        ctx.filters or {},
        used_bands=uniq,
        mag_system=_effective_mag_system(ctx.y_kind, ctx.mag_system),
    )
    z = ctx.distance.get_z()
    extinction_spec = validate_extinction_spec(
        ctx.extinction,
        used_bands=uniq,
        filter_map=filter_map,
        z=z,
    )

    engine = _get_engine(model)
    model_vector = _resolve_forward_params(model, params=params, allow_missing_tfloor=False)
    solver = _resolve_solver_kwargs(solver_kwargs, model)
    DL_cm = ctx.distance.get_DL_cm()
    t_s, Lbol, Teff, Rph = _solve_state(
        engine,
        model_vector,
        **solver,
        t_max_days_obs=t_max_days,
        z=z,
        **_heating_profile_solve_kwargs(heating_profile),
    )
    _validate_solved_state(Lbol, Teff, Rph, allow_dark=model in CSM_NI_MODELS)
    t_grid_days = _t_grid_days_from_ts(t_s, z=z)
    if model in CSM_NI_MODELS and type(sed) is BlackbodySED:
        sed = replace(sed, allow_zero_flux=True)
    y_grid = evaluate_multiband_observer_output(
        sed=sed,
        filter_map=filter_map,
        bands=uniq,
        Teff_K=np.asarray(Teff, float),
        R_cm=np.asarray(Rph, float),
        DL_cm=DL_cm,
        z=z,
        y_kind=ctx.y_kind,
        mag_system=ctx.mag_system,
        extinction=extinction_spec,
    )
    itp_yscale = "linear" if ctx.y_kind == "mag" else "log10"

    out = np.empty_like(t_days, float)
    for i, b in enumerate(uniq):
        idx = np.where(band == b)[0]
        if idx.size == 0:
            continue
        out[idx] = interp_fit(
            t_grid_days,
            np.asarray(y_grid[i], float),
            t_days[idx],
            yscale=itp_yscale,
            preserve_zero=model in CSM_NI_MODELS,
            fill=interp_fill,
        )
    return out


# -------------------------
# Fitting helpers
# -------------------------

_DEFAULT_FIXED_MODEL_PARAMS = {
    **{m: {"eps_rs": 0.0, "delta": 0.0, "n": 10.0} for m in CSM_NI_MODELS},
    "magnetar": {"f_mag": 0.2},
    "magnetar_ni": {"f_mag": 0.2},
}


def _apply_default_fixed_model_params(
    model: str,
    priors_model: Optional[Dict[str, Any]],
    fixed_model: Optional[Dict[str, float]],
) -> Dict[str, float]:
    fixed_out = dict(fixed_model or {})
    prior_names = set(dict(priors_model or {}).keys())
    for name, value in _DEFAULT_FIXED_MODEL_PARAMS.get(str(model), {}).items():
        if name not in fixed_out and name not in prior_names:
            fixed_out[name] = float(value)
    return fixed_out


def _split_sampling(
    names_all: List[str],
    bounds_all: np.ndarray,
    fixed: Optional[Dict[str, float]],
):
    fixed = dict(fixed or {})
    unknown_fixed = sorted(set(fixed.keys()) - set(names_all))
    if unknown_fixed:
        raise KeyError(
            f"Unknown fixed parameter(s): {unknown_fixed}. Allowed: {names_all}"
        )
    bounds_all = np.asarray(bounds_all, float)

    names_samp: List[str] = []
    bounds_samp: List[List[float]] = []

    for n, (lo, hi) in zip(names_all, bounds_all):
        lo = float(lo)
        hi = float(hi)
        if n in fixed:
            continue
        names_samp.append(n)
        bounds_samp.append([lo, hi])

    return names_samp, np.asarray(bounds_samp, float), fixed


def _assemble_model_params(
    sample_vec: np.ndarray,
    names_samp: List[str],
    fixed: Dict[str, float],
    names_all: List[str],
):
    vals = _param_values_from_sample(sample_vec, names_samp, fixed)
    return _assemble_model_params_from_values(vals, names_all)


def _param_values_from_sample(
    sample_vec: np.ndarray,
    names_samp: List[str],
    fixed: Dict[str, float],
) -> Dict[str, float]:
    vals = {str(k): float(v) for k, v in dict(fixed or {}).items()}
    vals.update({str(k): float(v) for k, v in zip(names_samp, np.asarray(sample_vec, float))})
    return vals


def _physical_constraints_lnprior(vals: Dict[str, float]) -> float:
    """
    Model-independent physical constraints that cannot be expressed as
    independent box priors.
    """
    return -np.inf if _physical_constraint_reason(vals) is not None else 0.0


def _validate_fixed_physical_constraints(fixed: Dict[str, float]) -> None:
    reason = _physical_constraint_reason(fixed)
    if reason is not None:
        raise ValueError(f"Fixed physical constraints are invalid: {reason}")


def _validate_sampling_bounds_physical_constraints(names: Sequence[str], bounds: np.ndarray) -> None:
    b = np.asarray(bounds, float)
    for name, (lo, hi) in zip([str(n) for n in names], b):
        if name in _POSITIVE_PARAMS and lo <= 0.0:
            raise ValueError(f"Prior bounds for '{name}' must be > 0.")
        if name in _NONNEGATIVE_PARAMS and lo < 0.0:
            raise ValueError(f"Prior bounds for '{name}' must be >= 0.")
        if name in _UNIT_INTERVAL_PARAMS and (lo < 0.0 or hi > 1.0):
            raise ValueError(f"Prior bounds for '{name}' must stay within [0, 1].")


def _assemble_model_params_from_values(
    vals: Dict[str, float],
    names_all: List[str],
):
    t_shift = float(vals.get("t_shift", 0.0))

    model_params: Dict[str, float] = {}
    for n in names_all:
        if n == "t_shift":
            continue
        if n not in vals:
            raise KeyError(
                f"Missing parameter '{n}'. "
                f"Either provide it in priors (to sample) or in fixed."
            )
        model_params[str(n)] = float(vals[n])

    return model_params, t_shift


def _apply_log10_priors(
    names: Sequence[str],
    bounds: np.ndarray,
    priors_log10: Optional[Dict[str, Tuple[float, float]]],
):
    """
    Apply log10 prior bounds and return updated bounds + log-prior flags.

    `priors_log10` format:
      {"param": (log10_lo, log10_hi), ...}
    """
    b = np.asarray(bounds, float).copy()
    names_l = [str(n) for n in names]
    idx = {n: i for i, n in enumerate(names_l)}
    log_set = set()

    if not priors_log10:
        return b, log_set

    for k, vv in dict(priors_log10).items():
        if k not in idx:
            raise KeyError(f"Unknown log prior key '{k}'. Allowed: {names_l}")
        if vv is None or len(vv) != 2:
            raise ValueError(f"Invalid log10 bounds for '{k}': {vv!r}")

        lo_log10 = float(vv[0])
        hi_log10 = float(vv[1])
        if not (lo_log10 < hi_log10):
            raise ValueError(
                f"Invalid log10 bounds for '{k}': ({lo_log10}, {hi_log10})"
            )

        lo = 10.0 ** lo_log10
        hi = 10.0 ** hi_log10
        if not (np.isfinite(lo) and np.isfinite(hi) and lo > 0.0 and hi > 0.0):
            raise ValueError(
                f"log10 bounds for '{k}' lead to invalid linear bounds: ({lo}, {hi})"
            )

        b[idx[k], 0] = lo
        b[idx[k], 1] = hi
        log_set.add(k)

    return b, log_set


def _validate_prior_bounds_pair(name: str, lo: float, hi: float) -> Tuple[float, float]:
    lo = float(lo)
    hi = float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"Invalid bounds for '{name}': ({lo}, {hi}); require finite lo < hi.")
    return lo, hi


def _split_prior_specs(
    priors: Optional[Dict[str, Any]],
):
    """
    Parse mixed prior specs into linear bounds and log10 bounds.

    Supported `priors` formats per parameter:
      - (lo, hi)                      -> linear uniform bounds
      - ("log10", lo_log10, hi_log10) -> log10 bounds, log-uniform prior
      - {"bounds": (lo, hi), "scale": "linear" | "log10"}
    """
    if not priors:
        return {}, {}

    pri_lin: Dict[str, Tuple[float, float]] = {}
    pri_log10: Dict[str, Tuple[float, float]] = {}

    for k, spec in dict(priors).items():
        if isinstance(spec, dict):
            if "bounds" not in spec:
                raise ValueError(
                    f"Prior spec for '{k}' must contain key 'bounds' when using dict format."
                )
            b = spec["bounds"]
            if b is None or len(b) != 2:
                raise ValueError(f"Invalid bounds for '{k}': {b!r}")
            lo, hi = _validate_prior_bounds_pair(k, b[0], b[1])

            scale = str(spec.get("scale", "linear")).strip().lower()
            if scale in ("linear", "lin"):
                pri_lin[k] = (lo, hi)
            elif scale in ("log10", "log"):
                pri_log10[k] = (lo, hi)
            else:
                raise ValueError(
                    f"Unknown prior scale '{scale}' for '{k}'. Use 'linear' or 'log10'."
                )
            continue

        if isinstance(spec, (tuple, list)):
            if len(spec) == 2 and not isinstance(spec[0], str):
                lo, hi = _validate_prior_bounds_pair(k, spec[0], spec[1])
                pri_lin[k] = (lo, hi)
                continue

            if len(spec) == 3 and isinstance(spec[0], str):
                mode = str(spec[0]).strip().lower()
                lo, hi = _validate_prior_bounds_pair(k, spec[1], spec[2])
                if mode in ("log10", "log"):
                    pri_log10[k] = (lo, hi)
                elif mode in ("linear", "lin"):
                    pri_lin[k] = (lo, hi)
                else:
                    raise ValueError(
                        f"Unknown prior mode '{mode}' for '{k}'. Use 'linear' or 'log10'."
                    )
                continue

        raise ValueError(
            f"Invalid prior spec for '{k}': {spec!r}. "
            "Use (lo, hi), ('log10', lo, hi), or {'bounds': (lo, hi), 'scale': 'linear|log10'}."
        )

    return pri_lin, pri_log10


def _log10_bounds_to_linear(name: str, bounds_log10: Tuple[float, float]) -> Tuple[float, float]:
    lo_log10 = float(bounds_log10[0])
    hi_log10 = float(bounds_log10[1])
    lo = 10.0 ** lo_log10
    hi = 10.0 ** hi_log10
    if not (np.isfinite(lo) and np.isfinite(hi) and lo > 0.0 and hi > 0.0):
        raise ValueError(
            f"log10 bounds for '{name}' lead to invalid linear bounds: ({lo}, {hi})"
        )
    return float(lo), float(hi)


def _validate_likelihood_nuisance_value(
    value: float,
    spec: Dict[str, Any],
    *,
    label: str,
) -> float:
    out = float(value)
    minimum = spec.get("minimum")
    if not np.isfinite(out):
        raise ValueError(f"{label} must be finite.")
    if minimum is not None and out < float(minimum):
        raise ValueError(f"{label} must be >= {float(minimum):g}.")
    return out


def _validate_likelihood_nuisance_bounds(
    name: str,
    bounds: Tuple[float, float],
    spec: Dict[str, Any],
) -> Tuple[float, float]:
    lo = float(bounds[0])
    hi = float(bounds[1])
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"Prior bounds for '{name}' must satisfy finite lo < hi.")
    minimum = spec.get("minimum")
    if minimum is not None and lo < float(minimum):
        raise ValueError(f"Prior bounds for '{name}' must satisfy lo >= {float(minimum):g}.")
    return lo, hi


def _split_likelihood_nuisance_fit_inputs(
    priors: Optional[Dict[str, Any]],
    fixed: Optional[Dict[str, float]],
):
    """
    Separate likelihood-only nuisance parameters from model parameters.

    Nuisance parameters are sampled/fixed through the fit API but are never
    part of the forward-model parameter vector.
    """
    priors_model = dict(priors or {})
    fixed_model = dict(fixed or {})
    nuisance_cfgs: Dict[str, Dict[str, Any]] = {}

    for name, spec in LIKELIHOOD_NUISANCE_PARAM_SPECS.items():
        prior_spec = priors_model.pop(name, None)
        fixed_present = name in fixed_model
        fixed_value = None
        if fixed_present:
            fixed_value = _validate_likelihood_nuisance_value(
                fixed_model.pop(name),
                spec,
                label=f"fixed['{name}']",
            )

        cfg: Dict[str, Any] = dict(
            enabled=prior_spec is not None or fixed_present,
            sampled=False,
            fixed=fixed_present,
            value=fixed_value,
            bounds=None,
            log_flag=False,
            units=spec.get("units"),
            likelihood=spec.get("likelihood", "gaussian"),
        )

        if prior_spec is not None:
            nuisance_lin, nuisance_log10 = _split_prior_specs({name: prior_spec})
            if name in nuisance_log10:
                bounds = _log10_bounds_to_linear(name, nuisance_log10[name])
                cfg["log_flag"] = True
            else:
                bounds = nuisance_lin[name]

            bounds = _validate_likelihood_nuisance_bounds(name, bounds, spec)
            cfg["bounds"] = bounds

            if fixed_present:
                lo, hi = bounds
                if not (lo <= float(fixed_value) <= hi):
                    raise ValueError(
                        f"fixed['{name}']={fixed_value} out of bounds ({lo}, {hi})"
                    )
            else:
                cfg["sampled"] = True

        nuisance_cfgs[name] = cfg

    return priors_model, fixed_model, nuisance_cfgs


def _add_fixed_likelihood_nuisance(
    fixed: Dict[str, float],
    nuisance_cfgs: Dict[str, Dict[str, Any]],
) -> Dict[str, float]:
    out = dict(fixed or {})
    for name, cfg in nuisance_cfgs.items():
        if bool(cfg.get("fixed", False)):
            out[name] = float(cfg["value"])
    return out


def _likelihood_nuisance_meta(
    nuisance_cfgs: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    return {
        name: dict(
            enabled=bool(cfg["enabled"]),
            sampled=bool(cfg["sampled"]),
            fixed=bool(cfg["fixed"]),
            value=cfg["value"],
            bounds=cfg["bounds"],
            scale="log10" if cfg["log_flag"] else "linear",
            units=cfg.get("units"),
        )
        for name, cfg in nuisance_cfgs.items()
    }


def _append_likelihood_nuisance_sampling(
    names_samp: List[str],
    bounds_samp: np.ndarray,
    log_flags_samp: List[bool],
    nuisance_cfgs: Dict[str, Dict[str, Any]],
):
    out_names = list(names_samp)
    out_log_flags = list(log_flags_samp)

    bounds_arr = np.asarray(bounds_samp, float)
    if bounds_arr.size == 0:
        bounds_arr = np.empty((0, 2), dtype=float)

    for name, cfg in nuisance_cfgs.items():
        if not bool(cfg.get("sampled", False)):
            continue
        bounds_arr = np.vstack(
            [bounds_arr, np.asarray(cfg["bounds"], float).reshape(1, 2)]
        )
        out_names.append(name)
        out_log_flags.append(bool(cfg.get("log_flag", False)))

    return out_names, bounds_arr, out_log_flags


def _likelihood_nuisance_values(
    vals: Dict[str, float],
    nuisance_cfgs: Dict[str, Dict[str, Any]],
) -> Dict[str, float]:
    return {
        name: float(vals[name])
        for name, cfg in nuisance_cfgs.items()
        if bool(cfg.get("enabled", False)) and name in vals
    }


def _fit_likelihood_name(nuisance_cfgs: Dict[str, Dict[str, Any]]) -> str:
    active = [
        str(cfg.get("likelihood", "gaussian"))
        for cfg in nuisance_cfgs.values()
        if bool(cfg.get("enabled", False))
    ]
    if not active:
        return "gaussian"
    unique = sorted(set(active))
    return unique[0] if len(unique) == 1 else "gaussian_with_nuisance"


@dataclass(frozen=True)
class _MultibandPredictor:
    model: str
    z: Optional[float]
    distance_modulus: Optional[float]
    filters: Dict[str, FilterProfile]
    band: np.ndarray
    y_kind: str
    mag_system: str
    extinction_spec: Optional[ExtinctionSpec]
    sed: Any
    interp_fill_fit: str
    model_kwargs_pred: Dict[str, Any]

    def __call__(self, model_params: Dict[str, float], t_eval: np.ndarray) -> np.ndarray:
        return predict_multiband(
            model=self.model,
            params=model_params,
            z=self.z,
            distance_modulus=self.distance_modulus,
            filters=self.filters,
            t_days=t_eval,
            band=self.band,
            y_kind=self.y_kind,
            mag_system=self.mag_system,
            extinction=self.extinction_spec,
            sed=self.sed,
            interp_fill=self.interp_fill_fit,
            **self.model_kwargs_pred,
        )


@dataclass(frozen=True)
class _BolometricPredictor:
    model: str
    z: float
    interp_fill_fit: str
    model_kwargs_pred: Dict[str, Any]

    def __call__(self, model_params: Dict[str, float], t_eval: np.ndarray) -> np.ndarray:
        return predict_bol(
            model=self.model,
            params=model_params,
            z=self.z,
            t_days=t_eval,
            interp_fill=self.interp_fill_fit,
            **self.model_kwargs_pred,
        )


@dataclass(frozen=True)
class _FitLnProb:
    prior: MixedBoundsPrior
    names_samp: List[str]
    fixed: Dict[str, float]
    names_all: List[str]
    t_obs: np.ndarray
    y_obs: np.ndarray
    y_err: np.ndarray
    predictor: Callable[[Dict[str, float], np.ndarray], np.ndarray]
    likelihood_y_kind: str
    nuisance_cfgs: Dict[str, Dict[str, Any]]
    model: str = ""

    def __call__(self, sample_vec: np.ndarray) -> float:
        lp = self.prior.lnprior(sample_vec)
        if not np.isfinite(lp):
            return -np.inf

        vals = _param_values_from_sample(sample_vec, self.names_samp, self.fixed)
        lp_phys = _physical_constraints_lnprior(vals)
        if not np.isfinite(lp_phys):
            return -np.inf
        if self.model in CSM_NI_MODELS and vals["M_ni"] > vals["M_ej"] * vals["f_ni"]:
            return -np.inf

        model_params, t_shift = _assemble_model_params_from_values(vals, self.names_all)
        # Shift model time axis by t_shift and compare on observed t_obs.
        # Legacy convention:
        # y_model_shifted(t_obs) = y_model_raw(t_obs + t_shift)
        t_eval = self.t_obs + t_shift

        try:
            y_mod = self.predictor(model_params, t_eval)
        except (_NonPhysicalModelOutput, NonPhysicalModelError):
            return -np.inf

        if np.any(~np.isfinite(y_mod)):
            return -np.inf

        return lp + lp_phys + gaussian_lnlike_with_nuisance(
            y_kind=self.likelihood_y_kind,
            y_obs=self.y_obs,
            y_model=y_mod,
            y_err=self.y_err,
            nuisance_params=_likelihood_nuisance_values(vals, self.nuisance_cfgs),
        )


def _run_sampler(
    *,
    sampler: str,
    lnprob,
    prior,
    sampler_kwargs: Dict[str, Any],
):
    """
    Dispatch sampler backend and return (samples, logp, meta, sampler_name).
    """
    key = str(sampler).lower().strip()
    kw = dict(sampler_kwargs or {})

    if key == "emcee":
        ndim = len(prior.param_names)
        nwalkers = int(kw.pop("nwalkers", max(32, 4 * max(ndim, 1))))
        nsteps = int(kw.pop("nsteps", 2000))
        burnin = int(kw.pop("burnin", nsteps // 2))
        thin = int(kw.pop("thin", 1))
        seed = kw.pop("seed", None)
        init = kw.pop("init", "prior")
        pool = kw.pop("pool", None)
        progress = bool(kw.pop("progress", True))

        samples, logp, meta = run_emcee(
            lnprob=lnprob,
            prior=prior,
            nwalkers=nwalkers,
            nsteps=nsteps,
            burnin=burnin,
            thin=thin,
            seed=seed,
            init=init,
            pool=pool,
            progress=progress,
            **kw,
        )
        return samples, logp, meta, "emcee"

    if key == "zeus":
        ndim = len(prior.param_names)
        nwalkers = int(kw.pop("nwalkers", max(32, 4 * max(ndim, 1))))
        nsteps = int(kw.pop("nsteps", 2000))
        burnin = int(kw.pop("burnin", nsteps // 2))
        thin = int(kw.pop("thin", 1))
        seed = kw.pop("seed", None)
        init = kw.pop("init", "prior")
        pool = kw.pop("pool", None)
        progress = bool(kw.pop("progress", True))

        samples, logp, meta = run_zeus(
            lnprob=lnprob,
            prior=prior,
            nwalkers=nwalkers,
            nsteps=nsteps,
            burnin=burnin,
            thin=thin,
            seed=seed,
            init=init,
            pool=pool,
            progress=progress,
            **kw,
        )
        return samples, logp, meta, "zeus"

    if key == "dynesty":
        nlive = int(kw.pop("nlive", 200))
        sample = kw.pop("sample", "rwalk")
        bound = kw.pop("bound", "multi")
        dlogz = float(kw.pop("dlogz", 0.1))
        maxiter = kw.pop("maxiter", None)
        maxcall = kw.pop("maxcall", None)
        seed = kw.pop("seed", None)
        progress = bool(kw.pop("progress", True))
        nsamples = kw.pop("nsamples", None)
        add_live = bool(kw.pop("add_live", True))
        pool = kw.pop("pool", None)
        queue_size = kw.pop("queue_size", None)

        samples, logp, meta = run_dynesty(
            lnprob=lnprob,
            prior=prior,
            nlive=nlive,
            sample=sample,
            bound=bound,
            dlogz=dlogz,
            maxiter=maxiter,
            maxcall=maxcall,
            seed=seed,
            progress=progress,
            nsamples=nsamples,
            add_live=add_live,
            pool=pool,
            queue_size=queue_size,
            **kw,
        )
        return samples, logp, meta, "dynesty"

    raise ValueError(
        f"Unknown sampler='{sampler}'. Supported samplers: 'emcee', 'zeus', 'dynesty'."
    )


# -------------------------
# Fit-time interpolation policy
# -------------------------

def _split_fit_model_kwargs(model_kwargs: Optional[Dict[str, Any]], model=None):
    """
    Extract prediction kwargs and interpolation fill policy used by fit lnprob.

    For fitting, edge-clamped extrapolation is disallowed because it evaluates
    points outside model time range using boundary values.
    """
    mk = dict(model_kwargs or {})
    fill = str(mk.pop("interp_fill", "nan")).strip().lower()

    if fill not in ("edge", "nan", "raise"):
        raise ValueError(
            "model_kwargs['interp_fill'] must be one of: 'edge', 'nan', 'raise'."
        )
    if fill == "edge":
        raise ValueError(
            "model_kwargs['interp_fill']='edge' is not allowed in fitting. "
            "Use 'nan' or 'raise' to avoid out-of-range edge extrapolation."
        )

    solver_kwargs = dict(mk.pop("solver_kwargs", {}) or {})
    for key in ("Nx", "Ny"):
        if key in mk:
            solver_kwargs[key] = mk.pop(key)
    if solver_kwargs:
        mk["solver_kwargs"] = _resolve_solver_kwargs(solver_kwargs, model)

    return mk, fill


def _t_shift_upper_for_fit(names_all: Sequence[str], bounds_all: np.ndarray, fixed: Dict[str, float]) -> float:
    if "t_shift" in fixed:
        return float(fixed["t_shift"])
    names = [str(n) for n in names_all]
    if "t_shift" not in names:
        return 0.0
    idx = names.index("t_shift")
    return float(np.asarray(bounds_all, float)[idx, 1])


def _resolve_fit_t_max_days(
    model_kwargs: Dict[str, Any],
    *,
    t_obs: np.ndarray,
    names_all: Sequence[str],
    bounds_all: np.ndarray,
    fixed: Dict[str, float],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Ensure fit-time model grids cover all possible t_obs + t_shift values.

    Explicit user values are accepted when they cover the allowed time range.
    Automatic values add a small padding for interpolation/plot reuse.
    """
    mk = dict(model_kwargs or {})
    t_max_obs = float(np.nanmax(np.asarray(t_obs, float)))
    t_shift_upper = max(0.0, _t_shift_upper_for_fit(names_all, bounds_all, fixed))
    required = max(0.0, t_max_obs + t_shift_upper)

    if "t_max_days" in mk:
        try:
            user_t_max = float(mk["t_max_days"])
        except Exception as exc:
            raise ValueError("model_kwargs['t_max_days'] must be a positive finite number.") from exc
        if not np.isfinite(user_t_max) or user_t_max <= 0.0:
            raise ValueError("model_kwargs['t_max_days'] must be a positive finite number.")
        if user_t_max + 1e-12 < required:
            raise ValueError(
                "model_kwargs['t_max_days'] is too small for data.t_days and the allowed t_shift range. "
                f"Need at least {required:.6g} observer-frame days, got {user_t_max:.6g}."
            )
        mk["t_max_days"] = user_t_max
        return mk, dict(
            t_max_days=user_t_max,
            t_max_days_auto=False,
            t_max_days_required=required,
            t_shift_upper=t_shift_upper,
        )

    auto_t_max = max(_FIT_T_MAX_DAYS_DEFAULT, required + _FIT_T_MAX_DAYS_PADDING)
    mk["t_max_days"] = float(auto_t_max)
    return mk, dict(
        t_max_days=float(auto_t_max),
        t_max_days_auto=True,
        t_max_days_required=required,
        t_shift_upper=t_shift_upper,
        t_max_days_padding=_FIT_T_MAX_DAYS_PADDING,
    )


def fit_multiband(
    *,
    data: MultiBandData,
    model: str,
    z: Optional[float] = None,
    distance_modulus: Optional[float] = None,
    filters: Optional[Dict[str, Any]] = None,
    y_kind: Literal["mag", "flux"] = "mag",
    mag_system: Literal["ab", "vega"] = "ab",
    extinction: Optional[Dict[str, Any] | ExtinctionSpec] = None,
    priors: Optional[Dict[str, Any]] = None,
    fixed: Optional[Dict[str, float]] = None,
    sampler: str = "emcee",
    sed=None,
    sampler_kwargs: Optional[Dict[str, Any]] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> FitResult:
    model = canonical_model_name(model, warn_legacy=True)
    ctx = _context_from_fit_inputs(
        z=z,
        distance_modulus=distance_modulus,
        filters=filters,
        y_kind=y_kind,
        mag_system=mag_system,
        extinction=extinction,
        require_filters=True,
    )
    sampler_kwargs = dict(sampler_kwargs or {})
    model_kwargs = dict(model_kwargs or {})
    if sed is None:
        sed = BlackbodySED()
    model_kwargs_pred, interp_fill_fit = _split_fit_model_kwargs(model_kwargs, model)
    if "heating_profile" in model_kwargs_pred:
        model_kwargs_pred["heating_profile"] = _resolve_heating_profile(
            model, model_kwargs_pred["heating_profile"]
        )
    data = _apply_data_filter(data)

    # ---- data ----
    t_obs = _as_1d_float(data.t_days, "data.t_days")
    y_obs = _as_1d_float(data.y, "data.y")
    y_err = _as_1d_float(data.yerr, "data.yerr")

    # Keep band case; only strip whitespace.
    band = np.asarray([normalize_band_label(b) for b in np.asarray(data.band).reshape(-1)], dtype=object)

    _check_same_length(t_days=t_obs, band=band, y=y_obs, yerr=y_err)

    _validate_fit_time_and_errors(t_obs, y_err)
    _validate_multiband_fit_y(y_obs, y_kind=ctx.y_kind)

    # ---- bounds/prior ----
    priors_model, fixed_model, nuisance_cfgs = _split_likelihood_nuisance_fit_inputs(
        priors,
        fixed,
    )
    fixed_model = _apply_arnett_fit_contract(
        model, model_kwargs_pred, priors_model, fixed_model
    )
    fixed_model = _apply_default_fixed_model_params(model, priors_model, fixed_model)
    priors_lin, priors_log10 = _split_prior_specs(priors_model)
    names_all, bounds_all = build_bounds(model, priors=priors_lin, include_t_shift=True)
    bounds_all, log_set_all = _apply_log10_priors(names_all, bounds_all, priors_log10)
    _validate_sampling_bounds_physical_constraints(names_all, bounds_all)
    names_samp, bounds_samp, fixed = _split_sampling(names_all, bounds_all, fixed=fixed_model)
    _validate_fixed_physical_constraints(fixed)
    model_kwargs_pred, tmax_meta = _resolve_fit_t_max_days(
        model_kwargs_pred,
        t_obs=t_obs,
        names_all=names_all,
        bounds_all=bounds_all,
        fixed=fixed,
    )
    log_flags_samp = [n in log_set_all for n in names_samp]
    names_samp, bounds_samp, log_flags_samp = _append_likelihood_nuisance_sampling(
        names_samp,
        bounds_samp,
        log_flags_samp,
        nuisance_cfgs,
    )
    fixed = _add_fixed_likelihood_nuisance(fixed, nuisance_cfgs)
    prior = MixedBoundsPrior(bounds=bounds_samp, param_names=names_samp, log_flags=log_flags_samp)

    # ---- band check (case-sensitive) ----
    if ctx.filters is None:
        raise ValueError("ctx.filters is required for multiband. For bolometric you can omit it.")
    uniq_b = sorted(set(band.tolist()))
    filters = validate_filter_map(
        ctx.filters,
        used_bands=uniq_b,
        mag_system=_effective_mag_system(ctx.y_kind, ctx.mag_system),
    )
    extinction_spec = validate_extinction_spec(
        ctx.extinction,
        used_bands=uniq_b,
        filter_map=filters,
        z=ctx.distance.get_z(),
    )

    distance_modulus_fit = (
        None
        if ctx.distance.DL_cm is None
        else _distance_modulus_from_cm(float(ctx.distance.DL_cm))
    )
    predictor = _MultibandPredictor(
        model=model,
        z=ctx.distance.z,
        distance_modulus=distance_modulus_fit,
        filters=filters,
        band=band,
        y_kind=ctx.y_kind,
        mag_system=ctx.mag_system,
        extinction_spec=extinction_spec,
        sed=sed,
        interp_fill_fit=interp_fill_fit,
        model_kwargs_pred=model_kwargs_pred,
    )
    lnprob = _FitLnProb(
        prior=prior,
        names_samp=names_samp,
        fixed=fixed,
        names_all=names_all,
        t_obs=t_obs,
        y_obs=y_obs,
        y_err=y_err,
        predictor=predictor,
        likelihood_y_kind=ctx.y_kind,
        nuisance_cfgs=nuisance_cfgs,
        model=model,
    )

    samples, logp, meta, sampler_used = _run_sampler(
        sampler=sampler,
        lnprob=lnprob,
        prior=prior,
        sampler_kwargs=sampler_kwargs,
    )

    sed_config = sed_to_dict(sed)
    meta.update(
        dict(
            model=model,
            y_kind=ctx.y_kind,
            mag_system=ctx.mag_system,
            names_all=names_all,
            bounds_all=np.asarray(bounds_all, float),
            bounds_samp=np.asarray(bounds_samp, float),
            priors_input=dict(priors or {}),
            priors_linear=dict(priors_lin or {}),
            priors_log10=dict(priors_log10 or {}),
            nuisance_priors=_likelihood_nuisance_meta(nuisance_cfgs),
            log_prior_names=sorted(
                [n for n, log_flag in zip(names_samp, log_flags_samp) if log_flag]
            ),
            likelihood=_fit_likelihood_name(nuisance_cfgs),
            sed=sed_config["name"],
            sed_config=sed_config,
            interp_fill_fit=interp_fill_fit,
            model_kwargs=model_kwargs_pred,
            t_max_days_policy=tmax_meta,
        )
    )

    return FitResult(
        model=model,
        ctx=ctx,
        sampler=sampler_used,
        param_names=names_samp,
        fixed=fixed,
        all_param_names=names_all,
        samples=samples,
        log_prob=logp,
        meta=meta,
    )


def fit_bol(
    *,
    data: BolometricData,
    model: str,
    z: Optional[float] = None,
    priors: Optional[Dict[str, Any]] = None,
    fixed: Optional[Dict[str, float]] = None,
    sampler: str = "emcee",
    sampler_kwargs: Optional[Dict[str, Any]] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> FitResult:
    model = canonical_model_name(model, warn_legacy=True)
    if priors and "T_floor" in priors:
        raise ValueError(
            f"`T_floor` is not a bolometric fit parameter in `fit_bol()`. "
            f"TransFit keeps an internal temperature floor of {_BOL_INTERNAL_T_FLOOR:.0f} K only for numerical stability."
        )
    if fixed and "T_floor" in fixed:
        raise ValueError(
            f"`T_floor` is not a bolometric fit parameter in `fit_bol()`. "
            f"TransFit keeps an internal temperature floor of {_BOL_INTERNAL_T_FLOOR:.0f} K only for numerical stability."
        )

    ctx = _context_from_fit_inputs(
        z=z,
        distance_modulus=None,
        filters=None,
        y_kind="mag",
        mag_system="ab",
        extinction=None,
        require_filters=False,
    )
    sampler_kwargs = dict(sampler_kwargs or {})
    model_kwargs = dict(model_kwargs or {})
    model_kwargs_pred, interp_fill_fit = _split_fit_model_kwargs(model_kwargs, model)
    if "heating_profile" in model_kwargs_pred:
        model_kwargs_pred["heating_profile"] = _resolve_heating_profile(
            model, model_kwargs_pred["heating_profile"]
        )
    data = _apply_data_filter(data)

    t_obs = _as_1d_float(data.t_days, "data.t_days")
    y_obs = _as_1d_float(data.y, "data.y")
    y_err = _as_1d_float(data.yerr, "data.yerr")
    _check_same_length(t_days=t_obs, y=y_obs, yerr=y_err)

    _validate_fit_time_and_errors(t_obs, y_err)
    _validate_bolometric_fit_y(y_obs)

    priors_model, fixed_model, nuisance_cfgs = _split_likelihood_nuisance_fit_inputs(
        priors,
        fixed,
    )
    fixed_model = _apply_arnett_fit_contract(
        model, model_kwargs_pred, priors_model, fixed_model
    )
    fixed_model = _apply_default_fixed_model_params(model, priors_model, fixed_model)
    priors_lin, priors_log10 = _split_prior_specs(priors_model)
    names_all, bounds_all = build_bounds(model, priors=priors_lin, include_t_shift=True)
    bounds_all, log_set_all = _apply_log10_priors(names_all, bounds_all, priors_log10)
    # For bolometric fitting, T_floor stays internal and is not part of the fit state.
    if "T_floor" in names_all:
        i_tf = names_all.index("T_floor")
        names_all = [n for n in names_all if n != "T_floor"]
        bounds_all = np.asarray(bounds_all, float)
        bounds_all = np.delete(bounds_all, i_tf, axis=0)
        if "T_floor" in log_set_all:
            log_set_all.remove("T_floor")
    _validate_sampling_bounds_physical_constraints(names_all, bounds_all)

    names_samp, bounds_samp, fixed = _split_sampling(names_all, bounds_all, fixed=fixed_model)
    _validate_fixed_physical_constraints(fixed)
    model_kwargs_pred, tmax_meta = _resolve_fit_t_max_days(
        model_kwargs_pred,
        t_obs=t_obs,
        names_all=names_all,
        bounds_all=bounds_all,
        fixed=fixed,
    )
    log_flags_samp = [n in log_set_all for n in names_samp]
    names_samp, bounds_samp, log_flags_samp = _append_likelihood_nuisance_sampling(
        names_samp,
        bounds_samp,
        log_flags_samp,
        nuisance_cfgs,
    )
    fixed = _add_fixed_likelihood_nuisance(fixed, nuisance_cfgs)
    prior = MixedBoundsPrior(bounds=bounds_samp, param_names=names_samp, log_flags=log_flags_samp)

    predictor = _BolometricPredictor(
        model=model,
        z=ctx.distance.get_z(),
        interp_fill_fit=interp_fill_fit,
        model_kwargs_pred=model_kwargs_pred,
    )
    lnprob = _FitLnProb(
        prior=prior,
        names_samp=names_samp,
        fixed=fixed,
        names_all=names_all,
        t_obs=t_obs,
        y_obs=y_obs,
        y_err=y_err,
        predictor=predictor,
        likelihood_y_kind="flux",
        nuisance_cfgs=nuisance_cfgs,
        model=model,
    )

    samples, logp, meta, sampler_used = _run_sampler(
        sampler=sampler,
        lnprob=lnprob,
        prior=prior,
        sampler_kwargs=sampler_kwargs,
    )

    meta.update(
        dict(
            model=model,
            y_kind="bol",
            names_all=names_all,
            bounds_all=np.asarray(bounds_all, float),
            bounds_samp=np.asarray(bounds_samp, float),
            priors_input=dict(priors or {}),
            priors_linear=dict(priors_lin or {}),
            priors_log10=dict(priors_log10 or {}),
            nuisance_priors=_likelihood_nuisance_meta(nuisance_cfgs),
            log_prior_names=sorted(
                [n for n, log_flag in zip(names_samp, log_flags_samp) if log_flag]
            ),
            likelihood=_fit_likelihood_name(nuisance_cfgs),
            interp_fill_fit=interp_fill_fit,
            model_kwargs=model_kwargs_pred,
            t_max_days_policy=tmax_meta,
            internal_t_floor=_BOL_INTERNAL_T_FLOOR,
        )
    )

    return FitResult(
        model=model,
        ctx=ctx,
        sampler=sampler_used,
        param_names=names_samp,
        fixed=fixed,
        all_param_names=names_all,
        samples=samples,
        log_prob=logp,
        meta=meta,
    )


__all__ = [
    "BolometricLC", "MultiBandLC",
    "BolometricData", "MultiBandData",
    "model_param_names", "param_template",
    "lightcurve_bol", "predict_bol",
    "lightcurve_multiband", "predict_multiband",
    "fit_bol", "fit_multiband",
]
