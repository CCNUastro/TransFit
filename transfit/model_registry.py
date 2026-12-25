from __future__ import annotations

CANONICAL_NICKEL = "nickel"
CANONICAL_MAGNETAR = "magnetar"
CANONICAL_MAGNETAR_NI = "magnetar_ni"
CANONICAL_CSM = "csm"
CANONICAL_CSM_NI = "csm+ni"
CANONICAL_IA_CSM = "ia_csm"
CSM_NI_MODELS = {CANONICAL_CSM_NI, CANONICAL_IA_CSM}
MASS_COORDINATE_NI_MODELS = {CANONICAL_NICKEL, CANONICAL_MAGNETAR_NI, *CSM_NI_MODELS}

NICKEL_ALIASES = {"ni", "nickel"}

MAGNETAR_ALIASES = {"magnetar", "mag", "mg"}

MAGNETAR_NI_ALIASES = {"magni", "mag_ni", "mag-ni", "mag+ni", "magnetar+ni", "magnetar_ni", "magnetar-ni"}

CSM_ALIASES = {"csm", "interaction", "csm_interaction", "csm-interaction"}
CSM_NI_ALIASES = {
    "csm+ni", "csm_ni", "csm-ni", "nickel_csm_staged", "nickel-csm-staged", "ni_csm_staged"
}
IA_CSM_ALIASES = {"ia_csm", "ia-csm"}


def canonical_model_name(model: str, *, warn_legacy: bool = False) -> str:
    m = str(model).strip().lower()

    if m in NICKEL_ALIASES:
        return CANONICAL_NICKEL

    if m in MAGNETAR_ALIASES:
        return CANONICAL_MAGNETAR

    if m in MAGNETAR_NI_ALIASES:
        return CANONICAL_MAGNETAR_NI

    if m in CSM_ALIASES:
        return CANONICAL_CSM

    if m in CSM_NI_ALIASES:
        return CANONICAL_CSM_NI

    if m in IA_CSM_ALIASES:
        return CANONICAL_IA_CSM

    raise ValueError(f"Unknown model='{model}'")


def forward_param_defaults(model: str) -> dict[str, float]:
    m = canonical_model_name(model, warn_legacy=False)
    if m == CANONICAL_NICKEL:
        return {
            "E_Th_in": 0.0,
            "R_0": 10.0,
            "T_floor": 4500.0,
            "delta": 0.0,
            "n": 10.0,
        }
    if m == CANONICAL_MAGNETAR:
        return {"E_Th_in": 0.0, "R_0": 1.0, "f_mag": 0.8}
    if m == CANONICAL_MAGNETAR_NI:
        return {"f_mag": 0.8}
    if m == CANONICAL_CSM:
        return {"s": 2.0, "n": 10.0, "delta": 0.0, "T_floor": 5000.0}
    if m in CSM_NI_MODELS:
        return {"s": 2.0, "eps_rs": 0.0, "T_floor": 5000.0, "n": 10.0, "delta": 0.0}
    return {}


def normalize_density_profile(value, *, allow_e_alias: bool = False) -> str:
    profile = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    profile = {
        "bpl": "broken_power_law",
        "exp": "exponential",
        "ia": "exponential",
    }.get(profile, profile)
    if allow_e_alias and profile == "e":
        profile = "exponential"
    if profile not in {"uniform", "broken_power_law", "exponential"}:
        raise ValueError(
            "solver_kwargs['density_profile'] must be one of "
            "'uniform', 'bpl'/'broken_power_law', or 'exp'/'exponential'/'ia'."
        )
    return profile


def csm_ni_density_profile(model: str, value=None) -> str:
    """Resolve a common density for the CSM+Ni ejecta and shock."""
    ia = model == CANONICAL_IA_CSM
    if value is None:
        return "exponential" if ia else "broken_power_law"

    profile = normalize_density_profile(value, allow_e_alias=True)
    if ia and profile != "exponential":
        raise ValueError("ia_csm requires density_profile='exponential'.")
    return profile
