"""Independent checks for the mixed swept CSM and coupled radioactive ejecta."""

import numpy as np
import pytest
from scipy.integrate import quad

import transfit as tf
from transfit.constants import DAY, M_SUN, EPSILON_NI, EPSILON_CO, TAU_NI, TAU_CO, R_SUN
from transfit.models.csm import CSMModel, C_LIGHT, SIGMA_SB
from transfit.models.csm_ni import CSMNiModel
from transfit.models.csm_shell import _interaction
from transfit.models.csm_shell_ni import _decay_steps

MODE = "moving_shell"
ENGINE = CSMNiModel()
THETA = (1.0, 1.0, 0.05, 0.5, 10.0, 100.0, 10000.0, 0.1, 0.34, 0.03, 2.0, 0.7, 0.3, 5000.0, 1.0, 10.0)
PARAMS = dict(zip(tf.model_param_names("csm+ni"), THETA))


def solve(theta=THETA, **kwargs):
    return ENGINE._calculate_variant(
        theta, solver_mode=MODE, return_full=True, store_history=True, **kwargs
    )


@pytest.mark.parametrize("radius,stop", [(1.0e3, 1000.0), (1.0e5, 20000.0)])
def test_shell_from_cells_and_boundary(radius, stop):
    d = CSMModel()._calculate_variant(
        (1.0, 1.0, 10.0, radius, 0.01 * radius, 0.34, 2.0, 10.0, 1.0, 1.0, 5000.0),
        solver_mode=MODE,
        t_max_days=stop,
        return_full=True,
        store_history=True,
    )
    sc, p, b = d["scales"], d["params"], d["interaction"]
    assert (p["N_x"], p["N_t"]) == (100, 1000)
    assert len(d["t_s"]) == 1000 + d["extra_steps"] == 1001
    assert np.all(np.diff(d["t_s"]) > 0.0)
    n = d["shock_end_index"] + 1
    u = d["interaction_e_hist"][1:] * sc["u0"]
    r = d["x_sh"][:n]
    width = (p["x_max"] - r) / p["N_x"]
    faces = p["R_in"] * (r[:, None] + width[:, None] * np.arange(p["N_x"] + 1))
    upstream = (4.0 * np.pi / 3.0) * np.sum(u[:, 1:] * np.diff(faces**3), axis=1)
    pool = u[:, 0] * p["M_csm"] * (r - 1.0) / (p["x_max"] - 1.0) * r**2 / sc["rho_0"]
    assert np.min(u) >= 0.0 and np.min(b["dE_outward"]) >= 0.0 and np.min(b["dE_swept"]) >= 0.0
    heat = d["E_heat"][-1]
    np.testing.assert_allclose(pool, b["E_pool"], atol=1.0e-12 * heat)
    np.testing.assert_allclose(upstream, b["E_ahead"], atol=1.0e-12 * heat)
    assert b["E_ahead"][-1] == 0.0
    f = d["exit_profile"]
    np.testing.assert_allclose(f["energy_erg"] / f["mass_g"], pool[-1] / p["M_csm"], rtol=1.0e-12)
    np.testing.assert_array_equal(f["e"], d["cooling_e_hist"][0])
    assert sum(f["mass_g"]) == pytest.approx(p["M_csm"], rel=1.0e-12)
    a = d["expansion_factor"][n - 1 :]
    cool = d["cooling_e_hist"] * sc["u0"]
    stored = (cool @ (f["mass_g"] / f["rho_g_cm3"])) * a**3
    np.testing.assert_allclose(stored, d["E_rad"][n - 1 :], rtol=1.0e-11, atol=1.0e-14 * heat)
    edge = u[:-1, -1] * sc["beta_int"] / (sc["beta_int"] + width[:-1] / 2.0)
    L = 2.0 * np.pi * C_LIGHT * d["R_out"] ** 2 * np.r_[edge, cool[:, -1]]
    np.testing.assert_allclose(L, d["L_bol"], rtol=1.0e-10, atol=1.0e-14 * max(L))
    np.testing.assert_allclose(np.cumsum(L * d["dt_s"]), d["E_escaped"], atol=1.0e-12 * heat)
    assert d["handoff"]["L_after_erg_s"] == pytest.approx(d["L_bol"][n - 1], rel=1.0e-12)
    assert max(d["L_bol"][n:]) <= d["L_bol"][n - 1]
    assert np.all(d["dE_pdv"][:n] == 0.0)
    np.testing.assert_allclose(d["dE_pdv"][n:], stored[:-1] * np.diff(a) / a[1:], atol=1.0e-14 * heat)
    assert max(abs(d["global_residual"])) < 1.0e-11 * heat
    assert max(abs(d["dynamics"]["residual"])) < 1.0e-6 * p["E_sn"]


def test_one_way_face_blocks_inward_current_but_sweeps_old_energy():
    # An initially bright wind and an increasing swept mass can put the
    # new shell density below the adjacent cell. No negative leak is allowed.
    radius = np.array([1.0, 1.0, 1.1, 1.3, 1.5, 2.0])
    h = np.zeros((len(radius), 21))
    pool, ahead, surf, loss, swept = _interaction(
        np.full(5, 0.01), radius, np.array([1.0, 0.0, 0.0, 0.0, 0.0]), 2.0, 2.0, 2.0, 20, h
    )
    assert np.any(h[2:-1, 0] < h[2:-1, 1])
    assert np.all(loss >= 0.0) and np.any(swept > 0.0)
    np.testing.assert_allclose(pool + ahead + 0.01 * np.cumsum(surf), 1.0, rtol=1.0e-12)


@pytest.mark.parametrize(
    "profile,slope",
    [("uniform", 0.0), ("broken_power_law", 1.5), ("exponential", 2.0), ("broken_power_law", 2.9)],
)
def test_combined_separate_ledgers(profile, slope):
    t = (*THETA[:10], slope, *THETA[11:])
    d = solve(t, density_profile=profile, t_max_days=900.0)
    i = d["shock_end_index"]
    assert d["initial_time_s"] == 0.0 and np.all(d["dt_s"] > 0.0)
    np.testing.assert_allclose(d["ejecta_cell_energy"][1:].sum(axis=1), d["E_ej"], rtol=1.0e-11)
    np.testing.assert_allclose(d["dE_decay"], d["dE_gamma_escape"] + d["dE_deposited"], rtol=1.0e-12)
    np.testing.assert_allclose(
        d["E_ej"] + np.cumsum(d["dE_ej_pdv"] + d["dE_ni_transfer"]),
        np.cumsum(d["dE_deposited"]),
        rtol=1.0e-10,
    )
    assert d["dE_ni_transfer"][i + 1 :].sum() > 0.0
    assert np.all(d["L_ni_direct"] == 0.0)
    assert np.all(d["dE_fs"][i + 1 :] == 0.0) and np.all(d["dE_rs"][i + 1 :] == 0.0)
    assert d["dE_fs"].sum() > 0.0 and d["dE_rs"].sum() > 0.0
    assert np.all(d["dE_escaped"] >= 0.0) and np.all(d["dE_ej_pdv"] >= 0.0)
    assert np.all(d["dE_pdv"] >= 0.0) and np.all(d["dE_ni_transfer"] >= 0.0)
    assert np.all(d["dE_fs"][: d["precontact_steps"]] == 0.0)
    assert d["shock_start_day"] == pytest.approx(
        (100.0 - (0.01 if profile == "exponential" else 10.0)) * R_SUN / d["scales"]["v_max"] / DAY
    )
    initial = d["E_heat"] + np.cumsum(d["dE_decay"])
    final = (
        d["E_rad"]
        + d["E_ej"]
        + d["E_escaped"]
        + d["E_pdv"]
        + np.cumsum(d["dE_ej_pdv"] + d["dE_gamma_escape"])
    )
    np.testing.assert_allclose(initial, final, rtol=1.0e-10)
    assert max(abs(d["global_step_residual"])) < 1.0e-11 * initial[-1]
    assert max(abs(d["dynamics"]["residual"])) < 1.0e-6 * d["params"]["E_sn"]
    np.testing.assert_allclose(
        4.0 * np.pi * SIGMA_SB * d["R_ph"] ** 2 * d["T_eff"] ** 4, d["L_bol"], rtol=1.0e-10, atol=1.0e-100
    )


def test_analytic_radioactivity_and_independent_gamma_quadrature():
    t = DAY * np.array([0.0, 0.05, 2.0, 10.0, 49.0, 120.0, 1200.0, 20000.0])
    mass, tg = 0.05 * M_SUN, 40.0 * DAY
    decay, dep, leak = _decay_steps(t, mass, tg)
    q = lambda x: mass * (
        (EPSILON_NI - EPSILON_CO) * np.exp(-x / TAU_NI) + EPSILON_CO * np.exp(-x / TAU_CO)
    )
    exact = mass * ((EPSILON_NI - EPSILON_CO) * TAU_NI + EPSILON_CO * TAU_CO)
    assert sum(decay) == pytest.approx(exact, rel=1.0e-13)
    numerical = sum(quad(lambda x: q(x) * np.exp(-((tg / x) ** 2)), a, b)[0] for a, b in zip(t, t[1:]))
    assert sum(leak) == pytest.approx(numerical, rel=1.0e-7)
    np.testing.assert_allclose(dep + leak, decay, rtol=1.0e-13)


def test_zero_nickel_zero_shock_and_no_cooling():
    no_ni = (*THETA[:2], 0.0, 0.0, *THETA[4:])
    d = solve(no_ni, t_max_days=0.001)
    assert d["shock_end_index"] == len(d["t_s"]) - 1
    assert np.all(d["dE_ni_transfer"] == 0.0) and np.all(d["E_ej"] == 0.0)
    dark = solve((*no_ni[:11], 0.0, 0.0, *no_ni[13:]))
    for key in ("L_bol", "E_escaped", "E_heat", "E_rad", "T_eff", "global_residual"):
        np.testing.assert_array_equal(dark[key], 0.0)
    ni = solve((*THETA[:11], 0.0, 0.0, *THETA[13:]))
    assert ni["E_heat"][-1] == 0.0 and ni["E_escaped"][-1] > 0.0
    assert ni["E_escaped"][-1] < sum(ni["dE_decay"])


@pytest.mark.parametrize("alias", ["csm+ni", "csm_ni", "ia_csm"])
def test_public_bolometric_and_band(alias):
    kw = dict(model=alias, params=PARAMS, z=0.0, solver_kwargs={"solver_mode": MODE})
    with pytest.raises(KeyError, match="solver_mode"):
        tf.lightcurve_bol(**kw)
    kw.pop("solver_kwargs")
    d = ENGINE.calculate_light_curve(THETA, return_full=True,
        density_profile="exponential" if alias == "ia_csm" else "broken_power_law")
    lc = tf.lightcurve_bol(**kw)
    np.testing.assert_allclose(lc.Lbol, d["L_bol"], rtol=1.0e-12)
    kw["z"] = 0.01
    flux = tf.predict_multiband(
        **kw, t_days=[1.0, 10.0, 100.0], band=["g"] * 3, filters={"g": "sdss.g"}, y_kind="flux"
    )
    assert np.all(np.isfinite(flux)) and np.all(flux >= 0.0) and max(flux) > 0.0
    with pytest.raises(KeyError, match="solver_mode"):
        tf.lightcurve_bol(**dict(kw, solver_kwargs={"solver_mode": "moving_remap"}))


def test_zero_ni_matches_same_finite_ejecta_and_checks_ode_independently():
    pure = CSMModel()._calculate_variant(
        (1.0, 1.0, 10.0, 10000.0, 100.0, 0.34, 2.0, 10.0, 1.0, 0.7, 5000.0),
        solver_mode=MODE,
        return_full=True,
    )
    theta = (*THETA[:2], 0.0, 0.0, *THETA[4:12], 0.0, *THETA[13:])
    combined = solve(theta)
    other = solve(theta, shock_ode_solver="scipy")
    for result in (pure, other):
        assert result["E_heat"][-1] == pytest.approx(combined["E_heat"][-1], rel=1.0e-6)
        assert result["L_bol"].max() == pytest.approx(combined["L_bol"].max(), rel=0.005)
    # The coupled clock starts at a nonzero ejecta radius.
    assert pure["shock_end_day"] - combined["shock_end_day"] == pytest.approx(
        10.0 * R_SUN / pure["scales"]["v_max"] / DAY, abs=1.0e-9
    )


@pytest.mark.parametrize("radius,slope", [(101.0, 2.0), (120.0, 0.0), (1.0e5, 1.5)])
def test_thin_and_extended_shell_stress(radius, slope):
    d = solve((*THETA[:6], radius, *THETA[7:10], slope, *THETA[11:]), t_max_days=800.0)
    assert np.min(d["interaction_e_hist"]) >= 0.0
    assert np.min(d["cooling_e_hist"]) >= 0.0
    assert max(abs(d["global_residual"])) < 1.0e-10 * d["E_heat"][-1]


def test_pure_csm_public_steep_inner_profile_and_fit_path(monkeypatch):
    import transfit.api as api

    params = dict(
        M_ej=1.0,
        E_sn=1.0,
        M_csm=1.0,
        R_csm_out=1.0e4,
        kappa=0.34,
        s=2.0,
        n=10.0,
        delta=1.5,
        eps_sh=0.7,
        T_floor=5000.0,
    )
    solver = dict(Nx=100, Ny=1000)
    light = tf.lightcurve_bol(model="csm", params=params, z=0.0, solver_kwargs=solver)
    assert light.Lbol.max() > 0.0
    t = np.array([10.0, 20.0, 60.0])
    y = tf.predict_bol(model="csm+ni", params=PARAMS, t_days=t, z=0.0, solver_kwargs=solver)
    data = tf.BolometricData(t_days=t, y=y, yerr=0.05 * y)
    fixed = dict(PARAMS, t_shift=0.0)
    del fixed["M_ni"]
    del fixed["T_floor"]

    def probe(*, lnprob, **kwargs):
        value = np.array([0.05])
        logp = lnprob(value)
        assert np.isfinite(logp)
        return value.reshape(1, 1), np.array([logp]), {}, "probe"

    monkeypatch.setattr(api, "_run_sampler", probe)
    result = tf.fit_bol(
        model="csm+ni",
        data=data,
        z=0.0,
        fixed=fixed,
        priors={"M_ni": (0.01, 0.1)},
        model_kwargs={"solver_kwargs": solver},
    )
    assert result.best_params_raw["M_ni"] == 0.05
