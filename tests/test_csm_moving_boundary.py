"""Conservation, directional transport and public access for the moving wind."""
import numpy as np
import pytest

import transfit as tf
from transfit import api
from transfit.models import csm
from transfit.models.csm_moving_boundary import _cool, _interact, _swept_heat


PARAMS = dict(M_ej=1., E_sn=1., M_csm=0.1, R_csm_out=1000., kappa=0.34,
              s=2., n=10., delta=1., eps_sh=1., T_floor=5000.)
THETA = (1., 1., 0.1, 1000., 100., 0.34, 2., 10., 1., 1., 5000.)
OPTIONS = dict(solver_mode="moving_boundary", Nx=60, Ny=600)


@pytest.mark.parametrize("slope", [0., 1., 2.])
def test_swept_heat_integrates_from_contact_and_caps_the_crossing_step(slope):
    # v=2x, so the primitive of x^(2-s) v^2 is 4 x^(5-s)/(5-s).
    nodes = np.array([.9, 1.1, 1.3, 2., 3., 4.])
    x = np.array([.9, 1., 1.05, 1.1, 1.8, 3., 4.])
    expected = 4. * (np.maximum(1., x)**(5 - slope) - 1.) / (5 - slope)
    heat = _swept_heat(x, nodes, 2.*nodes, slope, 1., 20.)
    np.testing.assert_allclose(heat, np.minimum(expected, 20.), rtol=2e-14)
    assert heat[-1] == heat[-2] == 20.


def test_closed_moving_volume_gains_only_the_net_boundary_heat():
    y = np.array([0., 0.01, 0.13, 0.3, 0.4])
    inner = np.array([1., 1., 2.1, 4.3, 4.85])
    heat = np.array([0., 1., 2., 2., 2.])
    stored, lab = np.empty(5), np.empty(4)
    history = np.empty((5, 24))
    surface, _, _, _ = _interact(
        y, inner, 5., 2., np.inf, heat, np.full_like(y, 5.), 24, stored, lab, history,
    )
    np.testing.assert_array_equal(surface, 0.)
    np.testing.assert_allclose(stored, heat, rtol=1e-12)
    swept_volume = np.diff(inner**3) / 3.
    np.testing.assert_allclose(
        lab * np.diff(y), np.diff(heat) + swept_volume * history[1:, 0], rtol=1e-13,
    )


@pytest.mark.parametrize("slope,buffer", [(0., .02), (1., .01), (1.5, .005), (2., .01), (2.7, .03)])
def test_no_backward_leakage_and_identical_exit_profile(slope, buffer):
    theta = (*THETA[:6], slope, *THETA[7:])
    state = csm.CSMModel()._calculate_variant(
        theta, **OPTIONS, return_full=True, store_history=True, boundary_buffer_fraction=buffer,
    )
    i = state["shock_end_index"]
    p, profile = state["params"], state["exit_profile"]
    pre, post = state["interaction_e_hist"], state["cooling_e_hist"]
    assert state["t_day"][i] == state["shock_end_day"]
    assert np.all(np.diff(state["t_s"]) > 0.)
    assert np.all(np.diff(state["inner_face_R_cm"]) >= 0.)
    np.testing.assert_allclose(
        state["inner_face_R_cm"][1:], np.maximum(
            p["R_in"], state["x_sh"][:i+1] * p["R_in"] - buffer * (p["R_csm"] - p["R_in"]),
        ),
    )
    # The rear cells never reopen, even after heating stops.
    assert profile["faces_cm"][0] == state["inner_face_R_cm"][-1]
    assert profile["faces_cm"][-1] == pytest.approx(p["R_csm"])
    np.testing.assert_allclose(
        state["cooling_inner_R_cm"], profile["faces_cm"][0] * state["expansion_factor"][i:],
    )
    for history in (pre, post):
        assert np.all(np.isfinite(history)) and np.min(history) >= 0.
        # Check the actual sign of -D grad(u), not a clipped luminosity.
        assert np.max(np.diff(history, axis=1)) <= 1e-13 * history.max()
    np.testing.assert_array_equal(pre[-1], post[0])
    handoff = state["handoff"]
    assert handoff["E_after_erg"] == handoff["E_before_erg"]
    assert handoff["L_after_erg_s"] == handoff["L_before_erg_s"] == state["L_bol"][i]
    assert handoff["first_cooling_dt_s"] > 0.
    assert handoff["first_cooling_L_erg_s"] == state["L_bol"][i+1]
    # The old wind normalization must survive the handoff.
    fraction = (1. - (profile["faces_cm"][0]/p["R_csm"])**(3-slope)) / (
        1. - (p["R_in"]/p["R_csm"])**(3-slope)
    )
    assert state["cooling_mass_fraction"] == pytest.approx(fraction)
    assert np.dot(profile["volume_cm3"], profile["rho_g_cm3"]) == pytest.approx(fraction * p["M_csm"])
    assert profile["energy_erg"].sum() == pytest.approx(state["E_rad"][i])
    assert np.all(state["L_inner_net_step_average"] >= 0.)
    np.testing.assert_allclose(
        np.cumsum(state["inner_step_dt_s"] * state["L_inner_net_step_average"]),
        state["E_heat"][:i+1], rtol=2e-14,
    )
    np.testing.assert_array_equal(state["L_sh_heat"][i+1:], 0.)
    np.testing.assert_array_equal(state["E_heat"][i:], state["E_heat"][i])
    assert np.all(np.diff(state["E_escaped"]) >= 0.)
    assert np.all(np.diff(state["E_pdv"]) >= 0.)
    assert np.max(np.abs(state["energy_residual"])) < 1e-8 * state["E_heat"][-1]


def test_cooling_conserves_adiabatically_scaled_energy_for_closed_surface():
    y = np.linspace(0., 1., 11)
    expansion = 1. + 5.*y
    faces = np.linspace(9.91, 10., 21)
    u = np.linspace(3., 1., 20)
    stored = np.empty(y.size)
    light = _cool(y, expansion, faces, u, 2., np.inf, stored, None)
    np.testing.assert_array_equal(light, 0.)
    np.testing.assert_allclose(stored * expansion, np.dot(np.diff(faces**3)/3., u), rtol=1e-12)


def test_no_cooling_steps_or_no_heating():
    engine = csm.CSMModel()
    short = engine._calculate_variant(THETA, **OPTIONS, return_full=True, t_max_days=0.1)
    assert short["shock_end_index"] == short["t_day"].size - 1
    assert np.isnan(short["handoff"]["first_cooling_dt_s"])
    state = engine._calculate_variant((*THETA[:-2], 0., THETA[-1]), **OPTIONS, return_full=True)
    for key in ("L_bol", "E_heat", "E_rad", "E_escaped", "E_pdv", "energy_residual"):
        np.testing.assert_array_equal(state[key], 0.)


@pytest.mark.parametrize("photo", ["tau", "outer"])
def test_public_grid_matches_engine_and_can_return_dark_epochs(photo):
    kwargs = dict(Nx=60, Ny=600, photosphere_mode=photo)
    full = csm.CSMModel().calculate_light_curve(THETA, **kwargs, return_full=True)
    lc = tf.lightcurve_bol(model="csm", params=PARAMS, z=0., solver_kwargs=kwargs)
    np.testing.assert_allclose(lc.t_days, full["t_day"], rtol=1e-14)
    np.testing.assert_allclose(lc.Lbol, full["L_bol"], rtol=1e-13)
    if photo == "outer":
        np.testing.assert_array_equal(full["L_surface"], full["L_bol"])
    peak = lc.t_days[lc.Lbol.argmax()]
    multiband = tf.predict_multiband(
        model="csm", params=PARAMS, z=.01, solver_kwargs=kwargs, filters={"g": "sdss.g"},
        t_days=np.array([1.01*peak]), band=["g"],
    )
    assert np.isfinite(multiband[0])


def test_fit_uses_shared_solver_with_a_free_density_slope(monkeypatch):
    def sampler(*, sampler, lnprob, prior, sampler_kwargs):
        assert list(prior.param_names) == ["s"]
        sample = np.array([1.75])
        logp = lnprob(sample)
        assert np.isfinite(logp)
        return sample.reshape(1, -1), np.array([logp]), {}, "fake"

    monkeypatch.setattr(api, "_run_sampler", sampler)
    fixed = {k: v for k, v in PARAMS.items() if k not in ("s", "T_floor")}
    data = tf.BolometricData(t_days=np.array([.65, .70]), y=np.full(2, 1e45), yerr=np.full(2, 1e44))
    fit = tf.fit_bol(
        data=data, model="csm", fixed=dict(fixed, t_shift=0.),
        model_kwargs={"solver_kwargs": dict(Nx=60, Ny=600)},
    )
    assert fit.best_params["s"] == pytest.approx(1.75)


def test_legacy_source_is_still_available_and_options_do_not_fall_back():
    engine = csm.CSMModel()
    default = engine.calculate_light_curve(THETA)
    explicit = engine._calculate_variant(THETA, solver_mode="conservative_source")
    legacy = engine._calculate_variant(THETA, solver_mode="volume_source", return_full=True)
    assert legacy["solver_mode"] == "volume_source"
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(a, b)
    for options in ({"reverse_shock": True}, {"shock_ode_solver": "scipy"},
                    {"boundary_buffer_fraction": 0.}, {"shock_kernel_cells": 3}):
        with pytest.raises(ValueError):
            engine._calculate_variant(THETA, **OPTIONS, **options)
    with pytest.raises(ValueError, match="solver_mode"):
        engine._calculate_variant(THETA, solver_mode="unknown")
    with pytest.raises(KeyError, match="solver_mode"):
        api._resolve_solver_kwargs(OPTIONS, model="csm+ni")


@pytest.mark.parametrize("photo", ["tau", "outer"])
def test_dark_flux_predictions_are_zero_and_respect_interpolation_bounds(photo):
    kwargs = dict(model="csm", z=.01, params=dict(PARAMS, eps_sh=0.),
                  solver_kwargs=dict(Nx=60, Ny=600, photosphere_mode=photo))
    time = np.array([-1., 1., 35., 100., 200.])
    light = tf.predict_bol(**kwargs, t_days=time)
    flux = tf.predict_multiband(
        **kwargs, t_days=time, band=["g"]*5, filters={"g": "sdss.g"}, y_kind="flux",
    )
    for values in (light, flux):
        np.testing.assert_array_equal(values[1:-1], 0.)
        assert np.isnan(values[0]) and np.isnan(values[-1])


def test_default_grid_and_validation_baseline_match_public_api():
    from inspect import signature
    from scripts.validate_csm_moving_boundary import BASELINE

    assert BASELINE == (100, 1000)
    public = api._resolve_solver_kwargs(None, model="csm")
    assert (public["Nx"], public["Ny"]) == BASELINE
    for method in (csm.CSMModel.calculate_light_curve, csm.CSMModel.calculate_dynamics,
                   csm.CSMModel.calculate_shock_diagnostics):
        params = signature(method).parameters
        assert (params["Nx"].default, params["Ny"].default) == BASELINE
