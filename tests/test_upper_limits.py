from __future__ import annotations

import pickle

import numpy as np
import pytest
from scipy.special import log_ndtr

import transfit as tf
import transfit.api as api
from transfit.modules.likelihood import (
    DEFAULT_UPPER_LIMIT_NSIGMA,
    gaussian_lnlike_with_nuisance,
    upper_limit_gaussian_cdf_lnlike,
)
from transfit.priors import MixedBoundsPrior


MU_7P5_MPC = 29.37530631695874

PARAMS_NI = {
    "M_ej": 3.0,
    "v_ej": 1.0,
    "E_Th_in": 1.5,
    "M_ni": 0.08,
    "R_0": 120.0,
    "f_ni": 0.2,
    "kappa": 0.12,
    "kappa_gamma": 0.03,
    "T_floor": 3000.0,
    "t_shift": 0.0,
}


class _TimePredictor:
    def __call__(self, model_params, t_eval):
        return np.asarray(t_eval, float)


class _ArrayPredictor:
    def __init__(self, values):
        self.values = np.asarray(values, float)

    def __call__(self, model_params, t_eval):
        return self.values.copy()


def _empty_prior():
    return MixedBoundsPrior(
        bounds=np.empty((0, 2), dtype=float),
        param_names=[],
    )


def _fake_sampler(*, sampler, lnprob, prior, sampler_kwargs):
    restored = pickle.loads(pickle.dumps(lnprob))
    assert np.array_equal(restored.is_upper_limit, lnprob.is_upper_limit)
    assert np.array_equal(
        restored.upper_limit_nsigma,
        lnprob.upper_limit_nsigma,
        equal_nan=True,
    )
    sample = np.empty((1, 0), dtype=float)
    return sample, np.array([0.0], dtype=float), {}, "fake"


def test_multiband_data_normalizes_and_filters_upper_limit_flags():
    data = tf.MultiBandData(
        t_days=np.array([1.0, 2.0, 3.0]),
        band=np.array(["B", "V", "B"], dtype=object),
        y=np.array([20.0, 21.0, 22.0]),
        yerr=np.array([0.1, np.nan, 0.2]),
        mask=np.array([True, False, True]),
        is_upper_limit=np.array([False, True, True]),
        upper_limit_nsigma=np.array([np.nan, 3.0, 5.0]),
    )

    filtered = data.filtered()
    assert filtered.mask is None
    assert filtered.t_days.tolist() == [1.0, 3.0]
    assert filtered.is_upper_limit.tolist() == [False, True]
    assert np.isnan(filtered.upper_limit_nsigma[0])
    assert filtered.upper_limit_nsigma[1] == pytest.approx(5.0)

    detections = tf.MultiBandData(
        t_days=np.array([1.0, 2.0]),
        band=np.array(["B", "B"], dtype=object),
        y=np.array([20.0, 20.1]),
        yerr=np.array([0.1, 0.1]),
    )
    assert detections.is_upper_limit.tolist() == [False, False]

    all_limits = tf.MultiBandData(
        t_days=np.array([1.0, 2.0]),
        band=np.array(["B", "B"], dtype=object),
        y=np.array([20.0, 20.1]),
        yerr=np.array([np.nan, np.nan]),
        is_upper_limit=True,
        upper_limit_nsigma=3.0,
    )
    assert all_limits.is_upper_limit.tolist() == [True, True]
    assert all_limits.upper_limit_nsigma.tolist() == [3.0, 3.0]


def test_multiband_data_rejects_bad_upper_limit_shape():
    with pytest.raises(ValueError, match="is_upper_limit"):
        tf.MultiBandData(
            t_days=np.array([1.0, 2.0]),
            band=np.array(["B", "B"], dtype=object),
            y=np.array([20.0, 20.1]),
            yerr=np.array([0.1, 0.1]),
            is_upper_limit=np.array([True, False, True]),
        )


def test_flux_upper_limit_cdf_uses_nsigma_error_or_default_five_sigma():
    value = upper_limit_gaussian_cdf_lnlike(
        y_kind="flux",
        y_limit=np.array([10.0, 10.0, 10.0]),
        y_model=np.array([10.0, 12.0, 12.0]),
        y_err=np.array([np.nan, np.nan, 1.0]),
        upper_limit_nsigma=np.array([np.nan, 3.0, np.nan]),
    )

    # At the limit z=0. The second row is a reported 3-sigma limit, while the
    # final row uses its supplied one-sigma flux error of 1.
    expected_z = np.array([0.0, -0.6, -2.0])
    assert value == pytest.approx(float(np.sum(log_ndtr(expected_z))))


def test_upper_limit_cdf_rejects_error_and_nsigma_on_the_same_row():
    value = upper_limit_gaussian_cdf_lnlike(
        y_kind="flux",
        y_limit=np.array([10.0]),
        y_model=np.array([9.0]),
        y_err=np.array([1.0]),
        upper_limit_nsigma=np.array([5.0]),
    )
    assert value == -np.inf


def test_magnitude_upper_limit_cdf_has_the_correct_brightness_direction():
    limit = np.array([21.0, 21.0, 21.0])
    model = np.array([22.0, 21.0, 20.8])
    value = upper_limit_gaussian_cdf_lnlike(
        y_kind="mag",
        y_limit=limit,
        y_model=model,
        y_err=np.full(3, np.nan),
    )

    flux_ratio = 10.0 ** (-0.4 * (model - limit))
    expected = np.sum(log_ndtr(5.0 * (1.0 - flux_ratio)))
    assert value == pytest.approx(float(expected))

    fainter = upper_limit_gaussian_cdf_lnlike(
        y_kind="mag",
        y_limit=np.array([21.0]),
        y_model=np.array([22.0]),
        y_err=np.array([np.nan]),
    )
    brighter = upper_limit_gaussian_cdf_lnlike(
        y_kind="mag",
        y_limit=np.array([21.0]),
        y_model=np.array([20.0]),
        y_err=np.array([np.nan]),
    )
    assert fainter > brighter


def test_fit_lnprob_combines_detection_gaussian_and_upper_limit_cdf_with_shift():
    lnprob = api._FitLnProb(
        model="nickel",
        prior=_empty_prior(),
        names_samp=[],
        fixed={"t_shift": 3.0},
        names_all=["t_shift"],
        t_obs=np.array([1.0, 2.0]),
        y_obs=np.array([4.0, 5.0]),
        y_err=np.array([0.5, np.nan]),
        predictor=_TimePredictor(),
        likelihood_y_kind="flux",
        nuisance_cfgs={},
        is_upper_limit=np.array([False, True]),
    )

    # The shifted model is [4, 5]: zero detection residual and an upper-limit
    # model exactly on the threshold, which contributes log(Phi(0)).
    assert lnprob(np.empty(0)) == pytest.approx(float(log_ndtr(0.0)))


def test_fit_lnprob_without_upper_limits_preserves_detection_likelihood():
    y_obs = np.array([10.0, 11.0])
    y_model = np.array([9.5, 11.5])
    y_err = np.array([0.5, 0.25])
    lnprob = api._FitLnProb(
        model="nickel",
        prior=_empty_prior(),
        names_samp=[],
        fixed={},
        names_all=[],
        t_obs=np.array([1.0, 2.0]),
        y_obs=y_obs,
        y_err=y_err,
        predictor=_ArrayPredictor(y_model),
        likelihood_y_kind="flux",
        nuisance_cfgs={},
    )

    expected = gaussian_lnlike_with_nuisance(
        y_kind="flux",
        y_obs=y_obs,
        y_model=y_model,
        y_err=y_err,
        nuisance_params={},
    )
    assert lnprob(np.empty(0)) == pytest.approx(expected)


def test_fit_multiband_wires_upper_limits_and_records_metadata(monkeypatch):
    seen = {}

    def fake_sampler(*, sampler, lnprob, prior, sampler_kwargs):
        seen["upper"] = np.asarray(lnprob.is_upper_limit, bool).copy()
        return _fake_sampler(
            sampler=sampler,
            lnprob=lnprob,
            prior=prior,
            sampler_kwargs=sampler_kwargs,
        )

    monkeypatch.setattr(api, "_run_sampler", fake_sampler)

    data = tf.MultiBandData(
        t_days=np.array([1.0, 2.0, 3.0]),
        band=np.array(["B", "B", "B"], dtype=object),
        y=np.array([20.0, 21.0, 22.0]),
        yerr=np.array([0.1, np.nan, 0.2]),
        is_upper_limit=np.array([False, True, True]),
        upper_limit_nsigma=np.array([np.nan, 3.0, np.nan]),
    )
    result = tf.fit_multiband(
        data=data,
        model="nickel",
        z=0.001728,
        distance_modulus=MU_7P5_MPC,
        filters={"B": "johnson_cousins.B"},
        y_kind="mag",
        fixed=PARAMS_NI,
        model_kwargs={"Nx": 20, "Ny": 60, "t_max_days": 8.0},
    )

    assert seen["upper"].tolist() == [False, True, True]
    assert result.meta["upper_limit_likelihood"] == "gaussian_cdf"
    assert result.meta["upper_limit_default_nsigma"] == pytest.approx(
        DEFAULT_UPPER_LIMIT_NSIGMA
    )
    assert result.meta["n_detections"] == 1
    assert result.meta["n_upper_limits"] == 2
    assert result.meta["n_upper_limits_with_error"] == 1
    assert result.meta["n_upper_limits_with_nsigma"] == 1
    assert result.meta["n_upper_limits_default_nsigma"] == 0


def test_fit_multiband_upper_limit_validation(monkeypatch):
    monkeypatch.setattr(api, "_run_sampler", _fake_sampler)

    common = dict(
        model="nickel",
        z=0.001728,
        distance_modulus=MU_7P5_MPC,
        filters={"B": "johnson_cousins.B"},
        fixed=PARAMS_NI,
        model_kwargs={"Nx": 20, "Ny": 60, "t_max_days": 8.0},
    )

    bad_detection_error = tf.MultiBandData(
        t_days=np.array([1.0, 2.0]),
        band=np.array(["B", "B"], dtype=object),
        y=np.array([20.0, 21.0]),
        yerr=np.array([np.nan, np.nan]),
        is_upper_limit=np.array([False, True]),
    )
    with pytest.raises(ValueError, match="for detections"):
        tf.fit_multiband(data=bad_detection_error, y_kind="mag", **common)

    bad_upper_error = tf.MultiBandData(
        t_days=np.array([1.0]),
        band=np.array(["B"], dtype=object),
        y=np.array([21.0]),
        yerr=np.array([0.0]),
        is_upper_limit=True,
    )
    with pytest.raises(ValueError, match="Upper-limit data.yerr"):
        tf.fit_multiband(data=bad_upper_error, y_kind="mag", **common)

    conflicting_upper_inputs = tf.MultiBandData(
        t_days=np.array([1.0]),
        band=np.array(["B"], dtype=object),
        y=np.array([21.0]),
        yerr=np.array([0.2]),
        is_upper_limit=True,
        upper_limit_nsigma=3.0,
    )
    with pytest.raises(ValueError, match="either data.yerr"):
        tf.fit_multiband(data=conflicting_upper_inputs, y_kind="mag", **common)

    nsigma_on_detection = tf.MultiBandData(
        t_days=np.array([1.0]),
        band=np.array(["B"], dtype=object),
        y=np.array([21.0]),
        yerr=np.array([0.2]),
        is_upper_limit=False,
        upper_limit_nsigma=np.array([3.0]),
    )
    with pytest.raises(ValueError, match="only be set for upper-limit"):
        tf.fit_multiband(data=nsigma_on_detection, y_kind="mag", **common)

    bad_flux_limit = tf.MultiBandData(
        t_days=np.array([1.0]),
        band=np.array(["B"], dtype=object),
        y=np.array([0.0]),
        yerr=np.array([np.nan]),
        is_upper_limit=True,
    )
    with pytest.raises(ValueError, match="positive"):
        tf.fit_multiband(data=bad_flux_limit, y_kind="flux", **common)


def test_plot_fit_multiband_marks_upper_limits(monkeypatch):
    monkeypatch.setattr(api, "_run_sampler", _fake_sampler)

    data = tf.MultiBandData(
        t_days=np.array([1.0, 2.0, 3.0]),
        band=np.array(["B", "B", "B"], dtype=object),
        y=np.array([20.0, 21.0, 22.0]),
        yerr=np.array([0.1, np.nan, np.nan]),
        is_upper_limit=np.array([False, True, True]),
    )
    result = tf.fit_multiband(
        data=data,
        model="nickel",
        z=0.001728,
        distance_modulus=MU_7P5_MPC,
        filters={"B": "johnson_cousins.B"},
        y_kind="mag",
        fixed=PARAMS_NI,
        model_kwargs={"Nx": 20, "Ny": 60, "t_max_days": 8.0},
    )

    def fake_lightcurve_multiband(**kwargs):
        return type(
            "LC",
            (),
            {
                "t_days": np.array([0.0, 2.0, 4.0]),
                "bands": ["B"],
                "y": {"B": np.array([22.0, 20.0, 21.0])},
            },
        )()

    monkeypatch.setattr(api, "lightcurve_multiband", fake_lightcurve_multiband)
    fig = tf.plot.fit_multiband(result, data, n_t=5)
    ax = fig.axes[0]
    upper_line = next(
        line for line in ax.lines if line.get_label() == "B upper limit"
    )

    assert upper_line.get_marker() == "v"
    assert np.asarray(upper_line.get_xdata(), float).tolist() == [2.0, 3.0]
    assert np.asarray(upper_line.get_ydata(), float).tolist() == [21.0, 22.0]


_MAG = dict(M_ej=3., v_ej=1., P_ms=4., B14=1., f_mag=.8, kappa=.12,
            kappa_gamma=.03, T_floor=4500.)
_CSM = dict(M_ej=5., E_sn=1., M_csm=1., R_csm_out=10000., kappa=.34,
            s=2., eps_sh=.8, T_floor=5000.)


_INTERACTION_NI = dict(M_ej=1.4, E_sn=1.2, M_ni=.5, f_ni=.8, M_csm=5.,
                       R_csm_in=100., R_csm_out=29800., s=2., kappa_ej=.1,
                       kappa_csm=.2, kappa_gamma=.03, eps_fs=.5, eps_rs=.2, T_floor=5000.)


@pytest.mark.parametrize("kind", ["flux", "mag"])
@pytest.mark.parametrize("model,params,epoch", [
    ("csm+ni", _INTERACTION_NI, -1.),
    ("csm+ni", _INTERACTION_NI, 1.),
    ("ia_csm", _INTERACTION_NI, -1.),
    ("nickel", dict(PARAMS_NI, E_Th_in=0.), -1.),
    ("magnetar", dict(_MAG, E_Th_in=0., R_0=10.), -1.),
    ("magnetar_ni", dict(_MAG, M_ni=.08, f_ni=.2), -1.),
    ("csm", _CSM, -1.),
])
def test_dark_limits(monkeypatch, kind, model, params, epoch):
    params = {k: v for k, v in params.items() if k != "t_shift"}
    args = dict(model=model, z=.01, filters={"r": "sdss.r"})
    t = np.array([10., epoch])
    band = np.array(["r", "r"])
    flux = tf.predict_multiband(**args, params=params, t_days=t, band=band,
                                t_max_days=100., y_kind="flux")
    if epoch < 0:
        assert np.isnan(flux[1])
    else:
        assert flux[1] == 0.
    pred = tf.predict_multiband(**args, params=params, t_days=t, band=band,
                                t_max_days=100., y_kind=kind)
    assert np.isfinite(pred[0])
    err, limit = (.1, 22.) if kind == "mag" else (1.e-38, 1.e-28)
    calls = []

    def capture(*, lnprob, **kwargs):
        calls.append(lnprob)
        return np.array([[0.]]), np.array([0.]), {}, "fake"

    monkeypatch.setattr(api, "_run_sampler", capture)
    for n in (1, 2):
        data = tf.MultiBandData(t_days=t[:n] - 1., band=band[:n],
                                y=np.array([pred[0], limit])[:n],
                                yerr=np.array([err, np.nan])[:n],
                                is_upper_limit=np.array([False, True])[:n],
                                upper_limit_nsigma=np.array([np.nan, 5.])[:n])
        tf.fit_multiband(**args, data=data, y_kind=kind, fixed=params,
                         priors={"t_shift": (0., 5.)}, model_kwargs={"t_max_days": 100.})
    base, both = calls
    # Sample a nonzero shift so the effective model ages are +10 and +/-1.
    shift = np.array([1.])
    baseline = base(shift)
    assert np.isfinite(baseline)
    assert both(shift) - baseline == pytest.approx(log_ndtr(5.), abs=1.e-12)

    from dataclasses import replace

    # The origin and first time interval are now covered.
    gap = replace(both, t_obs=np.array([9., -1. + 1.e-12]))
    assert gap(shift) - baseline == pytest.approx(log_ndtr(5.), abs=1.e-12)
    origin = replace(both, t_obs=np.array([9., -1.]))
    assert origin(shift) - baseline == pytest.approx(log_ndtr(5.), abs=1.e-12)
    late = replace(both, t_obs=np.array([9., 100.]))
    assert late(shift) == -np.inf
    if epoch < 0:
        # The same observed limit moves into the gap as t_shift increases.
        assert np.isfinite(both(np.array([2. + 1.e-12])))
        detection = replace(both, is_upper_limit=np.zeros(2, bool),
                            y_err=np.array([err, err]))
        assert detection(shift) == -np.inf


@pytest.mark.parametrize("model", ["csm+ni", "ia_csm"])
def test_dark_origin_interpolates_in_flux(model):
    params = dict(M_ej=1.4, E_sn=1.2, M_ni=.5, f_ni=.8, M_csm=.2,
                  R_csm_in=9900., R_csm_out=29800., s=2., kappa_ej=.1,
                  kappa_csm=.2, kappa_gamma=.03, eps_fs=.5, eps_rs=.2, T_floor=5000.)
    args = dict(model=model, params=params, z=.01, t_max_days=100.)
    lc = tf.lightcurve_bol(**args)
    first = lc.t_days[0]
    t = np.array([0., first/2, first, 10.])
    bol = tf.predict_bol(**args, t_days=t, interp_fill="raise")
    assert bol[0] == 0.
    np.testing.assert_allclose(bol[1:3], [lc.Lbol[0]/2, lc.Lbol[0]], atol=0.)
    bands = dict(t_days=t, band=["r"]*4, filters={"r": "sdss.r"})
    flux = tf.predict_multiband(**args, **bands, y_kind="flux")
    mag = tf.predict_multiband(**args, **bands, y_kind="mag")
    assert flux[0] == 0. and np.isnan(mag[0])
    assert flux[1] == flux[2]/2
    if flux[2] > 0.:
        assert mag[1] - mag[2] == pytest.approx(2.5*np.log10(2.))
    else:
        assert np.isnan(mag[1])
    assert np.isnan(tf.predict_bol(**args, t_days=[-1.])[0])


def test_positive_first_sample_is_interpolated_in_linear_flux():
    grid = np.array([2., 3.])
    q = np.array([0., 1., 2.])
    f = api._interp_transient(grid, np.array([8., 10.]), q, zero_until=0., fill="nan")
    np.testing.assert_allclose(f, [0., 4., 8.])
    m = api._interp_transient(grid, np.array([20., 19.]), q, zero_until=0.,
                              magnitude=True, fill="nan")
    assert np.isnan(m[0])
    assert m[1] == pytest.approx(20. + 2.5*np.log10(2.))
    assert m[2] == 20.


@pytest.mark.parametrize("fixed", [{}, {"t_shift": 10.}])
def test_horizon_strictly_beyond_last_shifted_epoch(fixed):
    args = dict(model="ia_csm", t_obs=np.array([200., -1., 10.]), names_all=["t_shift"],
                bounds_all=np.array([[0., 30.]]), fixed=fixed)
    required = 200. + fixed.get("t_shift", 30.)
    for options in ({}, {"t_max_days": required}):
        kw, meta = api._resolve_fit_t_max_days(options, **args)
        assert kw["t_max_days"] == required + 20.
        assert meta["t_max_days"] == kw["t_max_days"]
    with pytest.raises(ValueError, match="too small"):
        api._resolve_fit_t_max_days({"t_max_days": required - 1.}, **args)


@pytest.mark.parametrize("model,params,solver", [
    ("nickel", dict(PARAMS_NI, E_Th_in=0.), {"density_profile": profile})
    for profile in ("uniform", "bpl", "exponential")
] + [
    ("magnetar", dict(_MAG, E_Th_in=0., R_0=10.), {}),
    ("magnetar_ni", dict(_MAG, M_ni=.08, f_ni=.2), {}),
    ("csm", _CSM, {}),
])
def test_initial_dark_interval(model, params, solver):
    args = dict(model=model, params=params, z=.1, t_max_days=100., solver_kwargs=solver)
    lc = tf.lightcurve_bol(**args)
    start = 0.
    if model == "csm":
        vector = api._resolve_forward_params(model, params=params, allow_missing_tfloor=True)
        full = api._solve_state(api._get_engine(model), vector, z=.1, t_max_days_obs=100.,
                                return_full=True, **api._resolve_solver_kwargs({}, model=model))
        start = full["scales"]["t_in"] * 1.1 / api.DAY
        assert 0. < start < lc.t_days[0]
    first = lc.t_days[0]
    times = np.array([0., start/2, start, (start+first)/2, first])
    bol = tf.predict_bol(**args, t_days=times, interp_fill="raise")
    np.testing.assert_array_equal(bol[:3], 0.)
    np.testing.assert_allclose(bol[3:], [lc.Lbol[0]/2, lc.Lbol[0]], atol=0.)
    bands = dict(t_days=times, band=["r"]*5, filters={"r": "sdss.r"})
    flux = tf.predict_multiband(**args, **bands, y_kind="flux")
    mag = tf.predict_multiband(**args, **bands, y_kind="mag")
    np.testing.assert_array_equal(flux[:3], 0.)
    assert np.isnan(mag[:3]).all()
    np.testing.assert_allclose(flux[3], flux[4]/2, atol=0.)
    if flux[4] > 0.:
        assert mag[3] - mag[4] == pytest.approx(2.5*np.log10(2.))
    assert np.isnan(tf.predict_bol(**args, t_days=[-1., 101.])).all()


@pytest.mark.parametrize("model,params,solver", [
    ("nickel", PARAMS_NI, {"density_profile": "uniform"}),
    ("magnetar", dict(_MAG, E_Th_in=1., R_0=10.), {}),
    ("nickel", dict(PARAMS_NI, E_Th_in=0., f_ni=1.), {"density_profile": "bpl"}),
    ("nickel", dict(PARAMS_NI, E_Th_in=0., f_ni=1.), {"density_profile": "exponential"}),
])
def test_nonzero_initial_energy_or_direct_light_is_not_anchored(model, params, solver):
    args = dict(model=model, params=params, z=.01, t_max_days=100., solver_kwargs=solver)
    lc = tf.lightcurve_bol(**args)
    times = [0., lc.t_days[0]/2]
    assert np.isnan(tf.predict_bol(**args, t_days=times)).all()
    flux = tf.predict_multiband(**args, t_days=times, band=["r"]*2,
                                filters={"r": "sdss.r"}, y_kind="flux")
    assert np.isnan(flux).all()
