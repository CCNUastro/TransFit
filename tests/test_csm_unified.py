"""End-to-end checks of the three public interaction models."""
import numpy as np
import pytest
from astropy.cosmology import Planck15

import transfit as tf
from transfit import api
from transfit.constants import C_LIGHT, H_PLANCK, K_BOLTZ
from transfit.models.csm import SIGMA_SB
from transfit.models.csm_ni import CSMNiModel

MODELS = ("csm", "csm+ni", "ia_csm")
WAVELENGTHS = {"g": 4770., "r": 6231., "i": 7625.}
FILTERS = {band: {"lambda_eff_A": wave} for band, wave in WAVELENGTHS.items()}


def parameters(model):
    ia = model == "ia_csm"
    p = dict(M_ej=1.4 if ia else 5., E_sn=1.2 if ia else 1., M_csm=.2, R_csm_out=1.e4)
    if model == "csm":
        return dict(p, kappa=.2, eps_sh=.5)
    return dict(p, M_ni=.6 if ia else .1, f_ni=.8 if ia else .5, R_csm_in=100.,
                kappa_ej=.1, kappa_csm=.2, kappa_gamma=.03, eps_fs=.5, eps_rs=.5 if ia else 0.)


@pytest.mark.parametrize("model", MODELS)
def test_shared_state_and_blackbody(model):
    z = .02
    args = dict(model=model, params=parameters(model), z=z, t_max_days=200.)
    bol = tf.lightcurve_bol(**args)
    photo = tf.lightcurve_multiband(**args, filters=FILTERS, bands=list(FILTERS), y_kind="flux")
    np.testing.assert_array_equal(photo.t_days, bol.t_days)
    np.testing.assert_allclose(4*np.pi*SIGMA_SB*bol.Rph**2*bol.Teff**4, bol.Lbol,
                               rtol=2.e-12, atol=1.e-240)
    dl = Planck15.luminosity_distance(z).to_value("cm")
    idx = np.searchsorted(bol.t_days, [2., 5., 10., 20., 60., 120.])
    t = bol.t_days[idx]
    np.testing.assert_allclose(tf.predict_bol(**args, t_days=t), bol.Lbol[idx], rtol=1.e-12)
    for band, wave in WAVELENGTHS.items():
        nu = C_LIGHT*(1.+z)/(wave*1.e-8)
        with np.errstate(over="ignore"):
            planck = 2*H_PLANCK*nu**3/C_LIGHT**2 / np.expm1(H_PLANCK*nu/(K_BOLTZ*bol.Teff[idx]))
        expected = (1.+z)*np.pi*(bol.Rph[idx]/dl)**2*planck
        np.testing.assert_allclose(photo.y[band][idx], expected, rtol=1.e-11)
        kwargs = dict(args, filters=FILTERS, t_days=t, band=[band]*len(t))
        flux = tf.predict_multiband(**kwargs, y_kind="flux")
        mag = tf.predict_multiband(**kwargs, y_kind="mag")
        np.testing.assert_allclose(flux, expected, rtol=1.e-11)
        positive = expected > 0.
        assert np.all(np.isnan(mag[~positive]))
        np.testing.assert_allclose(mag[positive], -2.5*np.log10(expected[positive]/3.631e-20),
                                   rtol=0., atol=1.e-8)


@pytest.mark.parametrize("model", MODELS)
def test_no_public_transport_switch(model):
    for key in ("solver_mode", "boundary_buffer_fraction", "cooling_mapping"):
        with pytest.raises(KeyError, match=key):
            api._split_fit_model_kwargs({"solver_kwargs": {key: "fld"}}, model=model)
        with pytest.raises(KeyError, match=key):
            tf.lightcurve_bol(model=model, params=parameters(model), z=0., solver_kwargs={key: "fld"})


@pytest.mark.parametrize("model", MODELS)
def test_fit_uses_same_source_in_both_observables(model, monkeypatch):
    params = parameters(model)
    fixed = dict(params, t_shift=0., s=2.)
    fixed.pop("M_csm")
    args = dict(model=model, z=.02, fixed=fixed, priors={"M_csm": (.1, .4)},
                model_kwargs={"t_max_days": 200.})
    times = np.array([3., 8., 20., 50.])
    prediction = dict(model=model, params=params, z=.02, t_days=times, t_max_days=200.)
    bands = np.array(["g", "r", "i", "g"])
    light = tf.predict_bol(**prediction)
    mag = tf.predict_multiband(**prediction, band=bands, filters=FILTERS, y_kind="mag")

    def probe(*, lnprob, prior, **kwargs):
        assert list(prior.param_names) == ["M_csm"]
        value = lnprob(np.array([.2]))
        assert np.isfinite(value) and value > lnprob(np.array([.35]))
        return np.array([[.2]]), np.array([value]), {}, "probe"

    monkeypatch.setattr(api, "_run_sampler", probe)
    tf.fit_bol(**args, data=tf.BolometricData(times, light, .05*light))
    tf.fit_multiband(**args, filters=FILTERS, y_kind="mag",
                     data=tf.MultiBandData(times, bands, mag, np.full(4, .05)))


def test_no_shock_heating_still_transports_radioactive_power():
    theta = list(CSMNiModel._warmup_theta)
    theta[11] = theta[12] = 0.
    state = CSMNiModel().calculate_light_curve(theta, return_full=True)
    assert state["E_injected"][-1] > 0.
    np.testing.assert_allclose(state["E_injected"], np.cumsum(state["dE_ni_injected"]), rtol=1.e-12)
    np.testing.assert_array_equal(state["E_heat"], 0.)


@pytest.mark.parametrize("model", MODELS)
def test_heat_stays_in_diffusion_through_shock_exit(model):
    params = dict(parameters(model), R_csm_out=1.e5)
    theta = api._resolve_forward_params(model, params=params, allow_missing_tfloor=True)
    if model == "csm":
        theta = (*theta[:4], 100., *theta[4:])
    d = api._get_engine(model).calculate_light_curve(theta, return_full=True, t_max_days=200.)
    i = d["shock_end_index"]
    follow = d["shock_following_phase"]
    assert follow.any() and follow[i]
    x = d["x_grid"]
    np.testing.assert_allclose(d["shock_source_x"][:i+1],
                               np.maximum(1., d["x_sh"][:i+1]-.01*(x[-1]-1.)))
    np.testing.assert_allclose(d["luminosity_x"][follow], d["x_sh"][follow])
    assert np.all(d["L_sh_heat"][follow] > 0.)
    np.testing.assert_array_equal(d["L_sh_heat"][i+1:], 0.)
    if model != "csm":
        np.testing.assert_array_equal(d["L_ni_direct"][:i+1], 0.)
        np.testing.assert_array_equal(d["L_ni_injected"][:i+1], d["L_ni_ejecta"][:i+1])
        np.testing.assert_array_equal(d["L_ni_direct"][i+1:], 0.)
        np.testing.assert_array_equal(d["L_ni_injected"][i+1:], d["L_ni_ejecta"][i+1:])
        np.testing.assert_array_equal(d["ni_source_x"][i:], d["ni_source_x"][i])
    expected = np.maximum(d["L_bol_diffusion"], 0.) + d.get("L_ni_direct", 0.)
    np.testing.assert_array_equal(d["L_bol"], expected)
    assert not np.allclose(d["L_bol"][follow], d["L_sh_heat"][follow])
    assert not np.allclose(d["L_bol"][:i], d["L_surface"][:i])
    np.testing.assert_array_equal(d["L_bol_diffusion"][i:], d["L_surface"][i:])
    public = tf.lightcurve_bol(model=model, params=params, z=0., t_max_days=200.)
    np.testing.assert_array_equal(public.Lbol, expected)


@pytest.mark.parametrize("model", MODELS)
def test_optional_surface_luminosity(model, monkeypatch):
    args = dict(model=model, params=parameters(model), z=.02)
    default = tf.lightcurve_bol(**args)
    assert not hasattr(default, "L_surface")
    engine = api._get_engine(model)
    solve = engine.calculate_light_curve
    states = []

    def capture(*args, **kwargs):
        state = solve(*args, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(engine, "calculate_light_curve", capture)
    lc = tf.lightcurve_bol(**args, include_surface=True)
    assert isinstance(lc, tf.BolometricLC)
    assert len(states) == 1
    for field, values in vars(default).items():
        np.testing.assert_array_equal(getattr(lc, field), values)
    np.testing.assert_array_equal(lc.L_surface, states[0]["L_surface"])
    assert lc.L_surface.shape == lc.t_days.shape
    assert np.any(lc.L_surface != lc.Lbol)
    end = states[0]["shock_end_index"]
    np.testing.assert_array_equal(lc.L_surface[end:], lc.Lbol[end:])


def test_surface_only_available_for_csm():
    with pytest.raises(ValueError, match="include_surface"):
        tf.lightcurve_bol(model="nickel", include_surface=True)
