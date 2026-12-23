import numpy as np
import pytest

import transfit as tf
from transfit.api import _get_engine, _split_fit_model_kwargs


@pytest.fixture(params=["csm+ni", "ia_csm"])
def model(request):
    return request.param


def params(model):
    return dict(zip(tf.model_param_names(model), _get_engine(model)._warmup_theta))


@pytest.mark.parametrize("mode", ["moving", "inner"])
def test_injection_and_energy(model, mode):
    engine = _get_engine(model)
    state = engine.calculate_light_curve(engine._warmup_theta, ni_injection=mode, return_full=True)
    active = state["shock_active"]
    assert active.any() and (~active).any()
    ejecta = state["L_ni_ejecta"]
    assert not state["L_ni_direct"].any()
    np.testing.assert_array_equal(state["L_ni_injected"], ejecta)
    assert np.sum(state["dE_ni_injected"][~active]) > 0.
    np.testing.assert_array_equal(state["L_bol"][~active], state["L_surface"][~active])
    if mode == "inner":
        np.testing.assert_array_equal(state["L_bol"], state["L_surface"])
    else:
        i = state["shock_end_index"]
        assert state["ni_source_x"][i] > 1.
        assert np.all(state["ni_source_x"][i:] == state["ni_source_x"][i])
        assert abs(state["L_bol"][i+1]/state["L_bol"][i]-1.) < 1.e-6
    energy = state["E_heat"] + np.cumsum(state["dE_ni_injected"])
    residual = state["E_rad"] + state["E_escaped"] + state["E_pdv"] - energy
    assert np.max(np.abs(residual)) < 1.e-8 * energy[-1]


@pytest.mark.parametrize("mode", ["moving", "inner"])
def test_forward_and_prediction(model, mode):
    solver = {"ni_injection": mode}
    kwargs = dict(model=model, params=params(model), z=.02, solver_kwargs=solver)
    bol = tf.lightcurve_bol(**kwargs)
    phot = dict(filters={"g": "sdss.g"}, y_kind="flux")
    lc = tf.lightcurve_multiband(**kwargs, **phot, bands=["g"])
    np.testing.assert_array_equal(lc.t_days, bol.t_days)
    times = bol.t_days[::40]
    np.testing.assert_allclose(tf.predict_bol(**kwargs, t_days=times), bol.Lbol[::40])
    band = np.repeat("g", len(times))
    y = tf.predict_multiband(**kwargs, **phot, t_days=times, band=band)
    np.testing.assert_allclose(y, lc.y["g"][::40], atol=0.)
    options, _ = _split_fit_model_kwargs({"solver_kwargs": solver}, model)
    assert options["solver_kwargs"]["ni_injection"] == mode


def test_default_and_options(model):
    args = dict(model=model, params=params(model), z=0.)
    default = tf.lightcurve_bol(**args)
    moving = tf.lightcurve_bol(**args, solver_kwargs={"ni_injection": "moving"})
    inner = tf.lightcurve_bol(**args, solver_kwargs={"ni_injection": "inner"})
    np.testing.assert_array_equal(default.Lbol, moving.Lbol)
    assert not np.allclose(moving.Lbol, inner.Lbol)
    with pytest.raises(ValueError, match="ni_injection"):
        tf.lightcurve_bol(**args, solver_kwargs={"ni_injection": "unknown"})


def test_staged_model_removed():
    with pytest.raises(ValueError):
        tf.model_param_names("nickel_csm_staged")
