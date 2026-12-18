from __future__ import annotations

import numpy as np
import pytest

import transfit as tf
from transfit import api
from transfit.exceptions import NonPhysicalModelError
from transfit.models.csm import CSMModel


THETA = (5.0, 1.0, 1.0, 10000.0, 0.34, 2.0, 1.0, 5000.0)


def test_csm_nx100_ny1000_is_stable_against_twofold_refinement():
    model = CSMModel()
    baseline = model.calculate_light_curve(
        THETA, Nx=100, Ny=1000, t_max_days=40.0, return_full=True
    )
    refined = model.calculate_light_curve(
        THETA, Nx=200, Ny=2000, t_max_days=40.0, return_full=True
    )
    baseline_on_refined = np.interp(
        refined["t_day"], baseline["t_day"], baseline["L_bol"]
    )
    resolved = refined["L_bol"] > 1.0e-4 * np.max(refined["L_bol"])
    relative = np.abs(
        baseline_on_refined[resolved] / refined["L_bol"][resolved] - 1.0
    )
    assert np.quantile(relative, 0.95) < 0.05

    baseline_peak = int(np.argmax(baseline["L_bol"]))
    refined_peak = int(np.argmax(refined["L_bol"]))
    assert baseline["t_day"][baseline_peak] == pytest.approx(
        refined["t_day"][refined_peak], rel=0.01
    )
    assert baseline["L_bol"][baseline_peak] == pytest.approx(
        refined["L_bol"][refined_peak], rel=0.03
    )


def test_tau_mode_rejects_optically_thin_csm():
    thin = (4.93390298, 0.487128794, 1.94459766, 451983.422, 0.19533592,
            0.253202397, 0.796726885, 4651.12318)
    with pytest.raises(NonPhysicalModelError, match="optically thin"):
        CSMModel().calculate_light_curve(thin, Nx=20, Ny=40, t_max_days=150.0)


    with pytest.raises(ValueError, match="photosphere_mode"):
        CSMModel().calculate_light_curve(THETA, photosphere_mode="outer")


def test_public_api_accepts_csm_photosphere_mode_and_rejects_unknown_value():
    lc = tf.lightcurve_bol(
        model="csm",
        params={
            "M_ej": 5.0,
            "E_sn": 1.0,
            "M_csm": 1.0,
            "R_csm_out": 10000.0,
            "kappa": 0.34,
            "s": 2.0,
            "eps_sh": 1.0,
            "T_floor": 5000.0,
        },
        t_max_days=20.0,
        solver_kwargs={"Nx": 20, "Ny": 40, "photosphere_mode": "tau"},
    )
    assert np.all(np.diff(lc.t_days) > 0.0)

    reverse = tf.lightcurve_bol(
        model="csm",
        params={
            "M_ej": 5.0,
            "E_sn": 1.0,
            "M_csm": 1.0,
            "R_csm_out": 10000.0,
            "kappa": 0.34,
            "s": 2.0,
            "eps_sh": 1.0,
            "T_floor": 5000.0,
        },
        t_max_days=20.0,
        solver_kwargs={
            "Nx": 20,
            "Ny": 40,
            "photosphere_mode": "tau",
            "reverse_shock": True,
        },
    )
    assert np.max(reverse.Lbol) > np.max(lc.Lbol)

    with pytest.raises(ValueError, match="photosphere_mode"):
        tf.lightcurve_bol(
            model="csm",
            params={
                "M_ej": 5.0,
                "E_sn": 1.0,
                "M_csm": 1.0,
                "R_csm_out": 10000.0,
                "kappa": 0.34,
                "s": 2.0,
                "eps_sh": 1.0,
                "T_floor": 5000.0,
            },
            t_max_days=20.0,
            solver_kwargs={"photosphere_mode": "outer"},
        )

    with pytest.raises(TypeError, match="reverse_shock"):
        tf.lightcurve_bol(
            model="csm",
            params={
                "M_ej": 5.0,
                "E_sn": 1.0,
                "M_csm": 1.0,
                "R_csm_out": 10000.0,
                "kappa": 0.34,
                "s": 2.0,
                "eps_sh": 1.0,
                "T_floor": 5000.0,
            },
            t_max_days=20.0,
            solver_kwargs={"reverse_shock": "yes"},
        )


def test_optically_thin_csm_fit_sample_returns_minus_infinity(monkeypatch):
    def fake_run_sampler(*, sampler, lnprob, prior, sampler_kwargs):
        assert list(prior.param_names) == []
        sample = np.empty(0, dtype=float)
        assert lnprob(sample) == -np.inf
        return sample.reshape(1, 0), np.array([-np.inf]), {}, "fake"

    monkeypatch.setattr(api, "_run_sampler", fake_run_sampler)
    fixed = {
        "M_ej": 4.93390298,
        "E_sn": 0.487128794,
        "M_csm": 1.94459766,
        "R_csm_out": 451983.422,
        "kappa": 0.19533592,
        "s": 0.253202397,
        "eps_sh": 0.796726885,
        "t_shift": 0.0,
    }
    result = tf.fit_bol(
        data=tf.BolometricData(
            t_days=np.array([10.0, 20.0]),
            y=np.array([1.0e41, 1.0e41]),
            yerr=np.array([1.0e40, 1.0e40]),
        ),
        model="csm",
        fixed=fixed,
        sampler="emcee",
        model_kwargs={
            "t_max_days": 150.0,
            "solver_kwargs": {"Nx": 20, "Ny": 40},
        },
    )
    assert result.log_prob[0] == -np.inf


def test_tau_photosphere_does_not_sample_inactive_temperature_floor():
    model_kwargs, _ = api._split_fit_model_kwargs({}, model="csm")
    fixed = api._apply_multiband_csm_photosphere_defaults(
        model="csm",
        priors_model={},
        fixed_model={},
        model_kwargs=model_kwargs,
    )
    assert fixed["T_floor"] == pytest.approx(5000.0)

    with pytest.raises(ValueError, match="T_floor is inactive"):
        api._validate_csm_photosphere_fit_configuration(
            model="csm",
            priors={"T_floor": (3000.0, 10000.0)},
            model_kwargs=model_kwargs,
        )
