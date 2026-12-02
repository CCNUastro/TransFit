import numpy as np
import pytest
from scipy.integrate import quad

import transfit as tf
import transfit.api as api
from transfit.constants import DAY, M_SUN, PI, R_SUN, SIGMA_SB
from transfit.models.csm import _compute_csm_scales, _f_rho_ej
from transfit.models.csm_ni import CSMNiModel
from transfit.models.ia_csm import IaCSMModel
from transfit.models.nickel import NickelModel


OPTIONS = {"Nx": 32, "Ny": 200}
THETA = IaCSMModel._warmup_theta
PARAMS = dict(zip(tf.model_param_names("csm+ni"), THETA))


@pytest.mark.parametrize("profile", ["uniform", "broken_power_law", "exponential"])
def test_ejecta_and_shock_use_the_same_main_branch_density(profile):
    mej, esn, mni, fni, mcsm, rin, rout, kej, kcsm, kg, s, efs, ers, tfloor = THETA
    params = dict(M_ej=mej*M_SUN, E_sn=esn*1.e51, M_csm=mcsm*M_SUN,
                  R_in=rin*R_SUN, R_csm=rout*R_SUN, x_max=rout/rin, kappa=kcsm,
                  s=s, n=10., delta_inner=0., photosphere_mode="outer", density_profile=profile)
    scales = _compute_csm_scales(params)
    v_max = scales["v_max"]

    def dm_dq(q):
        rho = scales["rho_ej_tr"] * _f_rho_ej(q, 1., params, scales)
        return 4. * PI * params["R_in"]**3 * q**2 * rho

    points = [1./3.] if profile == "broken_power_law" else None
    assert quad(dm_dq, 1.e-4, 1., points=points)[0] == pytest.approx(params["M_ej"], rel=1.e-10)
    energy = quad(lambda q: 0.5 * (q*v_max)**2 * dm_dq(q), 1.e-4, 1., points=points)[0]
    assert energy == pytest.approx(params["E_sn"], rel=1.e-10)

    combined = CSMNiModel().calculate_light_curve(
        THETA, **OPTIONS, t_max_days=60., density_profile=profile, return_full=True,
    )
    initial_radius = 0.01 if profile == "exponential" else 10.
    nickel = NickelModel().calculate_transport(
        (mej, np.sqrt(2.*params["E_sn"]/params["M_ej"])/1.e9, 0., mni, initial_radius,
         fni, kej, kg, tfloor, 0., 10.),
        **OPTIONS, t_max_days=60., density_profile=profile,
    )
    np.testing.assert_allclose(
        combined["L_ni_ejecta"], np.interp(combined["t_s"], nickel.t_s, nickel.Lbol, left=0.),
        rtol=1.e-14,
    )
    assert combined["shock_start_day"] == pytest.approx((rin-initial_radius)*R_SUN/v_max/DAY)
    contact = np.flatnonzero(combined["shock_active"])[0]
    assert np.all(combined["L_sh_heat"][:contact] == 0.)
    assert np.any(combined["L_fs"] > 0.) and np.any(combined["L_rs"] > 0.)
    assert np.max(np.abs(combined["relative_energy_residual"])) < 1.e-12


@pytest.mark.parametrize("alias", ["csm+ni", "csm_ni"])
def test_ia_alias_matches_exponential_bolometric_and_multiband(alias):
    base = dict(params=PARAMS, z=.01)
    exp = {**OPTIONS, "density_profile": "e"}
    ia = tf.lightcurve_bol(model="ia_csm", **base, solver_kwargs=OPTIONS)
    other = tf.lightcurve_bol(model=alias, **base, solver_kwargs=exp)
    for field in ("t_days", "Lbol", "Teff", "Rph"):
        np.testing.assert_array_equal(getattr(ia, field), getattr(other, field))

    photometry = dict(t_days=[5., 20.], band=["B", "r"], y_kind="mag",
                      filters={"B": "johnson_cousins.B", "r": "sdss.r"})
    ia_mag = tf.predict_multiband(model="ia_csm", **base, **photometry, solver_kwargs=OPTIONS)
    exp_mag = tf.predict_multiband(model=alias, **base, **photometry, solver_kwargs=exp)
    assert np.isfinite(ia_mag).all()
    np.testing.assert_array_equal(ia_mag, exp_mag)
    with pytest.raises(ValueError, match="ia_csm requires"):
        tf.lightcurve_bol(model="ia_csm", **base, solver_kwargs={"density_profile": "bpl"})


def test_combined_model_uses_outer_radius_for_blackbody_until_temperature_floor():
    state = IaCSMModel().calculate_light_curve(
        THETA, **OPTIONS, t_max_days=100., return_full=True,
    )
    luminosity = state["L_bol"]
    outer_radius = state["R_out"]
    floor = THETA[-1]
    outer_temperature = (luminosity / (4. * PI * SIGMA_SB * outer_radius**2))**0.25
    hot = outer_temperature > floor
    cold = outer_temperature < floor
    assert np.any(hot) and np.any(cold)
    np.testing.assert_allclose(state["R_ph"][hot], outer_radius[hot])
    np.testing.assert_allclose(state["T_eff"][hot], outer_temperature[hot])
    np.testing.assert_array_equal(state["T_eff"][cold], floor)
    assert np.all(state["R_ph"][cold] < outer_radius[cold])
    np.testing.assert_allclose(
        4. * PI * SIGMA_SB * state["R_ph"]**2 * state["T_eff"]**4, luminosity,
        rtol=1.e-12, atol=0.,
    )


def test_public_fit_enforces_main_branch_nickel_mass_coordinate(monkeypatch):
    time = np.array([5., 10., 20.])
    fixed = {key: value for key, value in PARAMS.items() if key not in {"f_ni", "T_floor"}}
    fixed["t_shift"] = 0.
    solver = {**OPTIONS, "density_profile": "exp"}
    light = tf.predict_bol(model="ia_csm", params=PARAMS, t_days=time, z=0., solver_kwargs=OPTIONS)
    data = tf.BolometricData(t_days=time, y=light, yerr=.05*light)
    fit = dict(model="csm_ni", data=data, z=0., fixed=fixed,
               model_kwargs={"solver_kwargs": solver})
    with pytest.raises(ValueError, match="No physical nickel mixing"):
        tf.fit_bol(**fit, priors={"f_ni": (.1, .2)})

    def probe_likelihood(*, lnprob, **kwargs):
        assert lnprob(np.array([.2])) == -np.inf
        valid = np.array([.8])
        log_prob = lnprob(valid)
        assert np.isfinite(log_prob)
        return valid.reshape(1, 1), np.array([log_prob]), {}, "probe"

    monkeypatch.setattr(api, "_run_sampler", probe_likelihood)
    result = tf.fit_bol(**fit, priors={"f_ni": (.1, .95)})
    assert result.best_params_raw["f_ni"] == .8
