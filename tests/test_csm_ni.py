import numpy as np
import pytest
from scipy.integrate import quad

import transfit as tf
import transfit.api as api
from transfit.constants import DAY, M_SUN, PI, R_SUN
from transfit.models.csm_conservative import solve_source
from transfit.models.csm import SIGMA_SB, _compute_csm_scales, _f_rho_ej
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
                  s=s, n=10., delta_inner=0., photosphere_mode="tau", density_profile=profile)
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


def test_combined_model_uses_csm_photosphere_for_blackbody():
    state = IaCSMModel().calculate_light_curve(
        THETA, **OPTIONS, t_max_days=100., return_full=True,
    )
    radius = state["R_ph"]
    diffusion = state["diffusion_phase"]
    following = state["shock_following_phase"]
    cooling = state["cooling_phase"]
    assert np.any(diffusion) and np.any(following) and np.any(cooling)
    np.testing.assert_array_equal(radius[diffusion], state["scales"]["R_diff"])
    assert np.all(radius[diffusion] < state["R_out"][diffusion])
    np.testing.assert_array_equal(radius[following], state["R_sh"][following])
    np.testing.assert_array_equal(radius[cooling], state["R_out"][cooling])
    np.testing.assert_allclose(
        4. * PI * SIGMA_SB * radius**2 * state["T_eff"]**4, state["L_bol"],
        rtol=1.e-12, atol=0.,
    )
    public = tf.lightcurve_bol(
        model="ia_csm", params=PARAMS, z=0., t_max_days=100.,
        solver_kwargs=OPTIONS,
    )
    np.testing.assert_array_equal(public.Rph, radius)

    photometry = dict(
        model="ia_csm", z=.01, t_days=[5., 80.], band=["B", "r"], y_kind="mag",
        filters={"B": "johnson_cousins.B", "r": "sdss.r"}, solver_kwargs=OPTIONS,
    )
    baseline = tf.predict_multiband(params=PARAMS, **photometry)
    changed_floor = tf.predict_multiband(params={**PARAMS, "T_floor": 9000.}, **photometry)
    np.testing.assert_array_equal(changed_floor, baseline)


@pytest.mark.parametrize("model", ["csm+ni", "ia_csm"])
def test_combined_model_has_no_photosphere_mode_option(model):
    with pytest.raises(KeyError, match="photosphere_mode"):
        tf.lightcurve_bol(
            model=model, params=PARAMS, z=0., solver_kwargs={"photosphere_mode": "outer"},
        )


def test_nickel_follows_shock_deposition_then_stays_at_the_terminal_comoving_position():
    state = IaCSMModel().calculate_light_curve(
        THETA, **OPTIONS, t_max_days=60., return_full=True, store_history=True,
    )
    exit_index = np.flatnonzero(state["shock_active"])[-1]
    assert state["t_day"][exit_index] == state["shock_end_day"]
    initial_profile = state["interaction_e_hist"][-1]
    assert np.ptp(initial_profile) > 0.
    np.testing.assert_array_equal(initial_profile, state["cooling_e_hist"][0])
    np.testing.assert_array_equal(initial_profile, state["exit_profile"]["e"])
    after_exit = slice(exit_index + 1, None)
    ni = state["L_ni_ejecta"]
    np.testing.assert_array_equal(state["L_ni_injected"], ni)
    assert np.all(state["L_ni_direct"] == 0.)
    assert np.all(state["L_sh_heat"][after_exit] == 0.)
    assert state["E_injected"][-1] > state["E_injected"][exit_index]
    np.testing.assert_array_equal(state["ni_source_x"], state["shock_source_x"])
    np.testing.assert_array_equal(state["L_bol"], np.maximum(state["L_bol_diffusion"], 0.))
    np.testing.assert_allclose(state["L_bol"][exit_index+1], state["L_bol"][exit_index], rtol=1.e-6)
    dt = np.diff(np.r_[state["initial_time_s"], state["t_s"]])
    np.testing.assert_allclose(state["dE_ni_injected"][1:exit_index+1],
        .5*(ni[:exit_index]+ni[1:exit_index+1])*dt[1:exit_index+1], rtol=1.e-8)
    pure = solve_source(state["params"], THETA, True, initial_ejecta_radius=.01*R_SUN)
    np.testing.assert_allclose(state["E_injected"], pure["E_heat"] +
                               np.cumsum(state["dE_ni_injected"]), rtol=1.e-12)

    times, luminosity, temperature, radius = IaCSMModel().calculate_light_curve(
        THETA, **OPTIONS, t_max_days=60.,
    )
    np.testing.assert_array_equal(times, state["t_s"])
    np.testing.assert_allclose(luminosity, state["L_bol"], rtol=2e-14, atol=0.)
    np.testing.assert_allclose(temperature, state["T_eff"], rtol=2e-14, atol=0.)
    np.testing.assert_array_equal(radius, state["R_ph"])


def test_combined_model_matches_pure_csm_with_matched_inputs_and_zero_nickel():
    theta = (*THETA[:2], 0., *THETA[3:])
    combined = IaCSMModel().calculate_light_curve(
        theta, **OPTIONS, t_max_days=60., return_full=True,
    )
    params = combined["params"]
    # Match the CSM profile, dynamics, and time origin before comparing the
    # zero-input limit with the unforced pure CSM transport path.
    pure = solve_source(params, theta, True, initial_ejecta_radius=.01 * R_SUN)
    assert np.all(combined["L_ni_ejecta"] == 0.)
    # The combined model centers the interaction flux in time. The pure
    # solver reports endpoint fluxes, but the physical transport is identical.
    for field in ("t_s", "E_rad", "luminosity_x", "L_surface", "R_ph", "R_out", "E_escaped"):
        np.testing.assert_array_equal(combined[field], pure[field])
    i = combined["shock_end_index"]
    for field in ("T_eff", "L_bol"):
        np.testing.assert_array_equal(combined[field][i:], pure[field][i:])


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


def test_moving_midpoint_flux_late_decline():
    # SN 2025wiu moving fit, rounded. Endpoint flux used to alternate by ~2%.
    theta = (13.735, 1.826, .488, .0469, .389, 213.91, 1193000., .1, .2, .025,
             2.99, .274, 0., 1000., 0., 10.)
    state = CSMNiModel().calculate_light_curve(
        theta, density_profile="broken_power_law",
        nickel_R0=1., t_max_days=150./1.047, shock_rk_dx=theta[6]/theta[5]/5000.,
        Nx=100, Ny=1000, return_full=True,
    )
    t = state["t_day"]
    window = (t > 76.03) & (t < 118.03)
    t, luminosity = t[window], state["L_bol"][window]
    assert len(t) >= 25
    weight = np.diff(t)[:-1] / (t[2:] - t[:-2])
    linear = luminosity[:-2] + weight*(luminosity[2:] - luminosity[:-2])
    assert np.max(np.abs(linear/luminosity[1:-1] - 1.)) < .0015
    assert np.all(np.diff(luminosity[t > 90.]) < 0.)


@pytest.mark.parametrize("profile", ["uniform", "broken_power_law", "exponential"])
def test_inner_ni_before_contact_and_no_shock_leakage(profile):
    theta = [5., .2, .1, 1., .2, 9900., 29800., .1, .2, .03, 2., .5, .2, 5000.]
    options = dict(density_profile=profile, nickel_R0=1., return_full=True,
                   store_history=True, Nx=100, Ny=1000, t_max_days=150.)
    engine = CSMNiModel()
    d = engine.calculate_light_curve(theta, **options)
    j = np.flatnonzero(d["shock_active"])[0]
    assert d["initial_time_s"] == 0.
    assert 0 < j < d["shock_end_index"]
    assert d["t_day"][j] == d["shock_start_day"]
    assert np.all(np.diff(d["t_day"]) > 0.)
    assert len(d["t_day"]) == 1000 + d["extra_steps"]
    np.testing.assert_array_equal(d["pre_contact"], d["t_day"] < d["shock_start_day"])
    np.testing.assert_array_equal(d["ni_source_x"][:j+1], 1.)
    np.testing.assert_array_equal(d["L_sh_heat"][:j], 0.)
    np.testing.assert_array_equal(d["E_heat"][:j+1], 0.)
    assert d["E_heat"][j+1] > 0.
    assert d["E_rad"][j] > 0. and d["E_escaped"][j] > 0.
    dt = np.diff(np.r_[0., d["t_s"][:j+1]])
    ni = np.r_[0., d["L_ni_ejecta"][:j+1]]
    injected = np.cumsum(.5*(ni[:-1]+ni[1:])*dt)
    np.testing.assert_allclose(d["E_rad"][:j+1]+d["E_escaped"][:j+1], injected, rtol=1.e-11)

    # Neither the contact sample nor earlier times can see future shock heating.
    no_shock = theta.copy()
    no_shock[11:13] = [0., 0.]
    ni_only = engine.calculate_light_curve(no_shock, **options)
    np.testing.assert_array_equal(d["L_bol"][:j+1], ni_only["L_bol"][:j+1])
    np.testing.assert_array_equal(d["interaction_e_hist"][:j+2],
                                  ni_only["interaction_e_hist"][:j+2])
    theta[2] = 0.
    shock_only = engine.calculate_light_curve(theta, **options)
    np.testing.assert_array_equal(shock_only["L_bol"][:j+1], 0.)
    np.testing.assert_array_equal(shock_only["E_injected"][:j+1], 0.)


def test_public_precontact_predictions_use_diffused_light():
    params = dict(M_ej=5., E_sn=.2, M_ni=.1, f_ni=1., M_csm=.2, R_csm_in=9900.,
                  R_csm_out=29800., s=2., kappa_ej=.1, kappa_csm=.2, kappa_gamma=.03,
                  eps_fs=.5, eps_rs=.2, T_floor=5000.)
    args = dict(model="csm+ni", params=params, z=0.01, t_max_days=150.,
                solver_kwargs=dict(nickel_R0=1., density_profile="uniform"))
    # Contact is later than day 30 in the rest frame.
    t = np.array([10., 20.])
    bol = tf.predict_bol(**args, t_days=t)
    flux = tf.predict_multiband(**args, t_days=t, band=["r", "r"],
                                filters={"r": "sdss.r"}, y_kind="flux")
    for values in (bol, flux):
        assert np.all(np.isfinite(values) & (values > 0.))
    assert np.isnan(tf.predict_bol(**args, t_days=[-1.])[0])
