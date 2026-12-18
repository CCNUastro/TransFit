"""Fixed CSM grid with trajectory-integrated heating and direct cooling."""
import numpy as np
import pytest

import transfit as tf
from transfit.models import csm, csm_conservative

MODE = "conservative_source"
ENGINE = csm.CSMModel()


@pytest.mark.parametrize("radius,slope,reverse", [
    (1.e3, 2., False), (1.e5, 2., False), (1.e3, 0., False), (1.e3, 1.5, True)])
def test_energy_from_cells_and_luminosity_from_boundary(radius, slope, reverse):
    theta = (1., 1., 10., radius, .01*radius, .34, slope, 10., 1., 1., 5000.)
    d = ENGINE._calculate_variant(
        theta, solver_mode=MODE, reverse_shock=reverse, return_full=True,
        store_history=True, t_max_days=20000. if radius == 1.e5 else 1000.)
    i, sc, p = d["shock_end_index"], d["scales"], d["params"]
    assert (p["N_x"], p["N_t"]) == (100, 1000)
    assert len(d["t_s"]) == 1000 + d["extra_steps"] == 1001
    dt = np.diff(np.r_[d["initial_time_s"], d["t_s"]])
    assert np.all(dt > 0.)
    pre, post = d["interaction_e_hist"], d["cooling_e_hist"]
    np.testing.assert_array_equal(pre[-1], post[0])
    np.testing.assert_array_equal(post[0], d["exit_profile"]["e"])
    hist = np.vstack((pre[1:], post[1:]))
    assert np.min(hist) >= 0.
    np.testing.assert_array_equal(hist[:, 0], hist[:, 1])
    vol = 4.*np.pi/3.*np.diff(d["exit_profile"]["faces_cm"]**3)
    internal = (hist[:, 1:-1] @ vol)*sc["u0"]*d["expansion_factor"]**3
    surface = 4.*np.pi*d["R_out"]**2*csm.C_LIGHT*sc["u0"]*hist[:, -1]*sc["surface_flux_factor"]
    heat = np.cumsum(dt*d["L_sh_step_average"])
    np.testing.assert_allclose(internal, d["E_rad"], rtol=1.e-9, atol=heat[-1]*1.e-13)
    np.testing.assert_allclose(surface, d["L_surface"], rtol=1.e-10, atol=surface.max()*1.e-14)
    # CN uses a trapezoid. Negative-state retries use two BE half steps.
    cn = ~d["interaction_implicit_retry"]
    trap = .5*dt[:i+1]*(surface[:i+1]+np.r_[0., surface[:i]])
    esc = d["dE_escaped"][:i+1]
    np.testing.assert_allclose(esc[cn], trap[cn], atol=heat[-1]*1.e-12, rtol=1.e-10)
    du = np.diff(np.r_[0., internal[:i+1]])
    np.testing.assert_allclose(esc + du, dt[:i+1]*d["L_sh_step_average"][:i+1],
                               atol=heat[-1]*1.e-12, rtol=1.e-10)
    np.testing.assert_allclose(np.cumsum(d["dE_escaped"]), d["E_escaped"], rtol=1.e-12)
    np.testing.assert_allclose(internal + d["E_escaped"] + d["E_pdv"], heat,
                               atol=heat[-1]*1.e-11, rtol=1.e-10)
    assert np.all(np.diff(d["E_pdv"]) >= 0.)
    assert np.all(np.diff(d["E_escaped"]) >= 0.)
    np.testing.assert_array_equal(d["E_pdv"][:i+1], 0.)
    np.testing.assert_array_equal(d["L_sh_step_average"][i+1:], 0.)
    assert bool(np.any(d["L_reverse_shock"] > 0.)) == reverse
    h = d["handoff"]
    assert h["mapping"] == "direct"
    assert h["L_before_erg_s"] == d["L_bol"][i] == d["L_surface"][i]
    assert h["L_after_erg_s"] == pytest.approx(d["L_surface"][i], rel=1.e-12)
    np.testing.assert_array_equal(d["L_bol"], np.maximum(d["L_bol_diffusion"], 0.))
    if slope == 2.:
        # With the source below the surface a buried pulse can peak after
        # exit. Check continuity at the handoff and energy powering the tail.
        assert d["L_bol"][i+1] == pytest.approx(d["L_surface"][i], rel=1.e-5)
        assert d["E_escaped"][-1]-d["E_escaped"][i] <= d["E_rad"][i]*(1.+1.e-10)
        # Integrate the same physical shock using the independent Hermite
        # quadrature in the moving-shell solver.
        shell = ENGINE._calculate_variant(theta, solver_mode="moving_shell", return_full=True)
        assert heat[-1] == pytest.approx(shell["E_heat"][-1], rel=1.e-5)


def test_thin_wind_heating_integrates_swept_mass_independently_of_partition():
    theta = (1., 1., 10., 120., 100., .34, 2., 10., 1., .7, 5000.)
    full, short = [ENGINE._calculate_variant(
        theta, solver_mode=MODE, return_full=True, t_max_days=t) for t in (150., .001)]
    assert short["shock_end_index"] == len(short["t_s"]) - 1
    p = full["params"]
    shock = csm._solve_shock_ode(p)
    x, w = shock["x_sh_grid"], shock["w_sh_grid"]
    r = np.r_[1., x[(x > 1.) & (x < p["x_max"])], p["x_max"]]
    v = np.interp(r, x, w)*shock["scales"]["v_max"]
    # In a wind dm/dr is constant. Integrate v^2 analytically on each ODE segment.
    dm = p["M_csm"]*np.diff(r)/(p["x_max"]-1.)
    heat = .5*p["eps_sh"]*np.sum(dm*(v[1:]**2 + v[1:]*v[:-1] + v[:-1]**2)/3.)
    for d in (full, short):
        assert d["E_heat"][-1] == pytest.approx(heat, rel=1.e-11)


@pytest.mark.parametrize("photo", ["tau", "outer"])
def test_public_conservative_source_and_dark_epochs(photo):
    params = dict(M_ej=1., E_sn=1., M_csm=.1, R_csm_out=1000., kappa=.34, s=2.,
                  n=10., delta=1., eps_sh=1., T_floor=5000.)
    kwargs = dict(photosphere_mode=photo)
    theta = (1., 1., .1, 1000., 100., .34, 2., 10., 1., 1., 5000.)
    d = ENGINE.calculate_light_curve(theta, **kwargs, return_full=True)
    lc = tf.lightcurve_bol(model="csm", params=params, z=0., solver_kwargs=kwargs)
    np.testing.assert_allclose(lc.Lbol, d["L_bol"], rtol=1.e-12)
    flux = tf.predict_multiband(
        model="csm", params=dict(params, eps_sh=0.), z=.01, solver_kwargs=kwargs,
        t_days=np.array([.1, 1.]), filters={"g": "sdss.g"}, band=["g", "g"], y_kind="flux")
    np.testing.assert_array_equal(flux, 0.)


def test_cn_against_dense_solution_including_expansion_and_robin_face():
    # Check both CN regimes and the Rannacher switch independently of the
    # production tridiagonal solver, including its time-varying boundary.
    dt = np.array([.1, .12, .07, .19])
    a = np.array([1., 1., 1., 1.06, 1.2])
    beta = .3*a**2
    vol = np.array([1.1, .8, 1.6])
    face = np.array([.8, .6])
    dx, outer = .4, 1.2
    dep = (np.array([0,1,2]), np.array([0,1]), np.array([1,2]),
           np.array([.8, .5]), np.array([.2, .3]))
    history = np.zeros((5, 5))
    flags = np.zeros(2, dtype=bool)
    _, energy, flux, escape, work, _, retry = csm_conservative._diffuse(
        dt, a, vol, face, outer, beta, dx, dep, history, None, flags)
    assert not flags.any() and not retry.any()

    def matrix(scale):
        b = outer/(.3*scale**2+dx)
        return scale*np.array([[.8, -.8, 0.], [-.8, 1.4, -.6], [0., -.6, .6+b]])

    V = np.diag(vol)
    q = np.zeros(3)
    for k, step in enumerate(dt):
        if k == 2:
            for scale in ((a[k]+a[k+1])/2., a[k+1]):
                q = np.linalg.solve(V+.5*step*matrix(scale), V@q)
        else:
            source = ([.6,.2,0.], [0.,.2,.3], None, [0.,0.,0.])[k]
            q = np.linalg.solve(V+.5*step*matrix(a[k+1]),
                                (V-.5*step*matrix(a[k]))@q + source)
        np.testing.assert_allclose(history[k+1, 1:-1], q/a[k+1]**4, rtol=3.e-14)
        assert energy[k] == pytest.approx(vol@q/a[k+1], rel=1.e-14)
        assert flux[k] == pytest.approx(outer*q[-1]/(beta[k+1]+dx), rel=1.e-14)
    np.testing.assert_allclose(energy+np.cumsum(escape+work), [.8,1.3,1.3,1.3])


def test_tau_tracks_the_native_emitting_radius_and_samples_local_gradients():
    theta = (1., 1., .1, 1.e5, 1.e3, .34, 2., 10., 1., 1., 5000.)
    d = ENGINE._calculate_variant(theta, solver_mode=MODE, photosphere_mode="tau",
                                     return_full=True, store_history=True, t_max_days=20000.)
    s = d["scales"]
    below, above, tail = (d[key] for key in ("diffusion_phase", "shock_following_phase", "cooling_phase"))
    assert below.any() and above.any() and tail.any()
    np.testing.assert_allclose(d["luminosity_x"][below], s["x_diff_max"])
    np.testing.assert_allclose(d["luminosity_x"][above], d["x_sh"][above])
    np.testing.assert_allclose(d["R_ph"][below], s["R_diff"])
    np.testing.assert_allclose(d["R_ph"][above], d["params"]["R_in"]*d["x_sh"][above])
    np.testing.assert_array_equal(d["R_ph"][tail], d["R_out"][tail])
    np.testing.assert_array_equal(d["L_bol"][tail], d["L_surface"][tail])
    x = d["x_grid"]
    for k in np.flatnonzero(~tail):
        u = d["interaction_e_hist"][k+1]
        pos = d["luminosity_x"][k]
        faces = d["exit_profile"]["faces_cm"]/d["params"]["R_in"]
        lum = -s["L0"]*faces**(2.+d["params"]["s"])*np.diff(u)/np.diff(x)
        anchor = np.minimum(x[:-1], np.r_[x[0], x[:-2]+.01*(x[-1]-1.)])
        expected = np.interp(pos, anchor, lum)
        assert d["L_bol_diffusion"][k] == pytest.approx(expected, rel=1.e-8, abs=1.e-13*d["L_bol"].max())
    np.testing.assert_array_equal(d["L_bol"], np.maximum(d["L_bol_diffusion"], 0.))
    assert np.max(abs(d["L_bol_diffusion"]-d["L_surface"])) > .1*d["L_bol"].max()
    outer = ENGINE._calculate_variant(theta, solver_mode=MODE, photosphere_mode="outer",
                                        return_full=True, t_max_days=20000.)
    np.testing.assert_array_equal(outer["L_bol"], outer["L_surface"])


def test_default_keeps_stored_radiation_visible_until_and_after_exit():
    # Before the fix, switching from shock power to surface flux produced
    # a factor of 13.6 discontinuity at exit for this wind.
    theta = (1., 1., 10., 4.e4, 400., .34, 2., 10., 1., 1., 5000.)
    d = ENGINE.calculate_light_curve(theta, return_full=True, t_max_days=25000.)
    assert d["solver_mode"] == MODE
    j = np.argmin(abs(d["t_day"] - d["diffusion_boundary_crossing_day"]))
    i = d["shock_end_index"]
    assert d["t_day"][j] == pytest.approx(d["diffusion_boundary_crossing_day"])
    assert 0 < j < i < len(d["t_s"])-1
    np.testing.assert_array_equal(d["L_bol"], np.maximum(d["L_bol_diffusion"], 0.))
    assert d["L_bol"][i] > 10.*d["L_sh_heat"][i]
    assert d["L_bol"][i+1] == pytest.approx(d["L_bol"][i], rel=1.e-5)
    # The extra light between the events comes from the decline in stored energy.
    escaped = d["E_escaped"][i] - d["E_escaped"][j]
    heated = d["E_heat"][i] - d["E_heat"][j]
    assert escaped > heated
    assert escaped - heated == pytest.approx(d["E_rad"][j]-d["E_rad"][i], rel=1.e-10)
    bb = 4.*np.pi*csm.SIGMA_SB*d["R_ph"]**2*d["T_eff"]**4
    np.testing.assert_allclose(bb, d["L_bol"], rtol=1.e-12, atol=1.e-15*d["L_bol"].max())


def test_default_api_and_fit_use_the_same_source_and_keep_dark_epochs():
    from transfit import api

    params = dict(M_ej=1., E_sn=1., M_csm=.1, R_csm_out=1000., kappa=.34, s=2.,
                  n=10., delta=1., eps_sh=1., T_floor=5000.)
    theta = (1., 1., .1, 1000., 100., .34, 2., 10., 1., 1., 5000.)
    d = ENGINE._calculate_variant(theta, solver_mode=MODE, return_full=True)
    lc = tf.lightcurve_bol(model="csm", params=params, z=0.)
    np.testing.assert_array_equal(lc.Lbol, np.maximum(d["L_bol_diffusion"], 0.))
    np.testing.assert_array_equal(lc.Teff, d["T_eff"])
    opts, _ = api._split_fit_model_kwargs({}, model="csm")
    assert opts["solver_kwargs"] == dict(Nx=100, Ny=1000)
    dark = tf.predict_bol(model="csm", params=dict(params, eps_sh=0.), z=0., t_days=[.1, 1.])
    np.testing.assert_array_equal(dark, 0.)


@pytest.mark.parametrize("reverse", [False, True])
def test_narrow_massive_csm_has_no_artificial_starting_energy(reverse):
    theta = (1., 1., 10., 110., 100., .34, 2., 10., 1., 1., 5000.)
    d = ENGINE.calculate_light_curve(theta, reverse_shock=reverse, return_full=True)
    p, sc = d["params"], d["scales"]
    seed_mass = p["shell_initial_z"] * 4.*np.pi*sc["rho_0"]*p["R_in"]**3
    assert seed_mass <= 1.000001e-8*p["M_ej"]
    assert 0. < d["E_heat"][-1] < p["E_sn"]
    info = ENGINE.calculate_shock_diagnostics(theta)
    assert info["shock_end_day"] == pytest.approx(d["shock_end_day"], rel=1.e-12)
    assert info["R_csm_out_Rsun"] == pytest.approx(110.)


def test_plot_uses_shared_solver_without_changing_saved_settings():
    pytest.importorskip("matplotlib")
    from transfit.modules.plot import _plot_model_options

    saved = {"solver_kwargs": {"Nx": 100}}
    state = {"meta": {"model_kwargs": saved}}
    assert _plot_model_options(state, "csm", None) == saved
    assert "solver_mode" not in saved["solver_kwargs"]
    assert "solver_mode" not in _plot_model_options(state, "csm+ni", None)["solver_kwargs"]
    assert _plot_model_options(state, "csm", {}) == {}
    saved["solver_kwargs"]["solver_mode"] = MODE
    assert _plot_model_options(state, "csm", None)["solver_kwargs"] == {"Nx": 100}
    assert saved["solver_kwargs"]["solver_mode"] == MODE


def test_shift_moves_deposition_but_keeps_shock_power(monkeypatch):
    # A constant heat source sweeps from 2 to 6 across a stretched grid.
    # Its energy centroid must move by the buffer, including when a step
    # crosses several cell centers. The heating integral stays unchanged.
    x = np.array([1., 1.2, 1.5, 2.5, 4.8, 6.5, 9., 11.])
    def uniform(p, shock, partition, radius, unit, *, split_cells):
        edges = np.r_[2., partition[(partition > 2.) & (partition < 6.)], 6.]
        return (np.zeros(len(edges)-1, dtype=int), np.diff(edges), edges,
                np.ones(2*len(edges)-1))
    monkeypatch.setattr(csm_conservative, "_heat_segments", uniform)
    for buffer in (0., .1):
        _, lo, hi, heat, right = csm_conservative._deposition(
            {}, {}, x, np.array([2., 6.]), 1., buffer=buffer)
        assert heat.sum() == pytest.approx(4.)
        moment = np.dot(x[lo+1], heat-right) + np.dot(x[hi+1], right)
        assert moment/heat.sum() == pytest.approx(4.-buffer)
