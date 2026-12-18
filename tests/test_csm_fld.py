"""FLD invariants checked independently of the solver's cumulative ledger."""
import numpy as np
import pytest

import transfit as tf
from transfit.models import csm, csm_fld


def test_limits_jacobian_and_vacuum():
    for tau in (1.e-9, .01, 1., 1.e3):
        left, right, g = 1.2, .4, 2.1
        f, gl, gr, frac = csm_fld._face(left, right, tau, g)
        assert 0. < frac < 1.
        assert f == pytest.approx(3.*g*tau*left*frac)
        assert f == pytest.approx(gl*left - gr*right)
        assert csm_fld._face(right, left, tau, g)[0] == pytest.approx(-f)
        eps = 1.e-5
        def flux(x, y):
            return csm_fld._face(x, y, tau, g)[0]
        assert (flux(left+eps, right)-flux(left-eps, right))/(2*eps) == pytest.approx(gl)
        assert (flux(left, right-eps)-flux(left, right+eps))/(2*eps) == pytest.approx(gr)
        z = csm_fld._surface_ratio(tau)
        r = (1.-z)/tau
        assert z == pytest.approx((2.+r)*r/(6.+3.*r+r*r), rel=1.e-10)
    assert csm_fld._face(0., 0., 1., 1.)[0] == 0.
    assert csm_fld._face(.7, .7, 1., 1.)[0] == 0.
    assert csm_fld._face(2., 1., 1.e7, 1.)[0] == pytest.approx(1.)
    assert csm_fld._face(1., 0., 1.e-8, 1.)[3] == pytest.approx(1.)


def test_implicit_stage_satisfies_local_fld_equation():
    # The middle source sends radiation in both directions.
    q = np.zeros(5)
    v = np.array([.5, .8, 1., .9, 1.2])
    tau = np.array([.002, 40., 1., .06])
    g = np.array([20., .1, 1.5, 4.])
    rhs = np.array([.05, .1, .8, .07, .03])
    h, a, outer = .42, 1.6, 3.
    it = csm_fld._stage(rhs, np.ones(5), q, v, g, tau, a, outer, h, np.empty(5))
    assert it > 0 and q.min() >= 0.
    R = a*a*abs(np.diff(q))/(tau*np.maximum(q[:-1], q[1:]))
    face = -3.*g*np.diff(q)*(2.+R)/(6.+3.*R+R**2)
    assert face[1] < 0. < face[2]
    np.testing.assert_allclose(v*q+h*np.diff(np.r_[0., face, outer*q[-1]]), rhs, rtol=1.e-10)


@pytest.mark.parametrize("mass,radius,slope,reverse", [
    (.03, 1.e5, 2., False), (10., 4.e4, 2., False), (.1, 1.e3, 1.5, True),
    (1., 1.e3, 0., False)])
def test_surface_energy_and_budget(mass, radius, slope, reverse):
    theta = (1., 1., mass, radius, .01*radius, .34, slope, 10., 1., 1., 5000.)
    model = csm.CSMModel()
    opts = dict(return_full=True, t_max_days=20000., reverse_shock=reverse)
    old = model.calculate_light_curve(theta, **opts)
    d = model._calculate_variant(theta, solver_mode="fld", store_history=True, **opts)
    assert old["solver_mode"] == "conservative_source" and d["solver_mode"] == "fld"
    for key in ("t_s", "x_sh", "v_sh", "R_ph"):
        np.testing.assert_array_equal(d[key], old[key])
    # FLD retains the undisplaced source, so Simpson subintervals split at
    # different nodes even though the integrated shock power is the same.
    for key in ("L_sh_step_average", "E_heat"):
        np.testing.assert_allclose(d[key], old[key], rtol=1.e-9)
    pre, post = d["interaction_e_hist"], d["cooling_e_hist"]
    np.testing.assert_array_equal(pre[-1], post[0])
    np.testing.assert_array_equal(post[0], d["exit_profile"]["e"])
    hist = np.vstack((pre[1:], post[1:]))*d["scales"]["u0"]
    assert np.isfinite(hist).all() and hist.min() >= 0.
    vol = (4.*np.pi/3.)*np.diff(d["exit_profile"]["faces_cm"]**3)
    internal = (hist[:, 1:-1] @ vol)*d["expansion_factor"]**3
    lum = 4.*np.pi*d["R_out"]**2*csm.C_LIGHT*hist[:, -1]
    np.testing.assert_allclose(lum, d["L_bol"], rtol=2.e-12, atol=lum.max()*1.e-14)
    np.testing.assert_array_equal(d["L_bol"], d["L_surface"])
    np.testing.assert_allclose(internal, d["E_rad"], rtol=1.e-9, atol=d["E_heat"][-1]*1.e-12)
    dt = np.diff(np.r_[d["initial_time_s"], d["t_s"]])
    heat = np.cumsum(dt*d["L_sh_step_average"])
    np.testing.assert_allclose(internal+np.cumsum(d["dE_escaped"])+d["E_pdv"], heat,
                               rtol=1.e-10, atol=heat[-1]*1.e-11)
    assert 0. <= d["fld_max_flux_fraction"].min() <= d["fld_max_flux_fraction"].max() <= 1.
    assert np.all(d["fld_iterations"] >= d["fld_substeps"])
    assert np.all(d["dE_escaped"] >= 0.) and np.all(np.diff(d["E_pdv"]) >= 0.)
    handoff = d["handoff"]
    assert handoff["L_after_erg_s"] == pytest.approx(handoff["L_before_erg_s"], rel=1.e-12)
    if mass == 10.:
        j = d["shock_end_index"]
        assert d["L_surface"][j] > 10.*d["L_sh_heat"][j]
        assert d["L_surface"][j+1] == pytest.approx(d["L_surface"][j], rel=1.e-5)


def test_public_api_photometry_and_optically_thin_wind():
    p = dict(M_ej=1., E_sn=1., M_csm=.03, R_csm_out=1.e5, kappa=.34,
             s=0., n=10., delta=1., eps_sh=1., T_floor=5000.)
    theta = (1., 1., .03, 1.e5, 100., .34, 0., 10., 1., 1., 5000.)
    model = csm.CSMModel()
    with pytest.raises(csm.NonPhysicalModelError, match="optically thin"):
        model.calculate_light_curve(theta)
    opts = dict(solver_mode="fld")
    d = model._calculate_variant(theta, **opts, return_full=True)
    assert d["no_initial_photosphere"]
    active = d["shock_active"]
    np.testing.assert_allclose(d["R_ph"][active], d["params"]["R_in"]*d["x_sh"][active])
    with pytest.raises(KeyError, match="solver_mode"):
        tf.lightcurve_bol(model="csm", params=p, z=0., solver_kwargs=opts)
    with pytest.raises(KeyError, match="solver_mode"):
        tf.predict_multiband(
            model="csm", params=p, z=.01, solver_kwargs=opts,
            t_days=[1.], filters={"g": "sdss.g"}, band=["g"], y_kind="flux")
