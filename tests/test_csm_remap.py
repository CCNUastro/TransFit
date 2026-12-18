"""A shock-following upstream domain, conservative remap and full-wind cooling."""
import numpy as np
import pytest

import transfit as tf
from transfit.models import csm
from transfit.models.csm_remap import _advance, _remap, _cooling_stencil

THETA = (1., 1., .1, 1000., 100., .34, 2., 10., 1., 1., 5000.)
MODE = "moving_remap"


def test_legacy_swept_energy_cannot_return_to_the_diffusing_domain():
    # Closed outer boundary, no further power after the first step.
    y = np.array([0., .1, .2, .5, 1.])
    inner = np.array([1., 1., 2., 3., 5.])
    heat = np.array([1., 0., 0., 0.])
    active, swept, surface, _ = _advance(y, inner, heat, 5., 2., np.inf, 5., 100, None, record_sweep=True)
    np.testing.assert_array_equal(surface, 0.)
    np.testing.assert_allclose(active[1:] + np.cumsum(swept)[1:], 1., rtol=1e-12)
    assert active[-1] == 0. and np.all(np.diff(active[1:]) < 0.)
    assert np.all(swept[2:] > 0.)


def test_radial_overlaps_and_unresolved_surface_do_not_create_energy():
    x = np.linspace(1., 5., 101)
    radius = np.array([1., 1., 1.001, 1.91, 3.23, 5.])
    swept = np.r_[0., np.diff(radius**3)/3.]
    e, energy, faces, raw, resolved = _remap(x, radius, swept, .1, 2., 1.e20)
    assert not resolved
    np.testing.assert_allclose(raw, np.diff(faces**3)/3., rtol=1e-12)
    np.testing.assert_array_equal(energy, raw)
    assert np.min(e) >= 0.
    assert np.sum(energy) == pytest.approx(np.sum(swept))


@pytest.mark.parametrize("s,reverse", [(0., False), (2., False), (1.5, True)])
def test_shock_exit_retains_full_original_csm_and_uses_original_cooling(s, reverse):
    theta = (*THETA[:6], s, *THETA[7:])
    d = csm.CSMModel()._calculate_variant(
        theta, solver_mode=MODE, cooling_mapping="overlap", return_full=True,
        store_history=True, reverse_shock=reverse)
    b, h, profile = d["interaction"], d["handoff"], d["exit_profile"]
    i, p, sc = d["shock_end_index"], d["params"], d["scales"]
    assert (p["N_x"], p["N_t"]) == (100, 1000)
    assert len(d["t_s"]) == 1000 + d["extra_steps"] == 1001
    assert np.all(np.diff(d["t_s"]) > 0.)
    np.testing.assert_allclose(d["inner_face_R_cm"][1:], p["R_in"]*d["x_sh"][:i+1])
    assert d["inner_face_R_cm"][-1] == pytest.approx(p["R_csm"])
    assert b["E_ahead"][-1] == 0. and np.all(np.diff(b["E_frozen"]) >= 0.)
    assert np.max(np.abs(b["residual"])) < 1.e-11 * b["E_heat"][-1]
    assert h["E_before_erg"] == pytest.approx(h["E_after_erg"], rel=1.e-12)
    raw = profile["overlap_energy_erg"]
    np.testing.assert_array_equal(profile["energy_erg"][:-2], raw[:-2])
    assert profile["energy_erg"][-2:].sum() == pytest.approx(raw[-2:].sum(), rel=1e-12)
    if s == 0.:
        # This compact uniform CSM does not resolve the surface gradient.
        assert not h["surface_resolved"]
        assert h["redistributed_fraction"] == 0.
        np.testing.assert_array_equal(profile["energy_erg"], profile["overlap_energy_erg"])
    else:
        assert h["surface_resolved"]
        assert h["L_before_erg_s"] == pytest.approx(h["L_after_erg_s"], rel=1.e-12)
    assert h["L_before_erg_s"] == d["L_bol"][i]
    assert profile["mass_g"].sum() == pytest.approx(p["M_csm"])
    for key in ("overlap_energy_erg", "energy_erg"):
        assert profile[key].sum() == pytest.approx(b["E_frozen"][-1], rel=1.e-12)
        assert np.min(profile[key]) >= 0.
    np.testing.assert_array_equal(d["L_sh_heat"][i+1:], 0.)
    assert bool(np.any(d["L_reverse_shock"] > 0.)) == reverse
    x, a = d["x_grid"], d["expansion_factor"][i:]
    np.testing.assert_allclose(profile["rho_g_cm3"], sc["rho_0"]*x**(-s))
    dx = x[1] - x[0]
    L, e = csm._fast_cooling_pde_loop(
        np.diff(d["y_grid"][i:]), a, sc["beta_int"]*a**2, profile["e"],
        *_cooling_stencil(x, dx, x[-1], s), dx, sc["L0"]*x[-1]**(2+s)/dx, True,
        implicit_steps=np.zeros(len(a)-1, dtype=bool))
    np.testing.assert_array_equal(e, d["cooling_e_hist"])
    np.testing.assert_array_equal(d["L_bol"][i+1:], np.maximum(L[1:], 0.))


def test_thin_shell_contact_heating_is_independent_of_time_partition():
    theta = (*THETA[:2], 10., 120., *THETA[4:])
    engine = csm.CSMModel()
    full, short = [engine._calculate_variant(
        theta, solver_mode=MODE, cooling_mapping="overlap", return_full=True, t_max_days=t) for t in (150., .001)]
    assert short["shock_end_index"] == len(short["t_s"]) - 1
    assert not full["handoff"]["surface_resolved"]
    assert full["interaction"]["E_heat"][-1] < full["params"]["E_sn"]
    assert full["interaction"]["E_heat"][-1] == pytest.approx(
        short["interaction"]["E_heat"][-1], rel=1.e-11)


@pytest.mark.parametrize("photo", ["tau", "outer"])
def test_remap_is_restricted_to_diagnostics(photo):
    params = dict(M_ej=1., E_sn=1., M_csm=.1, R_csm_out=1000., kappa=.34, s=2.,
                  n=10., delta=1., eps_sh=1., T_floor=5000.)
    kwargs = dict(solver_mode=MODE, photosphere_mode=photo)
    d = csm.CSMModel()._calculate_variant(THETA, **kwargs, return_full=True)
    assert d["solver_mode"] == MODE
    with pytest.raises(KeyError, match="solver_mode"):
        tf.lightcurve_bol(model="csm", params=params, z=0., solver_kwargs=kwargs)
    with pytest.raises(KeyError, match="solver_mode"):
        tf.predict_multiband(
            model="csm", params=params, z=.01, solver_kwargs=kwargs,
            t_days=[.1], filters={"g": "sdss.g"}, band=["g"], y_kind="flux")
    with pytest.raises(ValueError, match="boundary_buffer_fraction"):
        csm.CSMModel()._calculate_variant(THETA, **kwargs, boundary_buffer_fraction=.01)


@pytest.mark.parametrize("mass,radius,slope", [
    (10., 1000., 2.), (10., 1.e5, 2.), (.1, 150., 2.), (.1, 1000., 0.), (.1, 1000., 1.5)])
def test_matched_surface_and_uniform_interior_specific_energy(mass, radius, slope):
    theta = (1., 1., mass, radius, .01*radius, .34, slope, 10., 1., 1., 5000.)
    engine = csm.CSMModel()
    kw = dict(solver_mode=MODE, return_full=True, t_max_days=20000. if radius==1.e5 else 1000.)
    d = engine._calculate_variant(theta, store_history=True, **kw)
    old = engine._calculate_variant(theta, cooling_mapping="overlap", **kw)
    i, x = d["shock_end_index"], d["x_grid"]
    h, b, f = d["handoff"], d["interaction"], d["exit_profile"]
    assert h["mapping"] == "mass_matched" and h["surface_resolved"]
    assert d["extra_steps"] == 1
    for key in ("t_day", "L_bol", "L_surface", "L_sh_heat"):
        np.testing.assert_array_equal(old[key][:i+1], d[key][:i+1])
    assert "E_frozen" not in b and "E_frozen" in old["interaction"]
    assert np.max(np.abs(b["residual"])) < 1.e-11*b["E_heat"][-1]
    for key in b:
        np.testing.assert_array_equal(old["interaction"][key], b[key])
    dt = np.diff(np.r_[d["scales"]["y_in"], d["y_grid"][:i+1]]) * d["scales"]["t_d"]
    escaped = np.dot(dt, d["L_surface"][:i+1])
    remaining = b["E_heat"][-1]-escaped
    np.testing.assert_allclose([h["E_remaining_erg"], h["E_after_erg"], h["E_before_erg"],
                                f["energy_erg"].sum()], remaining, rtol=1.e-11)
    np.testing.assert_allclose(f["mass_g"].sum(), d["params"]["M_csm"], rtol=1.e-12)
    specific = f["energy_erg"]/f["mass_g"]
    np.testing.assert_allclose(specific[:-1], specific[0], rtol=1.e-12)
    np.testing.assert_allclose(f["mass_mixed_energy_erg"]/f["mass_g"],
                               remaining/d["params"]["M_csm"], rtol=1.e-11)
    assert np.all(f["energy_erg"] >= 0.)
    np.testing.assert_array_equal(d["cooling_e_hist"][0], f["e"])
    np.testing.assert_allclose(h["L_after_erg_s"], d["L_surface"][i], rtol=1.e-11)
    # Check the actual evolved profiles, including the first step after exit.
    a = d["expansion_factor"][i:]
    q = d["cooling_e_hist"]*a[:, None]**4
    L = d["scales"]["L0"]*x[-1]**(2+slope)/(x[1]-x[0])*(q[:,-2]-q[:,-1])
    np.testing.assert_allclose(np.maximum(L, 0.), d["L_bol"][i:], rtol=1.e-9,
                               atol=1.e-12*d["L_bol"].max())


def test_impossible_flux_is_not_paid_for_with_negative_interior_energy():
    from transfit.models.csm_remap import _mass_handoff
    with pytest.raises(csm.NonPhysicalModelError, match="Refine Nx"):
        _mass_handoff(np.linspace(1., 5., 101), 1., .1, 2., 1.e20)


def test_mapping_is_specific_to_moving_remap():
    with pytest.raises(ValueError, match="cooling_mapping"):
        csm.CSMModel()._calculate_variant(THETA, cooling_mapping="mass_matched")
    with pytest.raises(ValueError, match="cooling_mapping"):
        csm.CSMModel()._calculate_variant(THETA, solver_mode=MODE, cooling_mapping="unknown")

def test_exit_budget_requires_no_swept_history_or_remap(monkeypatch):
    from transfit.models import csm_remap as rm

    advance = rm._advance

    def no_shells(*args, **kwargs):
        result = advance(*args, **kwargs)
        assert result[1] is None
        return result

    monkeypatch.setattr(rm, "_advance", no_shells)
    monkeypatch.setattr(rm, "_remap", lambda *a: pytest.fail("unexpected shell remap"))
    engine = csm.CSMModel()
    d = engine._calculate_variant(THETA, solver_mode=MODE, return_full=True)
    t, l, *_ = engine._calculate_variant(THETA, solver_mode=MODE)
    np.testing.assert_array_equal(t, d["t_s"])
    np.testing.assert_array_equal(l, d["L_bol"])
    h = d["handoff"]
    assert h["E_remaining_erg"] == pytest.approx(h["E_heat_erg"] - h["E_escaped_erg"], rel=1.e-12)
    assert h["E_after_erg"] == pytest.approx(h["E_remaining_erg"], rel=1.e-12)


@pytest.mark.parametrize("m,r,end,s,eps", [
    (10., 1.e3, 1000., 2., 1.), (10., 1.e5, 20000., 2., 1.),
    (.03, 1.e5, 20000., 2., 1.), (.1, 1.e3, 1000., 0., 1.),
    (10., 1.e5, 1., 2., 1.), (.1, 1.e3, 1000., 2., 0.)])
def test_remap_stepwise_energy(m, r, end, s, eps):
    theta = (1., 1., m, r, .01*r, .34, s, 10., 1., eps, 5000.)
    opts = dict(Nx=100, Ny=1000, solver_mode=MODE, t_max_days=end)
    model = csm.CSMModel()
    d = model._calculate_variant(theta, return_full=True, store_history=True, **opts)
    _, light, *_ = model._calculate_variant(theta, **opts)
    np.testing.assert_allclose(light, d["L_bol"], rtol=1.e-12)
    i, b = d["shock_end_index"], d["interaction"]
    sc, x = d["scales"], d["x_grid"]
    norm = d["E_heat"][-1]
    dt = np.diff(np.r_[sc["y_in"], d["y_grid"][:i+1]])*sc["t_d"]
    escaped = dt*d["L_surface"][:i+1]
    # Escape can be subnormal in solver units before the diffusion front arrives.
    unit = 4.*csm.PI*d["params"]["R_in"]**3*sc["u0"]
    np.testing.assert_allclose(b["dE_escaped"], escaped, rtol=1.e-12,
                               atol=np.finfo(float).tiny*unit)
    np.testing.assert_allclose(b["E_remaining"], np.cumsum(b["dE_heat"]-escaped),
                               atol=norm*1.e-12, rtol=1.e-12)
    assert np.all(b["E_remaining"] >= b["E_ahead"] - norm*1.e-10)
    assert np.max(np.abs(b["residual"])) <= norm*1.e-10
    assert b["E_remaining"][-1] == d["handoff"]["E_remaining_erg"]
    a = d["expansion_factor"][i:]
    grid = d["cooling_e_hist"][:,1:-1] @ (x[1:-1]**2)
    grid *= unit*(x[1]-x[0])*a**3
    np.testing.assert_allclose(grid, d["E_rad"][i:], atol=norm*1.e-11)
    assert np.min(d["L_surface"]) >= 0.
    assert np.all(np.diff(d["E_escaped"]) >= 0.)
    assert np.all(np.diff(d["E_pdv"]) >= 0.)
    assert np.max(np.abs(d["energy_residual"])) <= norm*1.e-8
    if m == .03:
        assert d["cooling_implicit_retry"].any()
        assert np.min(d["cooling_e_hist"]) >= 0.


def test_interaction_check_detects_transient_error_even_if_exit_is_unchanged(monkeypatch):
    from transfit.models import csm_remap as rm
    advance = rm._advance

    def perturb(*args, **kwargs):
        result = advance(*args, **kwargs)
        kwargs["residual"][10:12] += [1., -1.]
        return result

    monkeypatch.setattr(rm, "_advance", perturb)
    with pytest.raises(csm.NonPhysicalModelError, match="interaction energy mismatch at step 11"):
        csm.CSMModel()._calculate_variant(THETA, solver_mode=MODE)


def test_cooling_check_rejects_inconsistent_outer_flux(monkeypatch):
    from transfit.models import csm_remap as rm
    # The old midpoint coefficient loses less energy than the luminosity at R_out.
    monkeypatch.setattr(rm, "_cooling_stencil", csm._diffusion_stencil)
    with pytest.raises(csm.NonPhysicalModelError, match="global radiation energy mismatch"):
        csm.CSMModel()._calculate_variant(THETA, solver_mode=MODE)
