"""Run from the checkout with python -m scripts.validate_csm_moving_boundary."""
from pathlib import Path

import numpy as np

from transfit.models.csm import CSMModel, DAY, DEFAULT_NX, DEFAULT_NY


MODEL = CSMModel()
BASELINE = (DEFAULT_NX, DEFAULT_NY)
GRIDS = (BASELINE, (2*DEFAULT_NX, DEFAULT_NY), (DEFAULT_NX, 2*DEFAULT_NY),
         (4*DEFAULT_NX, 8*DEFAULT_NY))
CASES = [(m, 1000.) for m in (.03, .1, .3, 1., 3., 5., 10., 20.)] + [(.1, 150.), (.1, 14000.)]
OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "csm_moving_boundary.png"


def solve(mass, radius, nx, ny, fraction=.01, profiles=False):
    theta = (1., 1., mass, radius, .01*radius, .34, 2., 10., 1., 1., 5000.)
    state = MODEL._calculate_variant(
        theta, Nx=nx, Ny=ny, t_max_days=150., solver_mode="moving_boundary",
        boundary_buffer_fraction=fraction, return_full=True, store_history=profiles,
    )
    h = state["handoff"]
    np.testing.assert_allclose(h["L_before_erg_s"], h["L_after_erg_s"], rtol=1e-13)
    np.testing.assert_allclose(h["E_before_erg"], h["E_after_erg"], rtol=1e-13)
    assert np.max(np.abs(state["energy_residual"])) < 1e-8 * state["E_heat"][-1]
    assert np.all(np.isfinite(state["L_bol"])) and np.min(state["L_bol"]) >= 0.
    if profiles:
        for u in (state["interaction_e_hist"], state["cooling_e_hist"]):
            assert np.min(u) >= 0. and np.max(np.diff(u, axis=1)) <= 1e-12 * np.max(u)
        np.testing.assert_array_equal(state["interaction_e_hist"][-1], state["cooling_e_hist"][0])
    return state


def check_resolution():
    print("M_csm_Msun,R_out_Rsun,Nx,Ny,Lpeak_erg_s,Lexit_erg_s,Eexit_erg,E_cool_erg,"
          "max_abs_residual_over_heat,tau_exit")
    for mass, radius in CASES:
        for nx, ny in GRIDS:
            s = solve(mass, radius, nx, ny, profiles=((nx, ny) == BASELINE))
            i = s["shock_end_index"]
            print(mass, radius, nx, ny, np.max(s["L_bol"]), s["L_bol"][i], s["E_rad"][i],
                  s["E_escaped"][-1] - s["E_escaped"][i],
                  np.max(np.abs(s["energy_residual"])) / s["E_heat"][-1], s["cooling_tau"][0], sep=",")


def plot_handoff():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 11, "axes.linewidth": .9, "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharey="row",
                             gridspec_kw={"height_ratios": [1.55, 1.]})
    fig.subplots_adjust(left=.105, right=.98, top=.845, bottom=.106, wspace=.10, hspace=.36)
    blue, red, grey = "#195d99", "#c04724", "#707780"
    for col, mass in enumerate((.1, 10.)):
        top, zoom = axes[:, col]
        for ax in (top, zoom):
            ax.axvline(0, color=".5", lw=.9, ls=":")
            ax.tick_params(which="both", direction="in", right=True, top=True)
        for fraction, style in ((.005, "--"), (.02, "-.")):
            s = solve(mass, 1000., *BASELINE, fraction=fraction)
            top.plot(s["t_day"] - s["shock_end_day"], s["L_bol"], ls=style, color=grey, lw=1.4)
        s = solve(mass, 1000., *BASELINE)
        i = s["shock_end_index"]
        seconds = s["t_s"] - s["t_s"][i]
        light = s["L_bol"]
        for span, color in ((slice(None, i+1), blue), (slice(i, None), red)):
            top.plot(seconds[span]/DAY, light[span], lw=2., color=color)
            zoom.plot(seconds[span], light[span]/light[i], lw=2., color=color)
        zoom.scatter([0], [1], s=33, facecolor="white", edgecolor="black", zorder=5)
        zoom.set(xlim=(-80, 80), ylim=(.885, 1.115), xlabel=r"$t-t_{\rm exit}$ (s)")
        zoom.set_xticks([-80, -40, 0, 40, 80])
        top.set(yscale="log", ylim=(1e42, 4e47), xlabel=r"$t-t_{\rm exit}$ (d)",
                xlim=(-.086, .18) if col == 0 else (-.8, 9.5))
        top.set_title(rf"$M_{{\rm CSM}}={mass:g}\,M_\odot$", fontsize=14)
    axes[0, 0].set_ylabel(r"$L_{\rm bol}$ (erg s$^{-1}$)", fontsize=13)
    axes[1, 0].set_ylabel(r"$L_{\rm bol}/L_{\rm exit}$", fontsize=13)
    items = [(blue, "-", "Interaction  (1%)"), (red, "-", "Cooling  (1%)"),
             (grey, "--", "Width  0.5%"), (grey, "-.", "Width  2%")]
    fig.legend(handles=[Line2D([], [], color=c, ls=style, label=label, lw=1.9)
                        for c, style, label in items], loc="upper center", ncol=4, frameon=False)
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    check_resolution()
    plot_handoff()
