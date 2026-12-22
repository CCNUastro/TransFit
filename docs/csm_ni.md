# CSM+Ni and Ia-CSM

Both models accept the same two prescriptions through `solver_kwargs["ni_injection"]`.
The choice applies to bolometric and multiband light curves and predictions.

| Mode | Before shock exit | After shock exit | Luminosity |
| --- | --- | --- | --- |
| `moving` (default, main at `a9a7597`) | Deposit ejecta luminosity with shock heating, 1% of the initial CSM width behind the shock, clipped at the inner edge. | Add newly emerging ejecta light directly to CSM cooling. | Sample the local diffusion flux until exit, then use the surface flux plus direct light. |
| `inner` | Supply ejecta light at the inner CSM face throughout the interaction. | Keep supplying that face as the grid expands. | Use the outer diffusion flux throughout. |

Both prescriptions take the luminosity emerging from radioactive ejecta after diffusion.
The original switch can produce a jump at exit. The inner model retains an extended
CSM density profile and can substantially delay the radioactive peak.

```python
import transfit as tf

params = dict(
    M_ej=5., E_sn=1., M_ni=.1, f_ni=.5, M_csm=.2,
    R_csm_in=100., R_csm_out=10000., s=2.,
    kappa_ej=.1, kappa_csm=.2, kappa_gamma=.03,
    eps_fs=.5, eps_rs=0., T_floor=5000.,
)
ia = dict(params, M_ej=1.4, E_sn=1.2, M_ni=.6, f_ni=.8, eps_rs=.5)
curves = {}
for model, p in [("csm+ni", params), ("ia_csm", ia)]:
    for mode in ("moving", "inner"):
        options = dict(model=model, params=p, z=.02, t_max_days=200.,
                       solver_kwargs=dict(ni_injection=mode))
        bol = tf.lightcurve_bol(**options)
        gri = tf.lightcurve_multiband(
            **options, bands=list("gri"), y_kind="flux",
            filters={k: "sdss." + k for k in "gri"},
        )
        curves[model, mode] = bol, gri
```

For fits use `model_kwargs={"solver_kwargs": {"ni_injection": "inner"}}` or
select `"moving"`. The default grid is Nx = 100 and Ny = 1000.

Masses are in solar masses, radii in solar radii, energies in units of
10⁵¹ erg and opacities in cm²/g. The mixing fraction `f_ni` is a mass
fraction, with `M_ni <= f_ni * M_ej`. Values from the retired staged model
used a radius coordinate and need to be reconsidered before reuse.

For `csm+ni`, `solver_kwargs["density_profile"]` accepts `"bpl"` (default),
`"uniform"` and `"exponential"`. Set the broken power-law indices in
`params` with `delta` and `n` (defaults 0 and 10). The `ia_csm` model
uses exponential ejecta.
