# CSM+Ni Model Tests: Bolometric Light Curves

## CSM

[![CSM bolometric light curves](assets/changelog/v0.3/csm-parameter-sweep.png)](assets/changelog/v0.3/csm-parameter-sweep.png)

## CSM+Ni

[![CSM+Ni bolometric light curves](assets/changelog/v0.3/csm-ni-parameter-sweep.png)](assets/changelog/v0.3/csm-ni-parameter-sweep.png)

## Ia-CSM

[![Ia-CSM bolometric light curves](assets/changelog/v0.3/ia-csm-parameter-sweep.png)](assets/changelog/v0.3/ia-csm-parameter-sweep.png)

## Inner radius sweep

[![CSM+Ni luminosity before and after first contact](assets/changelog/v0.3/ni-inner-radius.png)](assets/changelog/v0.3/ni-inner-radius.png)

Each panel varies only the inner radius for the indicated ejecta profile.
Dots mark first contact when the luminosity falls within the plotted range.
The curves to the left of each contact trace nickel-powered CSM diffusion.

This example uses fully mixed nickel and low explosion energy to make the
pre-contact phase visible. In TransFit units, `M_ej=5`, `E_sn=0.2`, `M_ni=0.1`,
`f_ni=1`, `M_csm=0.2`, `R_csm_out=29800`, `s=2`, `kappa_ej=0.1`, `kappa_csm=0.2`,
`kappa_gamma=0.03`, `eps_fs=0.5`, `eps_rs=0.2`, `delta=0`, `n=10` and
`T_floor=5000`. The solver uses `nickel_R0=1`, `Nx=100`, `Ny=1000` and
`t_max_days=150` at zero redshift.
