# TransFit Changelog

<p align="right">
  <strong>Language:</strong> English | <a href="changelog_chinese.md">简体中文</a>
</p>

## v0.3

### New CSM+Ni model

#### How does ⁵⁶Ni contribute to the light curve?

The Nickel module computes the total luminosity emerging from the ejecta
(`nickel.Lbol`). It combines diffusion through the ejecta photosphere with
direct emission from radioactive energy deposited outside that photosphere.

```math
L_{\mathrm{Ni,ej}}(t)
= L_{\mathrm{ph,ej}}(t) + L_{\mathrm{direct,ej}}(t).
```

Here “direct” refers only to the ejecta photosphere. Both terms still
diffuse through the circumstellar material (CSM) until shock exit.

Starting at first contact, let $t_{\mathrm{exit}}$ denote the time when
the shock reaches the **outer edge of the CSM**. With forward and reverse
shock heating powers $L_{\mathrm{FS}}$ and $L_{\mathrm{RS}}$, the total
power injected into the CSM is

```math
L_{\mathrm{inj,CSM}}(t)=
\begin{cases}
L_{\mathrm{FS}}(t)+L_{\mathrm{RS}}(t)+L_{\mathrm{Ni,ej}}(t), & t\le t_{\mathrm{exit}},\\
0, & t>t_{\mathrm{exit}}.
\end{cases}
```

The observed bolometric luminosity is

```math
L_{\mathrm{bol}}(t)=
\begin{cases}
L_{\mathrm{diff,CSM}}(t), & t\le t_{\mathrm{exit}},\\
L_{\mathrm{cool,CSM}}(t)+L_{\mathrm{Ni,ej}}(t), & t>t_{\mathrm{exit}}.
\end{cases}
```

- **Through shock exit**, CSM diffusion already includes the nickel contribution.
  Crossing the photosphere does not trigger a separate nickel term.
- **After exit**, the cooling CSM continues to release stored energy.
  Only newly emerging ejecta light adds directly to the cooling luminosity.

#### Compute a CSM+Ni bolometric light curve

Run the examples in order. Start with the reference parameters from the
plots and the default broken power law for the ejecta.

```python
import transfit as tf

params = dict(
    M_ej=5.0, E_sn=1.0, M_ni=0.1, f_ni=0.5,
    M_csm=0.2, R_csm_in=100, R_csm_out=10000, s=2.0,
    kappa_ej=0.1, kappa_csm=0.2, kappa_gamma=0.03,
    eps_fs=0.5, eps_rs=0.0, n=10, delta=0, T_floor=5000,
)
lc = tf.lightcurve_bol(model="csm+ni", params=params, z=0.0, t_max_days=200)
t_days, L_bol = lc.t_days, lc.Lbol
```

`t_days` is in days and `L_bol` in erg/s. `M_ni` is the initial ⁵⁶Ni mass in
solar masses. `f_ni` is the fraction of ejecta mass enclosed by the outer
edge of the mixed region. Require `M_ni <= f_ni * M_ej`.

#### Change the ejecta density profile

Set `density_profile` in `solver_kwargs`. The shock dynamics and nickel
transport use the same ejecta profile. The parameter `s` in `params`
controls the CSM density profile.

| `density_profile` | Ejecta profile | Default initial radius (solar radii) |
|---|---|---:|
| `"bpl"` or `"broken_power_law"` | Broken power law (default). Set the inner and outer indices `delta` and `n` in `params`. | 10 |
| `"uniform"` | Uniform density | 10 |
| `"exponential"` or `"exp"` | Exponential | 0.01 |

```python
def run_csm_ni(profile, **overrides):
    return tf.lightcurve_bol(
        model="csm+ni", params=dict(params, **overrides),
        solver_kwargs={"density_profile": profile},
        z=0.0, t_max_days=200,
    )

lc_bpl = run_csm_ni("bpl", delta=0.5, n=12)
lc_uniform = run_csm_ni("uniform")
lc_exp = run_csm_ni("exponential")
```

To isolate the effect of the density profile, add the same `"nickel_R0": 0.01`
to `solver_kwargs` for all runs. For fits, use
`model_kwargs={"solver_kwargs": {"density_profile": "uniform"}}`.

#### Run Ia-CSM

`ia_csm` requires exponential ejecta. This example keeps the CSM parameters
above and sets the ejecta mass, explosion energy, nickel mass, mixing
extent and reverse shock efficiency explicitly. Both calls give the same light curve.

```python
ia_params = dict(params, M_ej=1.4, E_sn=1.2, M_ni=0.6, f_ni=0.8, eps_rs=0.5)

lc_ia = tf.lightcurve_bol(
    model="ia_csm", params=ia_params, z=0.0, t_max_days=200,
)
lc_equiv = tf.lightcurve_bol(
    model="csm+ni", params=ia_params, z=0.0, t_max_days=200,
    solver_kwargs={"density_profile": "exponential"},
)
```

[View the CSM, CSM+Ni and Ia-CSM parameter sweeps](csm_parameter_sweeps.md)

### Upper limits in multi-band fitting

- `MultiBandData` now accepts row-aligned `is_upper_limit` and
  `upper_limit_nsigma` fields.
- Detections retain the existing Gaussian likelihood. Non-detections use a
  one-sided Gaussian-CDF likelihood in flux space:

```math
\ln \mathcal{L}_{\rm UL}
=
\ln \Phi\!\left(\frac{F_{\rm lim}-F_{\rm model}}{\sigma_F}\right).
```

- When a paper identifies an upper limit as 3 sigma, 5 sigma, or another
  significance, enter that number in `upper_limit_nsigma`. If the paper gives
  only the limit, leave this field unset and TransFit will use its default
  5-sigma setting.
- `sigma_int` continues to affect detections only. Upper-limit points are shown
  as downward triangles in multi-band fit plots.
- No new `fit_multiband()` argument is required; all upper-limit information
  stays with the corresponding rows in `MultiBandData`.

### Public API and usage

```python
tf.MultiBandData(
    t_days,
    band,
    y,
    yerr,
    mask=None,
    is_upper_limit=None,
    upper_limit_nsigma=None,
)
```

For each upper-limit row, store the reported limiting magnitude or flux in
`y`. The uncertainty convention is:

| Available information | `yerr` | `upper_limit_nsigma` |
|---|---:|---:|
| measured one-sigma noise | positive value | `np.nan` |
| reported 3-sigma or 5-sigma limit | `np.nan` | `3.0` or `5.0` |
| limit only | `np.nan` | `np.nan` (defaults to 5 sigma) |

Detections require a finite positive `yerr` and use `np.nan` for
`upper_limit_nsigma`. Providing both uncertainty fields for the same
upper-limit row raises `ValueError`.

Example with 5-sigma and 3-sigma magnitude limits:

```python
import numpy as np
import transfit as tf

data = tf.MultiBandData(
    t_days=np.array([-8, -4, 0, 5, 12, -6, 1, 8], dtype=float),
    band=np.array(["B", "B", "B", "B", "B", "V", "V", "V"]),
    y=np.array([21.7, 21.5, 20.4, 18.8, 19.5, 21.2, 20.1, 19.0]),
    yerr=np.array([
        np.nan, np.nan,
        0.12, 0.08, 0.10,
        np.nan,
        0.10, 0.08,
    ]),
    is_upper_limit=np.array([
        True, True,
        False, False, False,
        True,
        False, False,
    ]),
    upper_limit_nsigma=np.array([
        5.0, 3.0,
        np.nan, np.nan, np.nan,
        5.0,
        np.nan, np.nan,
    ]),
)

result = tf.fit_multiband(
    data=data,
    model="nickel",
    z=0.01,
    filters=filters,
    y_kind="mag",
    priors=priors,
    fixed=fixed,
)
```

When every upper limit has the same significance, a scalar is accepted and is
applied only to rows where `is_upper_limit=True`:

```python
data = tf.MultiBandData(
    t_days=t_days,
    band=band,
    y=y,
    yerr=yerr,
    is_upper_limit=is_upper_limit,
    upper_limit_nsigma=5.0,
)
```

Fit metadata records the number of detections, limits using measured errors,
limits using explicit `n`-sigma values, and limits using the default 5-sigma
interpretation.

## v0.2

### What's new

- The CSM model now radiates from the photosphere, whose radius follows the
  forward-shock position:

```math
R_{\mathrm{ph}}(t)=R_{\mathrm{CSM,ph}}
\qquad \left(R_{\mathrm{FS}}\lt R_{\mathrm{CSM,ph}}\right)
```

```math
R_{\mathrm{ph}}(t)=R_{\mathrm{FS}}(t)
\qquad \left(R_{\mathrm{CSM,ph}}\le R_{\mathrm{FS}}\lt R_{\mathrm{CSM,out}}\right)
```

```math
R_{\mathrm{ph}}(t)=a(t)R_{\mathrm{CSM,out}}
\qquad \left(R_{\mathrm{FS}}\ge R_{\mathrm{CSM,out}}\right)
```

Here, $a(t)$ is the homologous expansion factor after shock exit.

- The CSM ejecta-density indices default to fixed values `n=10` and `delta=0`.
  They can be sampled through `priors` or set explicitly through `fixed`.
- Optional reverse-shock heating is available for the CSM model. It is disabled
  by default and enters the same diffusion calculation when
  `reverse_shock=True`.

- Time sampling around the CSM transition has been improved so that the rapid
  early cooling evolution remains smooth and stable.
- The nickel model supports `uniform`, `bpl`/`broken_power_law`, and
  `exponential`/`ia` density profiles.
- Nickel automatically selects the radiation strategy from the normalized
  density name: Uniform preserves the historical outer-boundary solve and
  homologous blackbody, while BPL/Ia use the moving $\tau=2/3$ photosphere and
  direct escape outside it.
- BPL/Ia multi-band emission adds a diluted physical-photosphere blackbody
  normalized to `Lphotospheric` and a floor-temperature continuum normalized
  to `Ldirect` in flux space, so exterior power is not compressed onto the
  retreating photosphere.
- `R_0` is the progenitor-star radius and the initial outer radius of the
  homologously expanding ejecta at explosion.
- `f_ni` is the Lagrangian mass coordinate reached by nickel mixing. The model
  rejects combinations with `M_ni > f_ni*M_ej`.
- BPL fits keep `delta=0` and `n=10` fixed by default. Add either parameter to
  `priors` only when it should be fitted.
- Exponential/Ia fits fix `R_0=0.01 R_sun` by default.

### Density profiles

![Uniform, BPL, and exponential density profiles](assets/changelog/v0.2/nickel-density-profiles.png)

### Bolometric light curves

![Bolometric light curves for the three density profiles](assets/changelog/v0.2/nickel-density-profile-lightcurves.png)

### Nickel density and photosphere

The Nickel ejecta start at the progenitor radius `R_0` and expand homologously:

```math
R_{\rm out}(t)=R_0+v_{\max}t,
\qquad
\rho(v,t)=\rho(v,0)\left(\frac{R_0}{R_{\rm out}(t)}\right)^3 .
```

The model uses the following three physical density structures. Uniform is

```math
\rho_{\rm Uniform}(v,t)=\rho_{\rm u}(t),
\qquad 0\le v\le v_{\max}.
```

The inner and outer BPL regions are, respectively,

```math
\rho_{\rm BPL}(v,t)=\rho_t(t)(v/v_t)^{-\delta},
\qquad 0\le v<v_t,
```

```math
\rho_{\rm BPL}(v,t)=\rho_t(t)(v/v_t)^{-n},
\qquad v_t\le v\le v_{\max}.
```

The Ia/exponential profile is

```math
\rho_{\rm Ia}(v,t)=\rho_e(t)\exp(-v/v_e),
\qquad 0\le v\le v_{\max}.
```

The BPL profile is truncated at `v_max=3 v_t`, while the Ia/exponential profile
is truncated at `v_max=12 v_e`. The outward optical depth is obtained directly
from the physical density:

```math
\tau(v,t)=\int_{r(v,t)}^{R_{\rm out}(t)}\kappa\rho(r',t)\,dr'
```

The density profile automatically selects the radiation boundary. Uniform uses
the outer-boundary diffusion luminosity, while BPL/Ia use the physical
photosphere and direct escape outside it:

```math
L_{\rm bol}=L_{\rm out}\quad(\mathrm{Uniform}),\qquad
L_{\rm bol}=L_{\rm photospheric}+L_{\rm direct}
\quad(\mathrm{BPL/Ia}).
```

For BPL and Ia/exponential density, the physical photosphere satisfies

```math
\tau(v_{\rm ph},t)=\frac{2}{3}
```

The photospheric radius and temperature are

```math
R_{\rm ph}=R_{\rm out}\frac{v_{\rm ph}}{v_{\max}},\qquad
T_{\rm ph}=\left(\frac{L_{\rm photospheric}}
{4\pi\sigma R_{\rm ph}^2}\right)^{1/4} .
```

### Nickel multi-band emission

Uniform density preserves the historical homologous blackbody:

```math
R_{\rm hom}=R_0+v_{\max}t,\qquad
T_{\rm try}=\left(\frac{L_{\rm bol}}
{4\pi\sigma R_{\rm hom}^2}\right)^{1/4} .
```

BPL and Ia/exponential use the physical photospheric effective temperature and
a pointwise color floor:

```math
T_{\rm eff,ph}=\left(\frac{L_{\rm photospheric}}
{4\pi\sigma R_{\rm ph}^2}\right)^{1/4},\qquad
T_{\rm col,ph}=\max(T_{\rm eff,ph},T_{\rm floor}).
```

The photospheric dilution factor is

```math
W_{\rm ph}=\left(\frac{T_{\rm eff,ph}}{T_{\rm col,ph}}\right)^4,
```

and the two continua are

```math
L_\nu^{\rm ph}=4\pi^2R_{\rm ph}^2W_{\rm ph}B_\nu(T_{\rm col,ph}),
```

```math
L_\nu^{\rm direct}=L_{\rm direct}
\frac{\pi B_\nu(T_{\rm floor})}{\sigma T_{\rm floor}^4},\qquad
L_\nu=L_\nu^{\rm ph}+L_\nu^{\rm direct}.
```

Thus each component recovers its own bolometric luminosity and their sum
recovers `Lbol`. After complete optical transparency, the photospheric term is
zero and only the direct continuum remains.

### API calls

```python
# Options: "uniform", "bpl" / "broken_power_law", "ia" / "exponential"
# Default Uniform uses the historical outer boundary; BPL/Ia use tau=2/3.
solver = {"Nx": 100, "Ny": 1000, "density_profile": "bpl"}

bol = tf.lightcurve_bol(
    model="nickel", params=params, z=0.001728,
    solver_kwargs=solver,
)

multiband = tf.lightcurve_multiband(
    model="nickel", params={**params, "T_floor": 4500.0},
    z=0.001728,
    filters={"B": "johnson_cousins.B", "V": "johnson_cousins.V"},
    bands=["B", "V"], y_kind="mag", mag_system="ab",
    solver_kwargs=solver,
)

bol_fit = tf.fit_bol(
    data=bol_data, model="nickel", priors=bol_priors, fixed=bol_fixed,
    model_kwargs={"solver_kwargs": solver},
)

multiband_fit = tf.fit_multiband(
    data=multiband_data, model="nickel", z=0.001728,
    filters={"B": "johnson_cousins.B", "V": "johnson_cousins.V"},
    priors={**bol_priors, "T_floor": (3000.0, 10000.0)},
    fixed=multiband_fixed,  # do not also fix T_floor here
    model_kwargs={"solver_kwargs": solver},
)
```

`fit_bol` does not include `T_floor`. In `fit_multiband`, `T_floor` now follows
the normal fitting rule: it is sampled from the default range 1000--10000 K
unless the user supplies it in `fixed`; `priors` can be used to choose a
custom range.

Input aliases are normalized before solving: `bpl` is equivalent to
`broken_power_law`, while `exp` and `ia` are equivalent to `exponential`.
Aliases and canonical names produce identical results.
