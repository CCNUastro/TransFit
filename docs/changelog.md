# TransFit Changelog

<p align="right">
  <strong>Language:</strong> English | <a href="changelog_chinese.md">简体中文</a>
</p>

## v0.3

### New CSM+Ni model

Use `model="csm+ni"` (alias `csm_ni`) to couple shock heating and radioactive
power through diffusion in circumstellar material (CSM). The ejecta follow
a broken power law by default. The `ia_csm` preset uses exponential ejecta.
Shock dynamics and radiation transport inside the ejecta use the same
ejecta density profile.

#### How luminosity enters the CSM

TransFit first transports radiation powered by the $^{56}\mathrm{Ni}$ decay
chain through the ejecta. The resulting emergent luminosity is
$L_{\rm Ni,ej}$. From first contact through the instant the forward shock
exits the CSM, $t_{\rm exit}$, the total power injected into the CSM is

```math
L_{\rm inj}=L_{\rm FS}+L_{\rm RS}+L_{\rm Ni,ej}.
```

The forward and reverse shock powers include the efficiencies `eps_fs` and
`eps_rs`, respectively. All three terms follow the same moving source,
located 1% of the initial CSM width behind the shock and limited by the
inner edge.

```math
R_{\rm dep}(t)=\max\left[R_{\rm in}, R_{\rm sh}(t)-0.01(R_{\rm out}-R_{\rm in})\right].
```

The solver integrates the power along the shock trajectory over each time
step and distributes the energy between adjacent cells.

#### How the model computes the observed luminosity

- **Before the shock reaches the photosphere**, sample the diffusion
  luminosity at optical depth $\tau=2/3$.
- **From photosphere crossing through CSM exit**, sample the diffusion
  luminosity at the shock. Heating still enters the diffusion equation.
  No shock power is added directly to the observed light.
- **After CSM exit**, shock heating stops. Stored radiation cools as the
  CSM expands and diffuses through its outer edge. Newly emerging ejecta
  light now contributes directly, giving
  $L_{\rm bol}=L_{\rm cool}+L_{\rm Ni,ej}$. The cooling solution already
  includes previously deposited nickel energy.

`csm`, `csm+ni` and `ia_csm` share one conservative finite-volume solver.
Bolometric and multiband calculations use the same luminosity, radius and
temperature. Pure CSM omits the nickel term. Remove the discontinued
`photosphere_mode="outer"` option from older calls to use the photosphere.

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
