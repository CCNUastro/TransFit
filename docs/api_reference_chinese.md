# TransFit API 和参数参考

<p align="right">
  <strong>Language:</strong> <a href="api_reference.md">English</a> | 简体中文
</p>

本文档说明 TransFit 稳定公开 Python 接口。README 和 tutorial 只展示最小用法；
API 参数含义、模型参数、结果字段和高级选项统一放在这里。

所有公开时间输入和输出都使用 **observer-frame days**。内部物理模型仍在
rest-frame time 中求解，并在 API 边界转换回 observer frame。

## 公开入口

| 类别 | 入口 |
|---|---|
| 数据容器 | `BolometricData`, `MultiBandData` |
| 模型查看 | `model_param_names(model)`, `param_template(model)` |
| 正向光变曲线 | `lightcurve_bol(...)`, `lightcurve_multiband(...)` |
| 插值预测 | `predict_bol(...)`, `predict_multiband(...)` |
| 拟合 | `fit_bol(...)`, `fit_multiband(...)` |
| 结果读写 | `save(res, path=None)`, `load(path, trusted=False)` |
| 画图 | `transfit.plot.fit_bol`, `transfit.plot.fit_multiband`, `transfit.plot.corner` |

## 模型名和参数

规范模型名包括 `nickel`、`magnetar`、`magnetar_ni`、`csm`、`csm+ni` 和
`ia_csm`。`csm_ni` 是 `csm+ni` 的别名。可以用 `model_param_names(model)` 查看参数，
组合模型用法见[中文 README 算例](README_chinese.md)。

### `nickel`

| 参数 | 含义和单位 |
|---|---|
| `M_ej` | 抛射物质量，M☉ |
| `v_ej` | 抛射物速度，10^9 cm s^-1 |
| `E_Th_in` | 初始热能，10^49 erg |
| `M_ni` | 镍质量，M☉ |
| `R_0` | 初始半径，R☉ |
| `f_ni` | Ni 混合区外边界的拉格朗日质量坐标，M(<x_Ni)/M_ej |
| `kappa` | optical opacity，cm^2 g^-1 |
| `kappa_gamma` | gamma-ray opacity，cm^2 g^-1 |
| `T_floor` | Nickel 多波段颜色温度地板；BPL/Ia 中也作为独立 `Ldirect` 连续谱温度；正向计算省略时使用 4500 K |
| `delta` | BPL 内层密度指数，无量纲 |
| `n` | BPL 外层密度指数，无量纲 |

### `magnetar`

| 参数 | 含义和单位 |
|---|---|
| `M_ej` | 抛射物质量，M☉ |
| `v_ej` | 抛射物速度，10^9 cm s^-1 |
| `E_Th_in` | 初始热能，10^49 erg |
| `P_ms` | 磁星自转周期，ms |
| `B14` | 磁星偶极磁场，10^14 G |
| `f_mag` | 磁星加热区内的抛射物质量占比 |
| `R_0` | 初始半径，R☉ |
| `kappa` | optical opacity，cm^2 g^-1 |
| `kappa_gamma` | gamma-ray opacity，cm^2 g^-1 |
| `T_floor` | 温度下限，K |

### `magnetar_ni`

| 参数 | 含义和单位 |
|---|---|
| `M_ej` | 抛射物质量，M☉ |
| `v_ej` | 抛射物速度，10^9 cm s^-1 |
| `P_ms` | 磁星自转周期，ms |
| `B14` | 磁星偶极磁场，10^14 G |
| `f_mag` | 磁星加热区内的抛射物质量占比 |
| `M_ni` | 镍质量，M☉ |
| `f_ni` | Ni 混合区内的抛射物质量占比，须满足 `M_ni <= f_ni * M_ej` |
| `kappa` | optical opacity，cm^2 g^-1 |
| `kappa_gamma` | gamma-ray opacity，cm^2 g^-1 |
| `T_floor` | 温度下限，K |

### `csm`

| 参数 | 含义和单位 |
|---|---|
| `M_ej` | 抛射物质量，M☉ |
| `E_sn` | 爆炸能量，10^51 erg |
| `M_csm` | CSM 质量，M☉ |
| `R_csm_out` | CSM 外半径，R☉ |
| `kappa` | optical opacity，cm^2 g^-1 |
| `s` | CSM 密度幂律指数 |
| `n` | 抛射物外层密度幂律指数 |
| `delta` | 抛射物内层密度幂律指数 |
| `eps_sh` | shock 辐射效率 |
| `T_floor` | 保留用于兼容旧参数，CSM 光球计算不使用此值。 |

拟合接口会使用可选参数 `t_shift` 来平移模型时间轴。`t_shift` 被限制为
非负；如果不想拟合它，可以在 `fixed` 中设为 `0.0`。拟合中模型在以下
时间点计算：

```text
t_eval = t_obs + t_shift
```

因此 `t_shift > 0` 表示模型起点早于用户数据的观测零点。

这两个磁星模型采用均匀密度。旧版半径比例 `q >= 1e-4` 可按
`f = (q**3 - 1e-12)/(1 - 1e-12)` 换算为包围质量比例，适用于磁星加热区和 Ni 混合区。

对于 `magnetar` 和 `magnetar_ni`，`f_mag` 属于公开参数结构，但拟合时如果省略，
会默认固定为 `0.8`。如果需要拟合它，需要显式给先验，例如
`priors={"f_mag": (0.05, 0.5)}`。正向模型的 `params` 省略 `f_mag` 时也会使用
`0.8`。

## 数据容器

### `BolometricData`

```python
tf.BolometricData(t_days, y, yerr, mask=None)
```

| 字段 | 含义 |
|---|---|
| `t_days` | observer-frame days |
| `y` | bolometric luminosity，erg s^-1 |
| `yerr` | 与 `y` 同单位的一倍标准差误差 |
| `mask` | 可选布尔 mask；只有 mask 选中的点会进入拟合 |

未被 mask 排除的 luminosity 和误差必须为正且有限。

### `MultiBandData`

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

| 字段 | 含义 |
|---|---|
| `t_days` | observer-frame days |
| `band` | 每个数据点对应的 band 标签 |
| `y` | 若 `y_kind="mag"` 则为星等；若 `y_kind="flux"` 则为 flux density |
| `yerr` | 与 `y` 同单位的一倍标准差误差 |
| `mask` | 可选布尔 mask；只有 mask 选中的点会进入拟合 |
| `is_upper_limit` | 可选布尔标记；`True` 表示该行是非探测上限 |
| `upper_limit_nsigma` | 可选标量或逐行数组；填写每个 upper limit 是 `3σ`、`5σ` 等 |

对于 upper-limit 数据行，把论文给出的 limiting magnitude 或 flux 放在
`y` 中。误差信息有三种写法：

1. 已知一倍标准差噪声：把它放在该行的 `yerr`，并让
   `upper_limit_nsigma=np.nan`。
2. 论文说明该 limit 是 `3σ` 或 `5σ`：把该行的
   `upper_limit_nsigma` 设为 `3` 或 `5`，并设 `yerr=np.nan`。
3. 只有 limit，没有误差或显著度：两者都留空，TransFit 默认按 `5σ`。

同一个 upper-limit 行不能同时提供 `yerr` 和 `upper_limit_nsigma`，否则会
报错。detection 行必须提供有限且为正的 `yerr`，且不使用
`upper_limit_nsigma`。

upper limit 在 flux 空间使用单边 Gaussian CDF likelihood：

```math
\ln \mathcal{L}_{\rm UL}
=
\ln \Phi\!\left(\frac{F_{\rm lim}-F_{\rm model}}{\sigma_F}\right).
```

对于一个 `nσ` limit，TransFit 使用 `sigma_F = F_lim / n`。对于 magnitude
数据，代码直接用模型与 limit 的星等差计算 flux ratio，因此星等零点会
抵消。如果 magnitude upper limit 提供了有限的 `yerr`，则在 limit 处把它
局部换算为相对 flux 误差。

```python
data = tf.MultiBandData(
    t_days=np.array([-5.0, 0.0, 5.0]),
    band=np.array(["r", "r", "r"]),
    y=np.array([21.5, 20.1, 18.7]),
    yerr=np.array([np.nan, 0.1, 0.05]),
    is_upper_limit=np.array([True, False, False]),
    upper_limit_nsigma=np.array([3.0, np.nan, np.nan]),
)
```

`fit_multiband()` 不需要新增参数。拟合结果的 metadata 会记录 CDF 约定、
显式 `nσ` 的使用情况、默认 `5σ` 假设以及 detection/upper-limit 数量。

## 正向计算和预测

Bolometric 正向计算：

```python
params = {
    **params,
    "delta": 0.0,
    "n": 10.0,
}

tf.lightcurve_bol(
    model="nickel",
    params=params,
    z=0.001728,
    t_max_days=150.0,
    solver_kwargs={"density_profile": "bpl"},
)
```

为保持向后兼容，默认值是 `density_profile="uniform"`。使用
`"bpl"`/`"broken_power_law"` 选择破幂律，使用
`"exp"`/`"exponential"`/`"ia"` 选择有限半径的 Ia 型指数密度。

返回 `BolometricLC`，包含：

- `t_days`
- `Lbol`
- `Teff`
- `Rph`
- `Lphotospheric`：Uniform 外边界光度或 BPL/Ia 光球光度
- `Ldirect`：Uniform 为零；BPL/Ia 为光球外沉积功率
- `photosphere_valid`：Uniform 等效黑体始终为真；BPL/Ia 为物理光球掩码

Uniform 返回 `Lphotospheric=Lbol`、`Ldirect=0` 和历史等效黑体 `Teff/Rph`。
BPL 与 Ia/exponential 满足 `Lbol=Lphotospheric+Ldirect`；完全光学薄后返回
`Lphotospheric=0`、`photosphere_valid=False` 和物理 `Teff/Rph=NaN`。

多波段正向计算：

```python
tf.lightcurve_multiband(
    model="nickel",
    params=params,
    z=0.001728,
    distance_modulus=None,
    filters=filters,
    bands=["B", "V"],
    y_kind="mag",
    mag_system="ab",
    extinction=None,
    sed=None,
    t_max_days=150.0,
    solver_kwargs=None,
)
```

返回 `MultiBandLC`，包含：

- `t_days`
- `bands`
- `y[band]`

Uniform 使用历史同模膨胀半径：

\[
R_{\rm hom}=R_0+v_{\max}t,\qquad
T_{\rm try}=\left(\frac{L_{\rm bol}}
{4\pi\sigma R_{\rm hom}^2}\right)^{1/4}.
\]

BPL 与 Ia/exponential 使用

\[
T_{\rm eff,ph}=\left(\frac{L_{\rm photospheric}}
{4\pi\sigma R_{\rm ph}^2}\right)^{1/4},\qquad
T_{\rm col,ph}=\max(T_{\rm eff,ph},T_{\rm floor}),
\]

\[
W_{\rm ph}=\left(\frac{T_{\rm eff,ph}}{T_{\rm col,ph}}\right)^4.
\]

BPL/Ia 的两个黑体连续谱在 flux 空间相加：

\[
L_\nu^{\rm ph}=4\pi^2R_{\rm ph}^2W_{\rm ph}B_\nu(T_{\rm col,ph}),
\]

\[
L_\nu^{\rm direct}=L_{\rm direct}
\frac{\pi B_\nu(T_{\rm floor})}{\sigma T_{\rm floor}^4},\qquad
L_\nu=L_\nu^{\rm ph}+L_\nu^{\rm direct}.
\]

两个分量分别恢复各自的 bolometric 光度。完全光学薄后光球项消失，只保留
光球外连续谱。当前 BPL/Ia 双分量映射只支持标准 `BlackbodySED`。

AB 输出再使用

\[
m_{\rm AB}=-2.5\log_{10}\!\left(F_\nu/3631\,{\rm Jy}\right).
\]

本版本的内置滤波器是单频有效频率定义，只在 `nu_eff_hz` 处计算 SED，不积分
throughput 曲线。保留的 Nickel 映射是连续谱近似，不计算星云发射线或波长相关光球。

### 滤波器定义

`filters` 会把 `MultiBandData.band` 中的 band 标签映射到物理滤波器定义。
内置滤波器使用字符串 ID：

```python
filters = {
    "B": "johnson_cousins.B",
    "V": "johnson_cousins.V",
}
```

自定义单点滤波器推荐使用有效波长作为公开输入：

```python
filters = {
    "g": {"lambda_eff_A": 4770.0},
    "r": {"lambda_eff_nm": 623.1},
    "i": {"lambda_eff_um": 0.7625},
}
```

如果 `mag_system="vega"` 使用自定义滤波器，需要同时提供 Vega 零点：

```python
filters = {
    "B": {"lambda_eff_A": 4400.0, "vega_zero_point_jy": 4260.0},
}
```

`nu_eff_hz` 仍然保留兼容，但新的用户示例应优先使用 `lambda_eff_A`。完整
bandpass throughput 积分暂未实现。

`predict_bol` 和 `predict_multiband` 用于在用户给定的 observer-frame
时间点上计算模型值。`interp_fill` 可取 `"nan"`、`"raise"` 或 `"edge"`。
拟合接口中禁止 `"edge"`，避免在模型时间范围外静默使用边界值。

## 拟合接口

Bolometric 拟合：

```python
res = tf.fit_bol(
    data=data,
    model="nickel",
    z=0.001728,
    priors=priors,
    fixed=fixed,
    sampler="emcee",
    sampler_kwargs=None,
    model_kwargs=None,
)
```

多波段拟合：

```python
res = tf.fit_multiband(
    data=data,
    model="nickel",
    z=0.001728,
    distance_modulus=None,
    filters=filters,
    y_kind="mag",
    mag_system="ab",
    extinction=None,
    priors=priors,
    fixed=fixed,
    sampler="emcee",
    sed=None,
    sampler_kwargs=None,
    model_kwargs=None,
)
```

`priors` 是参数名到先验范围的映射。线性均匀先验写作 `(lo, hi)`。
以 10 为底的 log-uniform 先验写作 `("log10", lo, hi)`，其中 `lo` 和
`hi` 是 log10 空间中的边界。

`fixed` 是参数名到固定值的映射。一般情况下，没有放在 `fixed` 里的模型参数会被采样，
其范围来自默认边界或 `priors` 中用户给出的边界。

`T_floor` 只有一个有意保留的例外：`fit_bol` 不包含它。Nickel 多波段拟合中，
`T_floor` 遵循普通拟合参数规则：如果没有放入 `fixed` 或 `priors`，就使用默认
范围 1000--10000 K 参与采样；如果想固定为 4500 K 等具体值，就放入 `fixed`。正向计算的
`params` 省略 `T_floor` 时使用 4500 K。`magnetar` 和
`magnetar_ni` 中的 `f_mag` 如果用户没有显式给
先验，默认固定为 `0.8`；如果需要拟合它，需要给出
`priors={"f_mag": (...)}`，并且不要同时在 `fixed` 中固定它。

### `sigma_int`

`sigma_int` 是 likelihood nuisance parameter，不是物理模型参数。它可以通过
`fixed` 固定，也可以通过 `priors` 采样。

| 观测空间 | 含义 |
|---|---|
| `y_kind="mag"` | 额外星等 scatter |
| `y_kind="flux"` | 用 0.4 ln(10) sigma_int 转换成 fractional flux scatter |

## 关键字参数字典

### `sampler_kwargs`

`emcee` 和 `zeus` 常用键：

| 键 | 含义 |
|---|---|
| `nwalkers` | walker 数量 |
| `nsteps` | production chain 步数 |
| `burnin` | production 前的 burn-in 步数 |
| `thin` | thinning 因子 |
| `seed` | 随机种子 |
| `init` | 初始位置模式或数组 |
| `pool` | 用户传入的并行 pool |
| `progress` | 是否显示采样进度 |

`dynesty` 常用键：

| 键 | 含义 |
|---|---|
| `nlive` | live point 数量 |
| `sample` | dynesty sampling method |
| `bound` | dynesty bounding method |
| `dlogz` | 停止阈值 |
| `maxiter` | 最大迭代数 |
| `maxcall` | 最大 likelihood 调用数 |
| `seed` | 随机种子 |
| `progress` | 是否显示采样进度 |
| `nsamples` | 返回的 posterior sample 数 |
| `add_live` | 是否把 live points 加入 posterior |
| `pool` | 用户传入的并行 pool |
| `queue_size` | dynesty queue size |

### `model_kwargs`

拟合时传给模型计算的选项放在 `model_kwargs` 中。

| 键 | 含义 |
|---|---|
| `t_max_days` | observer-frame 模型计算时长，单位 days |
| `interp_fill` | 插值边界策略；拟合中不允许 `"edge"` |
| `solver_kwargs` | 高级数值网格选项 |

如果省略 `t_max_days`，TransFit 会自动选一个足够覆盖数据和 `t_shift`
允许范围的值。

### `solver_kwargs`

`solver_kwargs` 是高级数值网格接口。

| 键 | 默认值 | 含义 |
|---|---:|---|
| `Nx` | `100` | 空间/网格分辨率参数 |
| `Ny` | `1000` | 时间/网格分辨率参数 |

`Nx` 和 `Ny` 都必须是正整数。

Uniform 保留历史线性节点 `t_i=t_max*i/Ny`；BPL 与 Ia/exponential 使用
嵌套二次网格 `t_i=t_max*(i/Ny)^2`。

对于 `nickel` 模型，`solver_kwargs` 还支持：

| 键 | 默认值 | 含义 |
|---|---|---|
| `density_profile` | `"uniform"` | 密度结构：`"uniform"`、`"bpl"`/`"broken_power_law"` 或 `"exp"`/`"exponential"`/`"ia"`。 |

所有剖面都在热扩散前将 Ni 和 Co 的总衰变功率乘以同一个全局 γ 射线沉积率。
[Wheeler 等（2015），式 6–7](https://arxiv.org/html/1411.5975#S2.E6)

Uniform 使用历史固定外扩散边界，以外边界通量作为 `Lbol`，并令
`Ldirect=0`。BPL 与 Ia/exponential 的输运边界满足

```text
tau(q_ph -> 1) = 2/3。
```

与 `q_ph` 相交的网格层按 cut cell 精确积分。光球后退时暴露出的储存辐射会
显式释放；内部面通量保持守恒；最外活动网格层的 sink 和输出光球光度使用同一个
Marshak 通量。边界内外的放射性源积分严格相加为总 deposited power。整个
抛射物的总光深小于 `2/3` 后，`Lbol` 等于 deposited heating，不使用任何
经验性的尾部归一化。

公开的物理光球为

\[
R_{\rm ph}=R_{\rm out}q_{\rm ph},\qquad
T_{\rm ph}=\left(\frac{L_{\rm photospheric}}
{4\pi\sigma R_{\rm ph}^2}\right)^{1/4}。
\]

这个 BPL/Ia 物理量不加温度地板。Uniform 外边界通过
`density_profile="uniform"` 选择；FLD 和后期模式别名不再是公开选项。

对于 `csm` 模型，`solver_kwargs` 还支持：

| 键 | 默认值 | 含义 |
|---|---:|---|
| `photosphere_mode` | `"tau"` | 仅支持光学深度光球，可省略。 |
| `reverse_shock` | `False` | 在正向激波源项中加入反向激波加热。 |

通过下面的开关加入反向激波：

```python
solver_kwargs={
    "Nx": 100,
    "Ny": 1000,
    "reverse_shock": True,
}
```

开启后的总激波加热功率为

$$
L_{\rm sh}=L_{\rm FS}+L_{\rm RS},\qquad
L_{\rm RS}=2\pi\epsilon_{\rm sh}R_{\rm sh}^{2}\rho_{\rm ej}
\left(v_{\rm ej}-v_{\rm sh}\right)^3.
$$

反向激波与正向激波使用相同的活动时间、源项位置、沉积核和扩散处理。该开关
只改变加热源，不改变薄壳动力学。使用 `return_full=True` 时，
`L_forward_shock` 和 `L_reverse_shock` 分别给出两部分瞬时加热功率。

#### 三个 CSM 模型共用守恒移动源项

`csm`、`csm+ni`、`ia_csm` 在总光度、多波段、指定时刻预测和拟合中共用同一求解器。
无需指定求解模式。公开接口不再接受 `solver_mode`、`boundary_buffer_fraction` 和
`cooling_mapping`。旧拟合若使用其他算法，请用原版复现。纯 CSM 的内半径为
$100 R_\odot$，含 Ni 模型通过 `R_csm_in` 指定。

相互作用阶段保持原始 CSM 密度，不计算激波压缩、平流或膨胀功。激波沿轨迹逐层注热，
每步按扫过的质量积分，分给相邻单元。激波两侧的扩散方向由能量密度梯度决定，
内边界为零通量。三个模型均采用薄壳动力学，初始速度由冲压平衡给出，
数值初始壳质量至多为抛射物质量的 $10^{-8}$。穿出后关闭激波加热，直接沿用各层剩余内能，
继续同模膨胀、绝热做功与扩散。此近似无法预测激波压缩后真实的密度和速度分布。

组合模型从爆炸时刻开始计算，接触前将抛射物光度注入 CSM 内边界，忽略空腔光行时。
首个输出点为第一个扩散步的末端。接触节点读取瞬时通量，避免提前计入后续激波加热。
接触前的时间步计入 Ny，最多占总预算的四分之一。

从首次接触到激波穿出 CSM（含该时刻），激波热化功率和含 Ni 模型的抛射物输出光度
都注入扩散网格。功率在激波位置计算，沉积位置向内偏移初始 CSM 宽度的 1%，
最内限制在内边界。这个固定偏移可能推迟紧致、大质量 CSM 的光度峰值。

光度采样半径和黑体半径先取光深 2/3 处，随后跟随正向激波，
穿出后跟随膨胀外缘。求解器对径向单元外侧的界面光度插值。若局部网格间距
超过热源偏移量，则提前向下一外侧界面插值，避免采到热源内侧通量。

总光度和多波段共用 `L_bol = max(L_bol_diffusion, 0)`。
穿出前，组合模型在同一半步半径上对时间步两端的通量取平均，再插值回输出时刻。
从穿出时刻起读取外表面通量。抛射物光度在最后的共动沉积位置继续注入膨胀网格，
`L_ni_direct` 始终为零。
网格能量守恒检查使用外边界光度 `L_surface`。局部光球光度的时间积分
可能与网格外边界的累计逃逸能量不同。后者按 `dE_escaped` 累加，包含隐式半步的贡献。

高级用法适用于 `csm`、`csm+ni` 和 `ia_csm`。

```python
lc = tf.lightcurve_bol(model="ia_csm", params=params, z=z, include_surface=True)
t_days, Lbol, L_surface = lc.t_days, lc.Lbol, lc.L_surface
```

默认结果不含 `L_surface`。开启后，该数组给出与 `Lbol` 逐点对应的外边界瞬时光度
（erg/s），时间为观测者系天数。这个选项不改变 `Lbol`、光谱能量分布或拟合。

基准网格有 100 个两端加密的径向有限体积单元，另有两个边界值。1000 个时间步
在有冷却时分给相互作用和冷却各一半，额外的光球穿越点计入 `extra_steps`。
两阶段都使用 Crank–Nicolson。穿出前用对数时间的四次幂网格，冷却时间点按十二次幂分布以解析快速变化，
第一步用两个后向欧拉半步启动。任一阶段出现负内能时用两个后向欧拉半步重算该步，
分别记录在 `interaction_implicit_retry` 和 `cooling_implicit_retry` 中。

直接调用 `CSMModel.calculate_light_curve(..., return_full=True)` 可逐步检查
`E_heat = E_rad + E_escaped + E_pdv`。其中 `E_rad` 是网格中的剩余辐射内能，
`E_escaped` 是累计逃逸能量。`L_sh_heat` 是瞬时值，积分注热时使用
`L_sh_step_average` 和从 `initial_time_s` 开始的时间间隔。
加上 `store_history=True` 可比较两阶段共用的穿出剖面。
含 Ni 模型用 `E_injected = E_heat + cumsum(dE_ni_injected)` 代替上式左端。
穿出后的直接光度不计入 CSM 能量账。

#### CSM 抛射物与拟合参数

CSM 抛射物采用内外双幂律密度结构，外层指数为 `n`，内层指数为 `delta`。
正向计算省略它们时默认使用 `n=10`、`delta=0`。在 `fit_bol` 和
`fit_multiband` 中，这两个参数也默认固定；显式写入 `priors` 后才进入采样，
写入 `fixed` 则使用指定的固定值。例如：

```python
priors = {
    "n": (7.0, 14.0),
    "delta": (0.0, 2.0),
}
```

物理约束为 `n > 5`、`n > s` 和 `0 <= delta < 3`。

若 CSM 的总径向光学深度不超过 `2/3`，则超出当前扩散模型的适用范围。正向
计算会给出物理域错误；拟合会把该样本记为 `-inf`，不会终止采样器。
CSM 的多波段拟合固定 `T_floor`，温度由光度和辐射半径决定。

对于 nickel 模型，`delta` 和 `n` 是物理模型参数，不属于求解器选项：

| 参数 | 默认值 | 默认先验范围 | 含义 |
|---|---:|---:|---|
| `delta` | `0.0` | `[0.0, 2.9]` | BPL 内层密度指数，物理要求 `0 <= delta < 3`。 |
| `n` | `10.0` | `[5.1, 14.0]` | BPL 外层密度指数，物理要求 `n > 5`。 |

正向计算中若省略，默认使用 `delta=0`、`n=10`。在 `fit_bol` 和
`fit_multiband` 中，即使选择 `density_profile="bpl"`，这两个参数默认也保持
固定。只有用户显式把某个参数写入 `priors`，该参数才进入采样；写入 `fixed`
则使用指定的固定值。uniform 和 exponential 模式不使用 `delta,n`，并拒绝
对它们进行采样。

BPL 使用拟合中的 `M_ej` 和 `v_ej` 归一化：在转折点 `x=1` 内侧
`rho/rho_t = x**(-delta)`，外侧为 `x**(-n)`。
历史 Uniform 求解器使用 `1 <= x <= 10^4`，等价于
`10^-4 <= q=x/10^4 <= 1`，并采用 Crank--Nicolson。BPL 和指数轮廓使用公共
`q` 坐标及 backward Euler；`q_t=v_t/v_max=1/3` 和
`q_e=v_e/v_max=1/12` 写入 `eta(q)`。

三种轮廓都在初始外半径 `R_0` 截止。密度尺度和速度尺度由有限区间内的质量、
动能积分共同确定，因此计算区域内严格恢复输入的 `M_ej` 和
`E_K=0.5*M_ej*v_ej**2`，不再假设无穷远处还有抛射物质量。

`f_ni` 定义为 Ni 混合区外边界的拉格朗日质量坐标：
`f_ni=M(<x_Ni)/M_ej`。程序会根据 uniform、BPL 和指数密度轮廓分别反解
对应的半径/速度坐标 `x_Ni`，在该截止位置以内采用常数 Ni 质量分数，并按密度
加权的质量积分重新归一化，保证积分 Ni 质量仍为 `M_ni`。因此 `f_ni=0.8`
表示计算区域内80%的抛射物质量，不一定满足 `x_Ni/x_max=0.8`。

指数轮廓调用示例：

```python
tf.lightcurve_bol(
    model="nickel",
    params=params,
    z=0.001728,
    solver_kwargs={"density_profile": "ia"},
)
```

在 `fit_bol` 和 `fit_multiband` 中，exponential/Ia 轮廓不采样 `R_0`，默认固定为
白矮星半径 `R_0=0.01 R_sun`。用户可以用 `fixed={"R_0": value}` 覆盖默认值；
如果把 `R_0` 放进 `priors`，接口会直接报错。模型时间网格从爆炸时刻 `t=0`
开始，`R_0/v_max` 只作为膨胀时间尺度。

对于纯放射性 Ia 模型（`E_Th_in=0`），回归参数下把固定半径从 `0.01` 改为
`1 R_sun`，五天后的光度差异小于约 0.2%。若初始热能非零，最初几天可能对
半径非常敏感，因此在激波冷却问题中不能认为两者总是等价。

拟合时只在 `model_kwargs` 中选择 BPL，`delta,n` 默认仍固定：

```python
result = tf.fit_bol(
    data=data,
    model="nickel",
    model_kwargs={"solver_kwargs": {"density_profile": "bpl"}},
)

assert "delta" not in result.param_names
assert "n" not in result.param_names
assert result.fixed["delta"] == 0.0
assert result.fixed["n"] == 10.0
```

若要拟合密度指数，必须显式给出
`priors={"delta": (0.0, 2.0), "n": (6.0, 12.0)}`；也可以只启用其中一个。
两者都是连续实数参数，物理限制分别为 `0 <= delta < 3` 和 `n > 5`。
完整的选择表、兼容行为和可复现图片见
[v0.2.0 更新日志](changelog_chinese.md#v020--2026-07-31)。

## SED 选项

默认多波段 SED 是 `BlackbodySED`。

```python
from transfit.modules.sed import BlackbodySED, CutoffBlackbodySED

sed = BlackbodySED()
sed = CutoffBlackbodySED(
    cutoff_wavelength_A=3000.0,
    uv_slope=2.0,
    min_factor=0.0,
)
```

`CutoffBlackbodySED` 会对短波端施加 cutoff：

```text
L_nu_cutoff = C(lambda_rest) * L_nu_blackbody
```

其中：

```text
C(lambda) = 1                                      for lambda >= lambda_cut
C(lambda) = max(f_min, (lambda/lambda_cut)^a)      for lambda < lambda_cut
```

| 符号 | API 参数 |
|---|---|
| `lambda_cut` | `cutoff_wavelength_A` |
| `a` | `uv_slope` |
| `f_min` | `min_factor` |

设置 `min_factor=0` 时就是纯 power-law cutoff。

## FitResult 字段

`fit_bol` 和 `fit_multiband` 返回 `FitResult`。

如果 `t_shift` 参与拟合采样，它会直接出现在 `res.param_names`，也会出现在
`res.best_params`、`res.best_params_raw`、`res.median_params` 和
`res.best_fit["params"]` 等参数字典里。

| 字段/属性 | 含义 |
|---|---|
| `res.best_params` | 四舍五入后的 best-fit 参数字典 |
| `res.best_params_raw` | 全精度 best-fit 参数字典 |
| `res.median_params` | posterior median 参数字典 |
| `res.best_fit` | 包含参数、误差、best log probability 和 best sample 的紧凑记录 |
| `res.best_index` | best posterior sample 的索引 |
| `res.best_log_prob` | best log posterior 值 |
| `res.best_sample` | `res.param_names` 顺序下的原始 best sample 向量 |
| `res.samples` | 展平后的 posterior samples |
| `res.log_prob` | 每个 sample 的 log posterior |
| `res.meta` | sampler、prior、model、SED 和 context 元数据 |

## 引用规则

所有模型都应引用 TransFit 论文。使用 `csm` 模型时，还应额外引用
TransFit-CSM 论文。BibTeX 和模型引用规则见
[model citation guide](https://github.com/YuHaoZhang01/TransFit/blob/main/docs/model_citations.md)。
