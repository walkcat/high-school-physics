# 高中物理绘图手册 · plot-recipes

**两种调用方式**：
- Python（推荐）：`import sys; sys.path.insert(0, "/var/minis/skills/high-school-physics/scripts"); import plot_mech; plot_mech.draw_fbd(spec_dict, out=".../fbd.png")` —— 直接传 dict，最灵活。
- CLI：`python3 plot_mech.py fbd spec.json --out fbd.png [--pdf]` —— 传 JSON 文件。
所有函数返回 PNG 路径（300 dpi）；`pdf=True` 同时输出 PDF；输出目录用 `HSP_OUT` 环境变量或 `out=` 绝对路径。

> ⚠ mathtext 里不能写中文：`$F_{合}$` ❌ → `$F$合` ✔；单位写 `$m·s^{-2}$`，不要 `⁻²`。

---

## 一、力学 · plot_mech.py

### 1. `draw_fbd` 物体受力分析图 / `fbd`
```json
{"object":{"shape":"block","w":0.9,"h":0.6,"label":"m"},
 "forces":[{"name":"G","dir":-90,"mag":1.0,"label":"$G=mg$"},
           {"name":"N","dir":90,"mag":1.0},
           {"name":"f","dir":180,"mag":0.5},
           {"name":"F","dir":0,"mag":0.8,"note":"推力"}],
 "force_scale":1.0, "show_axes":false}
```
- `shape`: `block`（矩形）/`sphere`/`point`；`dir` 度数（0 向右，90 向上，180 向左，-90 向下）
- `mag` 是相对长度（按比例画）；`at:[x,y]` 指定作用点（不给则自动贴到物体边界对应方向）
- **只写题目中实际有的力**（重力、支持力、摩擦力、拉力、推力、电场力、安培力…）

### 2. `draw_decompose` 力的合成/正交分解 / `decompose`
```json
{"mode":"decompose","vectors":[{"name":"F","dir":37,"mag":1.0}]}
{"mode":"sum","vectors":[{"name":"$F_1$","dir":0,"mag":1.0},{"name":"$F_2$","dir":90,"mag":0.8}]}
```
- decompose：画 F 及其 Fx=Fcosθ、Fy=Fsinθ 分量（虚线投影 + 两个彩色分量箭头）
- sum：平行四边形法则，合力红色

### 3. `draw_incline` 斜面受力分析 / `incline`
```json
{"angle":30,"G":9.8,"mu":0.2,"F":0,"Fdir":"up","show_components":true,"len_N":0.9}
```
- 画斜面三角、物块、G（竖直向下）、N（垂直斜面）、f=μN（沿斜面向上，若给 mu）、可选 F
- `show_components`: 画 mg sinθ（沿斜面向下）和 mg cosθ（垂直斜面）虚线分量
- `Fdir`: `up`/`down`/`horizontal`；`len_N` 控制 N 箭头长短

### 4. `draw_connected` 连接体 / `connected`
```json
{"m1":2,"m2":3,"F":10,"mu1":0,"mu2":0.2,"angle":0}
```
- `angle=0` 水平面两物块绳相连，F 拉 m1；`angle>0` 斜面连接体

### 5. `draw_pulley` 滑轮 / `pulley`
```json
{"type":"atwood","m1":2,"m2":3,"show_forces":true}
{"type":"fixed","m1":2,"m2":3}
{"type":"movable"}
```

### 6. `draw_circular` 圆周运动受力 / `circular`
```json
{"kind":"horizontal","R":1.0,"angle":30}
{"kind":"vertical","R":1.0,"pos":"bottom"}        // pos: bottom|top|side
{"kind":"conical","theta":30}
```

---

## 二、运动学 · plot_kin.py

### 7. `draw_xt` 位移—时间图像 / `xt`
```json
{"segments":[{"t0":0,"t1":2,"x0":0,"v":2},{"t0":2,"t1":4,"x0":4,"v":0},{"t0":4,"t1":6,"x0":4,"v":-2}],
 "points":[{"t":2,"x":4,"label":"A"}]}
```
段内可给 `a`（匀变速段：x=x0+v(t−t0)+½a(t−t0)²）；每段自动标斜率 v。

### 8. `draw_vt` 速度—时间 / `vt`
```json
{"segments":[{"t0":0,"t1":2,"v0":0,"a":2},{"t0":2,"t1":4,"v0":4,"a":0},{"t0":4,"t1":6,"v0":4,"a":-2}],
 "show_area":true,"show_slope":true}
```
自动填色面积（=位移）并写每段位移数值与总面积，标每段斜率 a。

### 9. `draw_at` 加速度—时间 / `at`
```json
{"segments":[{"t0":0,"t1":2,"a":2},{"t0":2,"t1":4,"a":0},{"t0":4,"t1":6,"a":-2}]}
```

### 10. `draw_freefall` 自由落体 / `freefall`
```json
{"H":20,"g":9.8}
```
左右双图：h-t（抛物线）与 v-t（直线，斜率 g）。

### 11. `draw_throw_up` 竖直上抛 / `throw_up`
```json
{"v0":20,"g":9.8}
```
左 h-t（抛物线，标最高点 t=v0/g、H=v0²/2g、落回 2v0/g）、右 v-t（标 t 轴交点、上面积/下面积含义）。

### 12. `draw_projectile` 平抛/斜抛轨迹 / `projectile`
```json
{"v0":10,"h":20,"g":9.8,"show_velocity":true}
{"v0":20,"h":0,"angle":45,"g":9.8}
```
- 画真实轨迹（抛物线）、v₀ 分解、落地速度、水平位移 x、高度 h、t=√(2h/g)
- **这张是轨迹图（x-y），不是 x-t 图**

### 13. `draw_multistage` 多阶段 / `multistage`
```json
{"mode":"vt","stages":[{"name":"匀加速","t0":0,"t1":2,"v0":0,"a":2},{"name":"匀速","t0":2,"t1":4,"v0":4,"a":0}]}
{"mode":"timeline","stages":[{"name":"匀加速","t0":0,"t1":2,"cond":"2 s 后撤去 F"}, ...]}
```
`cond` 写阶段转换条件（会标在时间线上）。

### 14. `draw_catchup` 追及相遇 / `catchup`
```json
{"a":{"x0":0,"v":4},"b":{"x0":10,"v":1},"t_max":10,"mode":"x"}
{"a":{"x0":0,"v":0,"a":1},"b":{"x0":0,"v":6},"mode":"v"}
```
- mode `x`：x-t 曲线，交点=相遇，标 Δx_max（v 相等时）
- mode `v`：v-t 曲线，交点=速度相等（距离极值时刻）

---

## 三、振动与波 · plot_wave.py

### 15. `draw_shm` 简谐运动图像 / `shm`
```json
{"A":0.1,"T":2.0,"phi0":0.0,"t_max":6,"x_unit":"m"}
```
x(t)=A sin(ωt+φ0)：标 A、−A、周期箭头、极大/零点/极小（v=0 或 |v| 最大）。

### 16. `draw_wave` 波形图 / `wave`
```json
{"A":0.1,"lambda":0.8,"x_max":2.4,"phase":"right"}
```
y-x 图：标波长 λ 箭头、传播方向、质点 P 及速度方向（斜率判方向）。

### 17. `draw_compare` 振动图 vs 波形图 / `compare`
```json
{"A":0.1,"T":2.0,"lambda":0.8}
```

### 18. `draw_interference` 叠加/干涉 / `interference`
```json
{"kind":"superpose","A1":1,"A2":0.8,"k1":2,"k2":2,"phi":0.6}
{"kind":"double","d":2.0,"lambda":1.0,"x_max":10}
```

---

## 四、电磁学 · plot_em.py

### 19. `draw_field` 电场线及等势线 / `field`
```json
{"kind":"point","q":1}
{"kind":"uniform","E":100,"d":0.02}
{"kind":"dipole","q1":1,"q2":-1,"sep":2}
{"kind":"same","q1":1,"q2":1,"sep":2}
```

### 20. `draw_charge` 带电粒子受力 / `charge`
```json
{"kind":"deflect","q":1,"E":100,"v0":100000}
{"kind":"accelerate","q":1,"E":100}
```

### 21. `draw_circuit` 电路 / `circuit`
```json
{"kind":"series","E":12,"r":1,"R1":4,"R2":6}
{"kind":"parallel","E":12,"r":1,"R1":4,"R2":6}
{"kind":"mixed","E":12,"R1":4,"R2":6,"R3":3}
{"kind":"internal","E":12,"r":1,"R1":4}
```

### 22. `draw_iu` I-U 特性曲线 / `iu`
```json
{"kind":"resistor","R":5,"I_max":2}
{"kind":"bulb","I_max":1.5}
{"kind":"emf","E":12,"r":1}
{"kind":"load","E":12,"r":1,"R":5}
{"kind":"series_parallel","R1":4,"R2":6}
```

### 23. `draw_magfield` 磁场/磁感线 / `magfield`
```json
{"kind":"uniform","B":0.5,"direction":"out"}     // out|in|up|down
{"kind":"wire"}
{"kind":"loop","direction":"out"}
```

### 24. `draw_charged` 带电粒子轨迹 / `charged`
```json
{"field":"mag","B":0.01,"q":1.6e-19,"m":1.67e-27,"v":1000000,
 "direction":"in","region":{"x0":-2.2,"x1":2.2,"y0":0,"y1":2.2},"R":0.8}
```
- 磁场区域（`region` 矩形）内铺⊙/⊗；轨迹为区域内的圆弧；标圆心 O、R、v、F=qvB
- 方向：B 向里(in)、正电荷 v 向右 → 粒子向上偏（逆时针）；B 向外 → 向下偏
- `R` 可省，自动 R=mv/(qB)

### 25. `draw_induction` 电磁感应过程 / `induction`
```json
{"kind":"rod","L":0.5,"v":2,"B":0.5,"R":1,"direction":"in"}
{"kind":"cross","v":2,"B":0.5}
{"kind":"loop"}
```

### 26. `draw_ac` 交变电流 / `ac`
```json
{"Em":311,"f":50,"kind":"e","R":10}
```
标 Em、Erms=Em/√2、T。

---

## 五、其他 · plot_misc.py

### 27. `draw_gas` 气体状态变化 / `gas`
```json
{"coords":"pV","cycle":[[1,1],[2,1],[2,2],[1,2],[1,1]],"labels":["A","B","C","D","A"]}
```
`coords`: `pV` / `VT` / `pT`。

### 28. `draw_optics` 光路/成像 / `optics`
```json
{"kind":"lens","f":2,"u":3,"h":1,"convex":true}
{"kind":"refract","n1":1,"n2":1.5,"theta":45}
{"kind":"mirror","u":3,"h":1}
{"kind":"total"}
```

### 29. `draw_apparatus` 实验装置 / `apparatus`
```json
{"kind":"ticker"}        // ticker | incline_cart | pendulum | circuit_exp
```

### 30. `draw_datacurve` 实验数据曲线 / `datacurve`
```json
{"x":[1,2,3,4,5],"y":[0.95,2.1,3.0,3.9,5.05],"xlabel":"$F$ / N","ylabel":"$a$ / (m·s$^{-2}$)",
 "slope_meaning":"斜率 $k=1/m$ → $m=1/k$","fit":true,"fit_through_zero":true}
```

### 31. `draw_process` 综合过程图 / `process`
```json
{"stages":[{"name":"释放","t0":0,"t1":1,"v0":0,"a":5,"desc":"仅受 F 与摩擦"},
           {"name":"匀速","t0":1,"t1":3,"v0":5,"a":0,"desc":"F 撤去后 a=0"}]}
```

### 32. `draw_atom` 原子物理图 / `atom`
```json
{"kind":"levels","n_max":4,"E1":-13.6}
{"kind":"photoelectric","W0":2.0}
```
`levels`：氢原子能级图 + 允许跃迁箭头（E1 默认 −13.6 eV）；`photoelectric`：E_k–ν 图（W0 单位 eV，斜率=h，横截距=截止频率）。

---

## 常用组合
- 受力图 + 运动图 + 数据：`fbd` 看受力 → `vt/xt` 看运动 → `verify.py` 验证
- 多阶段：`multistage`（timeline 写阶段条件）+ 每关键阶段 `fbd`
- 磁场圆周：`charged` 画轨迹 → `verify.py charged` 核对 r、T
- 带电粒子偏转：先 `charge`（受力图）再解析计算
- 图像题：`xt`/`vt`/`shm`/`wave` 直接还原题给图像 → 标斜率面积

---

## 六、升级补充（2026-12-24）

### `charged` 带电粒子（扩展）
```json
{"field":"mag","direction":"in","region":{"shape":"circle","cx":0,"cy":0,"r":1.5},"R":1.0}
{"field":"mag","direction":"in","region":{"x0":-2,"x1":2,"y0":-1.5,"y1":1.5},"R":1.2,"v_angle":30,"entry":[-1.0,-1.0]}
{"field":"em","E":1000,"B":0.01,"v":100000,"q":1.6e-19,"m":1.67e-27,"direction":"out"}
```
- `region` 可为矩形 `{x0,x1,y0,y1}` 或圆 `{"shape":"circle","cx","cy","r"}`
- `v_angle` 入射角（度）；`entry` 入点；`field="em"` 正交电磁场（qE=qvB → 直线速度选择器；否则摆线，数值积分）

### `graph` 通用电路图（节点-边拓扑）
```json
{"nodes":{"A":[0,0],"B":[6,0],"C":[6,3],"D":[0,3]},
 "edges":[["A","B","rheostat","$R$滑"],["B","C","switch","S"],
          ["C","D","R","$R_x$"],["D","A","battery","$E=6$ V, $r=0.5\\Omega$"]]}
```
元件类型 `R/lamp/battery/switch/A/V/rheostat/C/source/wire`；每条边把元件画在线段中点，两端引线到节点；度≥3 的节点自动打点。
标注意 `$R$滑`（中文在 `$` 外），不要 `$R_{滑}$`。

### `optics` lens / mirror 扩展
```json
{"kind":"lens","f":2,"u":5,"h":1,"convex":true}     // 三条特殊光线：平行→F'；过光心；过F→平行
{"kind":"lens","f":2,"u":1.2,"h":0.8,"convex":true} // u<f 虚像正立放大
{"kind":"lens","f":2,"u":3,"h":1,"convex":false}    // 凹透镜
{"kind":"mirror","f":2,"u":3,"h":1,"convex":true}   // 凹面镜（实像倒立）
{"kind":"mirror","f":2,"u":3,"h":1,"convex":false}  // 凸面镜（虚像正立缩小）
```

### `interference` double 双波源干涉（真实波场）
```json
{"kind":"double","d":2.0,"lambda":1.0,"x_max":10}
```
用 `sin(kr)/√r` 数值场 + 红实线（Δr=nλ 加强）/灰虚线（Δr=(n+½)λ 减弱）。

### `verify.py` 升级子命令
```bash
python3 verify.py units "0.5*m*v^2" --expect "E_k"    # 量纲（SI 基本量纲 M L T I Θ N）
python3 verify.py grav --r 4.2e7 --M 5.97e24
python3 verify.py transformer --U1 220 --n1 1000 --n2 50
python3 verify.py collision --m1 1 --v1 4 --m2 2 --v2 0
python3 verify.py atom --E_high 21.79e-19 --E_low 0   # 能级差单位 J（eV×1.6e-19），也可 --t --T_half --N0
python3 verify.py double_slit --lam 6e-7 --d 2e-4 --L 1
python3 verify.py lens_group --f1 10 --u 15 --f2 20 --d 40   # d 不能等于 v1（否则 u2=0）
```
量纲符号别名：m/L/t/v/a/F/N/W/E_k/P/k/mu/A/V/U/I/q/B/C/R/E 等（详见 `verify._unit_dimensions`）；`L` 默认长度（电感应写 `L_ind`）。

### `plot_mech.auto_fbd(text)`
只做“关键词→受力清单”的粗提示（不自动画图）：`auto_fbd("粗糙斜面上的物块受到拉力")` 打印清单；必要时 `.draw(out=...)` 才出图。**仍须人工确认方向/作用点**。
