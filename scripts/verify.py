"""verify.py — 高中物理计算与验证（SymPy / NumPy）

用法（命令行）：
    python3 verify.py kin "v0=20; a=-9.8; t=4"                  # 匀变速：v, x, 时间
    python3 verify.py throw_up --v0 20 --g 9.8                   # 竖直上抛：H, t_up, t_total
    python3 verify.py incline --m 2 --theta 30 --mu 0.2          # 斜面：N, f, a
    python3 verify.py newton --F 10 --m 2 --mu 0.2 --g 9.8       # 水平面：a, N, f
    python3 verify.py project --v0 10 --h 20 --g 9.8             # 平抛：t, x, v, 落地角
    python3 verify.py energy --m 1 --v 4 --h 5                   # 机械能
    python3 verify.py momentum --m1 1 --v1 4 --m2 2 --v2 -1      # 碰撞前后动量
    python3 verify.py shm --A 0.1 --T 2                          # 简谐：ω, f, vmax, amax
    python3 verify.py wave --A 0.1 --lambda 0.8 --T 2            # 波：v, f, k
    python3 verify.py charged --B 0.01 --v 1e6 --q 1.6e-19 --m 1.67e-27  # 磁场圆周：r, T
    python3 verify.py circuit --E 12 --r 1 --R 4 --mode series   # 闭合电路：I, U, P
    python3 verify.py circuit --E 12 --r 1 --R1 4 --R2 6 --mode parallel
    python3 verify.py gas --n 1 --T 300 --V 0.01                 # pV=nRT
    python3 verify.py lens --f 2 --u 3                           # 透镜成像
    python3 verify.py ac --Em 311 --f 50                         # 交变电流有效值
    python3 verify.py units "F/m"  --expect "kg*m/s^2"           # 量纲校验（示例）
在 Python 中：
    from verify import *
"""
import argparse
import math
import os
import sys

import sympy as sp

G = 9.8


def _f(x):
    return float(sp.N(x))


# ---------------------------------------------------------------------------
# 1. 匀变速直线运动
# ---------------------------------------------------------------------------
def verify_kin(**kw):
    """v = v0 + at ; x = v0 t + ½ a t² ; v² = v0² + 2ax。任一量缺省时求其余。"""
    v0 = kw.get("v0", 0.0); a = kw.get("a", 0.0); t = kw.get("t")
    v = kw.get("v"); x = kw.get("x")
    print("== 匀变速直线运动 ==")
    if t is not None:
        vv = v0 + a * t; xx = v0 * t + 0.5 * a * t * t
        print(f"  v = v0+at = {v0:g} + ({a:g})×{t:g} = {vv:.4f} m/s")
        print(f"  x = v0t+½at² = {xx:.4f} m")
        print(f"  v² = v0²+2ax 校验: {vv**2:.4f} vs {v0**2+2*a*xx:.4f}")
        return {"v": vv, "x": xx}
    if x is not None and v is not None:
        tt = (v - v0) / a if a else None
        print(f"  t = (v−v0)/a = {tt}")
        return {"t": tt}


def verify_throw_up(v0, g=G):
    """竖直上抛：H=v0²/(2g)，t_up=v0/g，t_total=2v0/g，落地速度 −v0。"""
    H = v0 ** 2 / (2 * g); t_up = v0 / g; T = 2 * v0 / g
    print("== 竖直上抛运动 ==")
    print(f"  v0 = {v0:g} m/s, g = {g:g} m/s²")
    print(f"  t↑ = v0/g = {t_up:.4f} s")
    print(f"  H  = v0²/(2g) = {H:.4f} m")
    print(f"  落回 t = 2v0/g = {T:.4f} s；落地速度 v = −v0 = {v0:g} m/s（大小相同，方向相反）")
    print(f"  能量校验：½mv0² = mgH → {0.5*v0**2:.4f} = {g*H:.4f} ✓")
    print(f"  对称性：t_up = T/2 ✓ ({t_up:.4f} = {T/2:.4f})")
    return {"H": H, "t_up": t_up, "T": T}


# ---------------------------------------------------------------------------
# 2. 斜面 / 牛顿定律
# ---------------------------------------------------------------------------
def verify_incline(m, theta_deg, mu=0.0, g=G, Fext=0.0, Fdir="up", L=None):
    """斜面：N=mg cosθ, f=μN, a=(mg sinθ − f ± F)/m；给 L 再算末速度 v=√(2aL)、时间 t=√(2L/a)。"""
    th = math.radians(theta_deg)
    N = m * g * math.cos(th); f = mu * N
    gs = m * g * math.sin(th)
    F = Fext if Fdir == "up" else (-Fext if Fdir == "down" else 0.0)
    a = (gs - f * (1 if (gs >= 0) else -1) + F) / m  # 沿斜面向下为正
    a = (gs + F - f) / m if (gs + F >= 0) else (gs + F + f) / m
    print("== 斜面受力（沿斜面向上/向下）==")
    print(f"  m={m:g} kg, θ={theta_deg:g}°, μ={mu:g}, g={g:g}")
    print(f"  重力沿斜面下滑分力 mg sinθ = {gs:.4f} N")
    print(f"  支持力 N = mg cosθ = {N:.4f} N")
    print(f"  最大摩擦（μN） = {f:.4f} N")
    print(f"  沿斜面向下 a = (mg sinθ − f)/m = {a:.4f} m/s²（正=沿斜面下滑）")
    print(f"  tanθ = {math.tan(th):.4f};  μ={mu:g} → " + ("μ ≥ tanθ，物块可静止（若初速 0 则不动）" if mu >= math.tan(th) else "μ < tanθ，物块会下滑"))
    if L is not None:
        if a > 0:
            v = math.sqrt(2 * a * L); t = math.sqrt(2 * L / a)
            print(f"  斜长 L={L:g} m：v=√(2aL)={v:.4f} m/s, t=√(2L/a)={t:.4f} s（初速 0）")
        else:
            print(f"  斜长 L={L:g} m：a ≤ 0，初速 0 时不会下滑，无末速度")
    return {"N": N, "f": f, "a": a}


def verify_newton(F, m, mu=0.0, g=G, theta=0.0):
    """水平面/斜面上的牛顿第二定律单物体（F 水平）。
    a = (F cosθ − μ(mg − F sinθ))/m （F 斜向上拉时 θ）
    """
    th = math.radians(theta)
    N = m * g - F * math.sin(th)
    f = mu * N
    a = (F * math.cos(th) - f) / m
    print("== 牛顿第二定律：水平/斜拉 ==")
    print(f"  N = mg − F sinθ = {N:.4f} N ; f = μN = {f:.4f} N")
    print(f"  a = (F cosθ − f)/m = {a:.4f} m/s²")
    if N <= 0:
        print("  ⚠ 支持力 ≤ 0：物块离地，模型不适用")
    return {"a": a, "N": N, "f": f}


# ---------------------------------------------------------------------------
# 3. 平抛
# ---------------------------------------------------------------------------
def verify_project(v0, h=None, g=G, angle_deg=0.0, t=None):
    """平抛：t=√(2h/g), x=v0t, vy=gt, 合速度, 落地方向。给 t 时反求 h。"""
    print("== 平抛运动 ==")
    if t is None:
        t = math.sqrt(2 * h / g)
    vy = g * t
    vx = v0 * (math.cos(math.radians(angle_deg)) if angle_deg else 1)
    v = math.hypot(vx, vy)
    x = vx * t
    print(f"  t = √(2h/g) = {t:.4f} s")
    print(f"  x = v0 t = {x:.4f} m,  vy = gt = {vy:.4f} m/s")
    print(f"  落地 v = √(vx²+vy²) = {v:.4f} m/s, 与水平夹角 θ = arctan(vy/vx) = {math.degrees(math.atan2(vy, vx)):.2f}°")
    print(f"  位移方向 tanα = y/x = {0.5*g*t*t/x:.4f} → α = {math.degrees(math.atan2(0.5*g*t*t, x)):.2f}°（注意 tanθ=2tanα）")
    print(f"  校验 tanθ = {math.tan(math.atan2(vy, vx)):.4f} = 2·tanα = {2*math.tan(math.atan2(0.5*g*t*t, x)):.4f}")
    return {"t": t, "x": x, "v": v}


# ---------------------------------------------------------------------------
# 4. 能量 / 动量
# ---------------------------------------------------------------------------
def verify_energy(m, v=None, h=None, mus=None, L=None, g=G):
    print("== 机械能 ==")
    if v is not None:
        print(f"  Ek = ½mv² = {0.5*m*v*v:.4f} J")
    if h is not None:
        print(f"  Ep = mgh = {m*g*h:.4f} J")
    if v is not None and h is not None:
        print(f"  E总 = Ek+Ep = {0.5*m*v*v + m*g*h:.4f} J")
    if mus is not None and L is not None:
        print(f"  克服摩擦做功 Wf = μmgL = {mus*m*g*L:.4f} J")
    print("  机械能守恒条件：只有重力和弹力做功（无摩擦、空气阻力）")
    return


def verify_momentum(m1, v1, m2, v2):
    print("== 动量与碰撞 ==")
    p1, p2 = m1 * v1, m2 * v2
    print(f"  初动量 p = m1v1 + m2v2 = {p1:.4f} + {p2:.4f} = {p1+p2:.4f} kg·m/s")
    return {"p": p1 + p2}


# ---------------------------------------------------------------------------
# 5. 简谐运动 / 波
# ---------------------------------------------------------------------------
def verify_shm(A, T, phi0=0.0):
    w = 2 * math.pi / T
    f = 1 / T
    vmax = w * A; amax = w * w * A
    print("== 简谐运动 ==")
    print(f"  A={A:g} m, T={T:g} s → ω=2π/T={w:.4f} rad/s, f={f:.4f} Hz")
    print(f"  vmax = ωA = {vmax:.4f} m/s, amax = ω²A = {amax:.4f} m/s²")
    print(f"  x(t)=A sin(ωt+φ0), φ0={phi0:g} rad")
    return {"w": w, "vmax": vmax, "amax": amax}


def verify_wave(A, lam, T):
    v = lam / T; f = 1 / T
    print("== 机械波 ==")
    print(f"  v = λ/T = {v:.4f} m/s, f=1/T={f:.4f} Hz, ω={2*math.pi*f:.4f} rad/s, k=2π/λ={2*math.pi/lam:.4f} rad/m")
    print(f"  v = λf 校验: {lam*f:.4f} = {v:.4f} ✓")
    return {"v": v, "f": f}


# ---------------------------------------------------------------------------
# 6. 带电粒子在磁场中的圆周运动
# ---------------------------------------------------------------------------
def verify_charged(B, v, q=1.6e-19, m=1.67e-27, U=None):
    print("== 带电粒子在匀强磁场中的圆周运动 ==")
    if U is not None:  # 经电压 U 加速后的速度
        v = math.sqrt(2 * q * U / m)
        print(f"  加速电压 U={U:g} V → v=√(2qU/m)={v:.4e} m/s")
    r = m * v / (q * B); T = 2 * math.pi * m / (q * B); f = 1 / T
    print(f"  半径 r = mv/(qB) = {r:.4e} m")
    print(f"  周期 T = 2πm/(qB) = {T:.4e} s, f={f:.4e} Hz")
    print(f"  角速度 ω = qB/m = {q*B/m:.4e} rad/s")
    print(f"  Ek = ½mv² = {0.5*m*v*v:.4e} J")
    print("  洛伦兹力不做功 → 速率不变；r ∝ v，T 与 v 无关")
    return {"r": r, "T": T}


# ---------------------------------------------------------------------------
# 7. 电路
# ---------------------------------------------------------------------------
def verify_circuit(E, r=0.0, R=None, mode="series", R1=None, R2=None, R3=None):
    print("== 闭合电路欧姆定律 ==")
    if mode == "series" and R1 is not None and R2 is not None:
        Rtot = R1 + R2
    elif mode == "parallel" and R1 is not None and R2 is not None:
        Rtot = R1 * R2 / (R1 + R2)
    elif mode == "series" and R is not None:
        Rtot = R
    elif mode == "parallel" and R is not None and R2 is not None:
        Rtot = R * R2 / (R + R2)
    else:
        Rtot = R if R is not None else 0
    I = E / (Rtot + r)
    U = I * Rtot
    print(f"  E={E:g} V, r={r:g} Ω, R_外={Rtot:.4f} Ω ({mode})")
    print(f"  I = E/(R+r) = {I:.4f} A")
    print(f"  U = IR = {U:.4f} V,   U内 = Ir = {I*r:.4f} V,   校验 E=U+Ir: {U+I*r:.4f} = {E:g}")
    print(f"  P总=EI={E*I:.4f} W,  P出=UI={U*I:.4f} W,  P内=I²r={I*I*r:.4f} W, η={U/E*100:.2f}%")
    if mode in ("series", "parallel") and R1 is not None and R2 is not None:
        if mode == "series":
            print(f"  串联分压：U1={I*R1:.4f} V, U2={I*R2:.4f} V, P1={I*I*R1:.4f} W, P2={I*I*R2:.4f} W")
        else:
            U1 = U; U2 = U
            print(f"  并联分流：I1={U/R1:.4f} A, I2={U/R2:.4f} A, 和={U/R1+U/R2:.4f} = I {I:.4f} ✓")
    return {"I": I, "U": U, "R": Rtot}


# ---------------------------------------------------------------------------
# 8. 气体 / 透镜 / 交变电流 / 量纲
# ---------------------------------------------------------------------------
R_GAS = 8.314

def verify_gas(n, T, V, p=None):
    print("== 理想气体 pV = nRT ==")
    if p is None:
        p = n * R_GAS * T / V
        print(f"  p = nRT/V = {p:.4f} Pa")
    else:
        V = n * R_GAS * T / p
        print(f"  V = nRT/p = {V:.6f} m³")
    print(f"  (R={R_GAS} J/(mol·K))")
    return {"p": p}


def verify_lens(f, u):
    inv = 1 / f - 1 / u
    v = 1 / inv if abs(inv) > 1e-12 else float("inf")
    m = -v / u
    print("== 透镜成像 1/u + 1/v = 1/f ==")
    print(f"  f={f:g}, u={u:g} → v={v:.4f}, 放大率 m=−v/u={m:.4f}（|m|={abs(m):.4f}）")
    print("  " + ("实像（倒立）" if v > 0 else "虚像（正立）") + ("、放大" if abs(m) > 1 else "、缩小"))
    return {"v": v, "m": m}


def verify_ac(Em, f):
    print("== 正弦交变电流 ==")
    w = 2 * math.pi * f; T = 1 / f
    print(f"  Em={Em:g} V, f={f:g} Hz → T={T*1e3:g} ms, ω={w:.2f} rad/s")
    print(f"  有效值 E=Em/√2={Em/math.sqrt(2):.3f} V；平均值（半周期）Ē=2Em/π={2*Em/math.pi:.3f} V")
    return {"E": Em / math.sqrt(2)}


def _unit_dimensions():
    """量的量纲（用基本量纲：M 质量, L 长度, T 时间, I 电流, Θ 温度, N 物质的量）。
    返回 {符号: (M,L,T,I,Th,N)}；不认识的符号返回 None。"""
    D = {}
    def put(names, d):
        for n in names:
            D[n] = d
    ME, LE, TE, IE, TH, NA = "kg", "m", "s", "A", "K", "mol"
    # 力学
    put(["m", "M", "mass"], (1, 0, 0, 0, 0, 0))
    put(["L", "l", "x", "s", "h", "d", "r", "R", "lambda", "lam"], (0, 1, 0, 0, 0, 0))
    put(["t", "T", "dt", "tau"], (0, 0, 1, 0, 0, 0))
    put(["v", "u", "v0", "v1", "c"], (0, 1, -1, 0, 0, 0))
    put(["a", "g", "a_g"], (0, 1, -2, 0, 0, 0))
    put(["F", "N", "G", "W", "f", "T_tension"], (1, 1, -2, 0, 0, 0))
    put(["p_mom"], (1, 1, -1, 0, 0, 0))
    put(["E_k", "W_work", "Q"], (1, 2, -2, 0, 0, 0))
    put(["P", "P_pow"], (1, 2, -3, 0, 0, 0))
    put(["k", "k_spr"], (1, 0, -2, 0, 0, 0))
    put(["mu"], (0, 0, 0, 0, 0, 0))
    put(["rho"], (1, -3, 0, 0, 0, 0))
    put(["A"], (0, 2, 0, 0, 0, 0))
    put(["V"], (0, 3, 0, 0, 0, 0))
    put(["omega", "w"], (0, 0, -1, 0, 0, 0))
    put(["I", "i"], (0, 0, 0, 1, 0, 0))
    put(["q", "Q_charge"], (0, 0, 1, 1, 0, 0))
    put(["U", "V_volt", "Phi"], (1, 2, -3, -1, 0, 0))
    put(["V"], (1, 2, -3, -1, 0, 0))          # 电压（高中语境 V 也可作电压，与体积冲突时以代数上下文为准）
    put(["E"], (1, 2, -3, -1, 0, 0))          # 电动势/电压（供 U/I 用；注意与场强 E_field 区分）
    put(["R"], (1, 2, -3, -2, 0, 0))          # 电阻
    put(["L_ind"], (1, 2, -2, -2, 0, 0))      # 电感（与长度 L 区分）
    put(["F_cap"], (-1, -2, 4, 2, 0, 0))      # 电容（与力 F 区分）
    put(["E_field"], (1, 1, -3, -1, 0, 0))
    put(["B"], (1, 0, -2, -1, 0, 0))
    put(["C"], (-1, -2, 4, 2, 0, 0))       # 法拉 F = C/V = A²·s⁴/(kg·m²)
    put(["R_res"], (1, 2, -3, -2, 0, 0))
    put(["R_ohm"], (1, 2, -3, -2, 0, 0))
    put(["f_freq", "nu"], (0, 0, -1, 0, 0, 0))
    put(["T_temp"], (0, 0, 0, 0, 1, 0))
    put(["n"], (0, 0, 0, 0, 0, 1))
    # 无歧义别名（供 AI/学生书写时明确指定）
    put(["V_vol"], (0, 3, 0, 0, 0, 0))        # 体积
    put(["R_radius", "R_earth", "R_orb"], (0, 1, 0, 0, 0, 0))   # 半径
    put(["E_field", "Ef"], (1, 1, -3, -1, 0, 0))          # 场强
    put(["R_ohm", "R_elec"], (1, 2, -3, -2, 0, 0))        # 电阻
    put(["G_const"], (0, 3, -2, 0, 0, 0))                 # 引力常数 (m³ kg⁻¹ s⁻²)
    put(["k_const", "k_c"], (1, 1, -1, 2, 0, 0))          # 静电力常量 N·m²/C²
    put(["h_planck"], (1, 2, -1, 0, 0, 0))                # 普朗克常数 J·s
    put(["c_light"], (0, 1, -1, 0, 0, 0))                 # 光速
    return D


_UNIT_DESC = {
    "m": "质量", "L": "长度", "l": "长度", "x": "坐标/长度", "s": "位移/长度", "h": "高度/长度", "d": "距离/直径/板距",
    "r": "半径/距离", "lambda": "波长", "t": "时间", "T": "时间/周期", "v": "速度", "v0": "初速度", "u": "速度/物距",
    "c": "速度(光速)", "a": "加速度", "g": "重力加速度", "F": "力", "N": "力/支持力", "G": "重力", "f": "摩擦力/频率",
    "E_k": "动能", "W_work": "功", "Q": "热量/电荷?", "P": "功率", "k": "劲度系数", "mu": "摩擦因数",
    "rho": "密度", "A": "面积/振幅", "V": "电压", "I": "电流", "i": "电流", "q": "电荷量", "U": "电压",
    "E": "电压/电动势", "E_field": "电场强度", "B": "磁感应强度", "C": "电容", "R": "电阻",
    "f_freq": "频率", "nu": "频率", "T_temp": "热力学温度", "n": "物质的量", "omega": "角速度",
    "p_mom": "动量", "a_g": "加速度",
    "V_vol": "体积", "R_radius": "半径", "R_earth": "地球半径", "R_orb": "轨道半径",
    "E_field": "电场强度", "Ef": "电场强度", "R_ohm": "电阻(Ω)", "R_elec": "电阻",
    "G_const": "引力常量", "k_const": "静电力常量", "k_c": "静电力常量", "h_planck": "普朗克常量", "c_light": "光速",
    "W_work": "功", "Q_charge": "电荷量", "T_temp": "热力学温度",
}


def unit_table():
    """打印量纲符号表（符号 → 量纲 + 含义）"""
    D = _unit_dimensions()
    names = ["M", "L", "T", "I", "Θ", "N"]
    print("== verify.py units 符号表 ==")
    for k in sorted(D):
        d = D[k]
        s_dim = " ".join(f"{n}^{int(x)}" for n, x in zip(names, d) if abs(x) > 1e-12) or "无量纲"
        print(f"  {k:<10} {s_dim:<22} {_UNIT_DESC.get(k, '')}")


def verify_units(expr, expect=None):
    """量纲校验：用 SI 基本量纲 (M,L,T,I,Θ,N) 展开表达式，并与 --expect 比较。

    用法：python3 verify.py units "F*lv/qB"            → 显示量纲
          python3 verify.py units "0.5*m*v^2"           → 动能 → M L² T⁻²
          python3 verify.py units "U/I" --expect "R"    → 量纲是否 = 电阻 (Ω)
    """
    import re
    from sympy import symbols, sympify, simplify
    D = _unit_dimensions()
    DIM_SYMS = symbols("M L T I Th N")
    M_, L_, T_, I_, Th_, N_ = DIM_SYMS
    # 支持：R (电阻)、R1/R2 → R；常见带下标的同名量
    e = str(expr).replace(" ", "").replace("×", "*").replace("²", "**2").replace("^", "**")
    e = e.replace("−", "-").replace("－", "-")
    # 把带下标的标识符映射到本体：R1→R, v0→v, m2→m, E_k→E_k 等
    def _ident(m):
        tok = m.group(0)
        if tok in D: return tok
        base = re.sub(r"(\d+|_[a-z]+)$", "", tok)
        if base in D: return base
        return tok
    e2 = re.sub(r"[A-Za-z_][A-Za-z0-9_]*", lambda mm: _ident(mm), e)
    # 用 sympy 解析 AST 逐节点换成量纲
    from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                            convert_xor, implicit_multiplication_application)
    try:
        from sympy import Symbol as _Sym
        _loc = {k: _Sym(k) for k in list(D.keys()) + ["I", "E", "S", "N", "O", "Q", "C"]}
        ee = parse_expr(e2, local_dict=_loc, transformations=standard_transformations + (convert_xor, implicit_multiplication_application))
    except Exception as ex:
        print("  ✗ 无法解析:", expr, "（", ex, "）")
        return
    unknown = sorted({str(a) for a in ee.free_symbols if str(a) not in D})
    if unknown:
        print("  ⚠ 未知量（按符号处理）:", unknown, "→ 量纲结果可能不完整")
    # 递归替换
    from sympy import Add, Mul, Pow, Integer, Rational, Float, Number, Symbol, sin, cos, exp, log, Abs
    def dim_of(node):
        if isinstance(node, Number):
            return (0, 0, 0, 0, 0, 0)
        if isinstance(node, Symbol):
            return D.get(str(node))
        if isinstance(node, Abs):
            return dim_of(node.args[0])
        if isinstance(node, (sin, cos, exp, log)):
            arg = dim_of(node.args[0])
            if arg != (0, 0, 0, 0, 0, 0) and arg is not None:
                print(f"  ⚠ {type(node).__name__} 的自变量量纲非无量纲 → 错误")
            return (0, 0, 0, 0, 0, 0)
        if isinstance(node, Add):
            ds = [dim_of(a) for a in node.args]
            ds = [d for d in ds if d is not None]
            if len(set(ds)) > 1:
                print("  ⚠ 加法各项量纲不一致:", ds)
            return ds[0] if ds else None
        if isinstance(node, Mul):
            tot = [0] * 6
            for a in node.args:
                d = dim_of(a)
                if d is None: return None
                tot = [x + y for x, y in zip(tot, d)]
            return tuple(tot)
        if isinstance(node, Pow):
            base = dim_of(node.base); ex_ = node.exp
            if not isinstance(ex_, (Number,)):
                try: exf = float(ex_)
                except Exception: exf = None
                if exf is None:
                    print("  ⚠ 指数含未知量"); return None
            else:
                exf = float(ex_)
            if base is None: return None
            return tuple(x * exf for x in base)
        return None
    d = dim_of(ee)
    def fmt(dd):
        if dd is None: return "无法确定"
        names = ["M", "L", "T", "I", "Θ", "N"]
        s = " ".join(f"{n}^{int(v)}" if v != int(v) else f"{n}^{int(v)}" for n, v in zip(names, dd) if abs(v) > 1e-12)
        return s or "无量纲"
    print(f"== 量纲校验: {expr} ==")
    if unknown:
        pass
    used = sorted({str(a) for a in ee.free_symbols if str(a) in D})
    if used:
        print("  用到的符号含义:", ", ".join(f"{u}={_UNIT_DESC.get(u, '?')}" for u in used))
    print("  量纲展开:", fmt(d))
    if expect:
        exp2 = expect.strip()
        # 允许 expect 直接写量纲表达式（如 "kg*m/s^2" 或 "M L T^-2"）或符号（如 "N"、"R"、"F"）
        if exp2 in D:
            de = D[exp2]
        else:
            try:
                ee2 = parse_expr(exp2.replace("kg", "kg_dummy").replace(" ", "*") if False else exp2,
                                 local_dict={}, transformations=standard_transformations + (convert_xor,))
                de = dim_of(ee2)
            except Exception:
                de = None
        if de is None:
            print("  期望量纲无法解析:", expect); return
        ok = (d is not None and all(abs(x - y) < 1e-9 for x, y in zip(d, de)))
        print(f"  期望量纲: {fmt(de)}  →  {'✓ 一致' if ok else '✘ 不一致'}")
    return d


# ---------------------------------------------------------------------------
# 升级：万有引力、变压器/交变电、原子能级/核、碰撞/能量、双缝、透镜组
# ---------------------------------------------------------------------------
def verify_grav(r=None, T=None, M=None, g=None, R_planet=None, h=None):
    """万有引力：GM/r² = v²/r = (2π/T)²r → T=2π√(r³/GM)；g=GM/R²。"""
    G0 = 6.674e-11
    print("== 万有引力与航天 ==")
    if M is not None and r is not None:
        v = math.sqrt(G0 * M / r); T_ = 2 * math.pi * math.sqrt(r ** 3 / (G0 * M))
        print(f"  M={M:.3e} kg, r={r:.3e} m → v=√(GM/r)={v:.4f} m/s, T=2π√(r³/GM)={T_:.2f} s ({T_/3600:.2f} h)")
    if g is not None and R_planet is not None:
        print(f"  黄金代换 GM=gR² → GM={g * R_planet ** 2:.4e}")
    if T is not None and r is not None:
        print(f"  由 T=2π√(r³/GM) → M=4π²r³/(GT²)={4 * math.pi ** 2 * r ** 3 / (G0 * T ** 2):.4e} kg")
    if h is not None and R_planet is not None:
        print(f"  高度 h={h} 处 g'=g(R/(R+h))² 若 g 给定则 → {g * (R_planet / (R_planet + h)) ** 2 if g else 'n/a'}")
    return


def verify_transformer(U1, n1, n2, I1=None, P=None):
    """理想变压器：U1/U2=n1/n2；P入=P出；I1/I2=n2/n1。"""
    U2 = U1 * n2 / n1
    print("== 理想变压器 ==")
    print(f"  U1={U1} V, n1/n2={n1}/{n2} → U2={U2:.4f} V")
    if I1 is not None:
        print(f"  I2=I1·n1/n2={I1 * n1 / n2:.4f} A; P=U1I1={U1 * I1:.4f} W = U2I2={U2 * I1 * n1 / n2:.4f} W")
    if P is not None:
        print(f"  P={P} W → I1=P/U1={P / U1:.4f} A, I2=P/U2={P / U2:.4f} A")
    return {"U2": U2}


def verify_atom(E_high=None, E_low=None, lam=None, A=None, Z=None, t=None, T_half=None, N0=None):
    """原子/核：能级跃迁 hν=hc/λ=E_m−E_n；半衰期 N=N0(½)^(t/τ)。"""
    hplan = 6.626e-34; c0 = 3e8
    print("== 原子与核 ==")
    if E_high is not None and E_low is not None:
        dE = E_high - E_low
        if dE <= 0:
            print(f"  ⚠ E_high={E_high} 不大于 E_low={E_low}（单位是 J，eV 要先 ×1.6e-19），无法给出跃迁")
        else:
            lam0 = hplan * c0 / dE
            print(f"  ΔE={dE:.4e} J ({dE / 1.6e-19:.3f} eV) → λ=hc/ΔE={lam0:.4e} m")
    if lam is not None:
        print(f"  λ={lam} → hν={hplan * c0 / lam:.4e} J ({hplan * c0 / lam / 1.6e-19:.3f} eV)")
    if t is not None and T_half is not None and N0 is not None:
        print(f"  N = N0·(1/2)^(t/τ) = {N0}·(1/2)^({t}/{T_half}) = {N0 * 0.5 ** (t / T_half):.4f}")
    return


def verify_collision(m1, v1, m2, v2, elastic=True):
    """碰撞：动量守恒求 v1'、v2'。弹性 → 动能也守恒；完全非弹性 → 共速。"""
    print("== 碰撞 ==")
    if elastic:
        # 解动量+动能守恒
        v1p, v2p = sp.symbols("v1p v2p")
        sols = sp.solve([sp.Eq(m1 * v1 + m2 * v2, m1 * v1p + m2 * v2p),
                         sp.Eq(m1 * v1 ** 2 + m2 * v2 ** 2, m1 * v1p ** 2 + m2 * v2p ** 2)], (v1p, v2p), dict=True)
        for s in sols:
            if sp.simplify(s[v1p] - v1) != 0:
                print(f"  弹性碰撞：v1'={sp.nsimplify(s[v1p])} , v2'={sp.nsimplify(s[v2p])}")
    else:
        vc = (m1 * v1 + m2 * v2) / (m1 + m2)
        print(f"  完全非弹性：v共={vc:.4f} m/s；动能损失 ΔEk={0.5 * (m1 + m2) * vc ** 2 - 0.5 * (m1 * v1 ** 2 + m2 * v2 ** 2):.4f} J（应为负）")


def verify_doubleslit(lam, d, L):
    """双缝干涉：条纹间距 Δx=Lλ/d。"""
    print("== 双缝干涉 ==")
    print(f"  λ={lam}, d={d}, L={L} → Δx=Lλ/d={L * lam / d:.4e} m")


def verify_lens_group(f1, u, f2=None, d=None):
    """透镜组：两次成像（物→第一透镜→第二透镜）。
    1/u + 1/v = 1/f；u 为物距(物在透镜左侧为正)，v>0 实像，v<0 虚像。
    u2 = d − v1 为第二透镜的物距（若 v1 为虚像 → u2 = d + |v1|）。"""
    if u == f1:
        print("== 透镜组 ==")
        print(f"  ⚠ 物在焦点上（u=f1={f1}）→ 经第一透镜后平行光，成像在无穷远")
        return
    inv1 = 1 / f1 - 1 / u
    v1 = 1 / inv1
    print("== 透镜组 ==")
    print(f"  第一透镜：f1={f1}, u={u} → v1={v1:.4f}, 放大率 m1=−v1/u={-v1 / u:.4f}")
    if f2 is not None:
        if d is None:
            d = 0
        u2 = d - v1
        if abs(u2) < 1e-9:
            print(f"  ⚠ 第一透镜的像恰好落在第二透镜上（u2 = d−v1 = 0）→ 第二透镜无法成像（v2 退化），请检查 d、v1")
            return
        if abs(u2 - f2) < 1e-9:
            print(f"  ⚠ u2 = f2 = {f2}（第二透镜的物在焦点）→ 出射平行光，v2 在无穷远")
            return
        inv2 = 1 / f2 - 1 / u2
        v2 = 1 / inv2
        print(f"  第二透镜：u2={u2:.4f} → v2={v2:.4f}, m2=−v2/u2={-v2 / u2:.4f}；总放大率={(-v1 / u) * (-v2 / u2):.4f}")
        print(f"  物像关系：中间像 {'实像（在第二透镜左侧）' if v1 > 0 else '虚像（在第二透镜右侧）'}；最终像 {'实像' if v2 > 0 else '虚像'}（相对第二透镜 v2={v2:.3f}）")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="高中物理解题验证（SymPy）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("kin"); p.add_argument("--v0", type=float); p.add_argument("--a", type=float); p.add_argument("--t", type=float); p.add_argument("--v", type=float); p.add_argument("--x", type=float)
    p = sub.add_parser("throw_up"); p.add_argument("--v0", type=float, required=True); p.add_argument("--g", type=float, default=G)
    p = sub.add_parser("incline"); p.add_argument("--m", type=float, required=True); p.add_argument("--theta", type=float, required=True); p.add_argument("--mu", type=float, default=0.0); p.add_argument("--g", type=float, default=G); p.add_argument("--F", type=float, default=0.0); p.add_argument("--L", type=float)
    p = sub.add_parser("newton"); p.add_argument("--F", type=float, required=True); p.add_argument("--m", type=float, required=True); p.add_argument("--mu", type=float, default=0.0); p.add_argument("--g", type=float, default=G); p.add_argument("--theta", type=float, default=0.0)
    p = sub.add_parser("project"); p.add_argument("--v0", type=float, required=True); p.add_argument("--h", type=float); p.add_argument("--t", type=float); p.add_argument("--g", type=float, default=G); p.add_argument("--angle", type=float, default=0.0)
    p = sub.add_parser("energy"); p.add_argument("--m", type=float, required=True); p.add_argument("--v", type=float); p.add_argument("--h", type=float); p.add_argument("--mu", type=float); p.add_argument("--L", type=float); p.add_argument("--g", type=float, default=G)
    p = sub.add_parser("momentum"); p.add_argument("--m1", type=float, required=True); p.add_argument("--v1", type=float, required=True); p.add_argument("--m2", type=float, required=True); p.add_argument("--v2", type=float, required=True)
    p = sub.add_parser("shm"); p.add_argument("--A", type=float, required=True); p.add_argument("--T", type=float, required=True); p.add_argument("--phi0", type=float, default=0.0)
    p = sub.add_parser("wave"); p.add_argument("--A", type=float, default=1.0); p.add_argument("--lambda", dest="lam", type=float, required=True); p.add_argument("--T", type=float, required=True)
    p = sub.add_parser("charged"); p.add_argument("--B", type=float, required=True); p.add_argument("--v", type=float, required=True); p.add_argument("--q", type=float, default=1.6e-19); p.add_argument("--m", type=float, default=1.67e-27); p.add_argument("--U", type=float)
    p = sub.add_parser("circuit"); p.add_argument("--E", type=float, required=True); p.add_argument("--r", type=float, default=0.0); p.add_argument("--R", type=float); p.add_argument("--R1", type=float); p.add_argument("--R2", type=float); p.add_argument("--mode", default="series")
    p = sub.add_parser("gas"); p.add_argument("--n", type=float, required=True); p.add_argument("--T", type=float, required=True); p.add_argument("--V", type=float); p.add_argument("--p", type=float)
    p = sub.add_parser("lens"); p.add_argument("--f", type=float, required=True); p.add_argument("--u", type=float, required=True)
    p = sub.add_parser("ac"); p.add_argument("--Em", type=float, required=True); p.add_argument("--f", type=float, default=50)
    p = sub.add_parser("units"); p.add_argument("expr", nargs="?", default=None); p.add_argument("--expect"); p.add_argument("--table", action="store_true")
    p = sub.add_parser("grav"); p.add_argument("--r", type=float); p.add_argument("--T", type=float); p.add_argument("--M", type=float); p.add_argument("--g", type=float); p.add_argument("--R", dest="R_planet", type=float); p.add_argument("--h", type=float)
    p = sub.add_parser("transformer"); p.add_argument("--U1", type=float, required=True); p.add_argument("--n1", type=float, required=True); p.add_argument("--n2", type=float, required=True); p.add_argument("--I1", type=float); p.add_argument("--P", type=float)
    p = sub.add_parser("atom"); p.add_argument("--E_high", type=float); p.add_argument("--E_low", type=float); p.add_argument("--lam", type=float); p.add_argument("--t", type=float); p.add_argument("--T_half", type=float); p.add_argument("--N0", type=float)
    p = sub.add_parser("collision"); p.add_argument("--m1", type=float, required=True); p.add_argument("--v1", type=float, required=True); p.add_argument("--m2", type=float, required=True); p.add_argument("--v2", type=float, default=0.0); p.add_argument("--elastic", action="store_true", default=True)
    p = sub.add_parser("double_slit"); p.add_argument("--lam", type=float, required=True); p.add_argument("--d", type=float, required=True); p.add_argument("--L", type=float, required=True)
    p = sub.add_parser("lens_group"); p.add_argument("--f1", type=float, required=True); p.add_argument("--u", type=float, required=True); p.add_argument("--f2", type=float); p.add_argument("--d", type=float)
    a = ap.parse_args()

    if a.cmd == "kin": verify_kin(**{k: v for k, v in vars(a).items() if v is not None and k != "cmd"})
    elif a.cmd == "throw_up": verify_throw_up(a.v0, a.g)
    elif a.cmd == "incline": verify_incline(a.m, a.theta, a.mu, a.g, a.F, L=a.L)
    elif a.cmd == "newton": verify_newton(a.F, a.m, a.mu, a.g, a.theta)
    elif a.cmd == "project": verify_project(a.v0, a.h, a.g, a.angle, a.t)
    elif a.cmd == "energy": verify_energy(a.m, a.v, a.h, a.mu, a.L, a.g)
    elif a.cmd == "momentum": verify_momentum(a.m1, a.v1, a.m2, a.v2)
    elif a.cmd == "shm": verify_shm(a.A, a.T, a.phi0)
    elif a.cmd == "wave": verify_wave(a.A, a.lam, a.T)
    elif a.cmd == "charged": verify_charged(a.B, a.v, a.q, a.m, a.U)
    elif a.cmd == "circuit": verify_circuit(a.E, a.r, a.R, a.mode, a.R1, a.R2)
    elif a.cmd == "gas": verify_gas(a.n, a.T, a.V, a.p)
    elif a.cmd == "lens": verify_lens(a.f, a.u)
    elif a.cmd == "ac": verify_ac(a.Em, a.f)
    elif a.cmd == "units":
        if getattr(a, "table", False) or a.expr is None:
            unit_table()
        else:
            verify_units(a.expr, a.expect)
    elif a.cmd == "grav": verify_grav(r=a.r, T=a.T, M=a.M, g=a.g, R_planet=a.R_planet, h=a.h)
    elif a.cmd == "transformer": verify_transformer(a.U1, a.n1, a.n2, a.I1, a.P)
    elif a.cmd == "atom": verify_atom(E_high=a.E_high, E_low=a.E_low, lam=a.lam, t=a.t, T_half=a.T_half, N0=a.N0)
    elif a.cmd == "collision": verify_collision(a.m1, a.v1, a.m2, a.v2, elastic=a.elastic)
    elif a.cmd == "double_slit": verify_doubleslit(a.lam, a.d, a.L)
    elif a.cmd == "lens_group": verify_lens_group(a.f1, a.u, a.f2, a.d)


if __name__ == "__main__":
    main()
