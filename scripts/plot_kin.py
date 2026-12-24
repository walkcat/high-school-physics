"""plot_kin.py — 运动学图形（x-t, v-t, a-t, 自由落体, 竖直上抛, 平抛轨迹, 多阶段, 追及相遇）

CLI: python3 plot_kin.py <kind> <spec.json> --out x.png [--pdf]
  kind ∈ {xt, vt, at, freefall, throw_up, projectile, multistage, catchup}
"""
import json
import math
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsp_style import (C_ACC, C_FORCE, C_GRAV, C_OBJ, C_VEL, clean_axes, new_fig, save)  # noqa: E402

G = 9.8


def _axes(ax):
    """常规坐标系（带箭头轴 + 原点标记）。"""
    ax.axhline(0, color="k", lw=0.9)
    ax.axvline(0, color="k", lw=0.9)
    ax.grid(True, alpha=0.3)


def _area_label(ax, x0, x1, y0, y1, text, color="gray"):
    """在两曲线间填色并标面积含义。"""
    ax.fill_between([x0, x1], [y0, y0], [y1, y1], color=color, alpha=0.12)
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=10, color="#555")


# ----------------------------------------------------------------------------
# 1. x-t 位移—时间图像
# ----------------------------------------------------------------------------
def draw_xt(spec, out="xt.png", title=None, size=(9.5, 5.6), pdf=False):
    """位移—时间图像。spec:
       {"segments":[{"t0":0,"t1":2,"x0":0,"v":2}, {"t0":2,"t1":4,"x0":4,"v":0}, ...],
        "points":[...], "label":"x"}
       分段匀速：每段 x(t)=x0+v(t-t0)；可给 "a" 做匀变速段: x0+v0*dt+0.5*a*dt^2。
    """
    segs = spec.get("segments", [])
    fig, ax = new_fig(*size)
    _axes(ax)
    ts_all = []
    for s in segs:
        t0, t1 = s["t0"], s["t1"]
        tt = np.linspace(t0, t1, 200)
        x0 = s.get("x0", 0.0); v0 = s.get("v", 0.0); a = s.get("a", 0.0)
        xx = x0 + v0 * (tt - t0) + 0.5 * a * (tt - t0) ** 2
        ax.plot(tt, xx, color=s.get("color", C_VEL), lw=2.6)
        ts_all += [t0, t1]
        # 斜率（速度）标注
        mid = (t0 + t1) / 2
        slope = v0 + a * (mid - t0)
        xm = x0 + v0 * (mid - t0) + 0.5 * a * (mid - t0) ** 2
        ax.annotate(f"斜率 $k={slope:.3g}$\n$\\(v={slope:.3g}\\)$" if False else f"$v={slope:.3g}$",
                    xy=(mid, xm), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=10, color="#333")
    # 关键点
    for p in spec.get("points", []):
        ax.plot([p["t"]], [p["x"]], "o", color=C_FORCE, ms=8, zorder=6)
        if p.get("label"):
            ax.annotate(p["label"], (p["t"], p["x"]), textcoords="offset points", xytext=(8, 8), fontsize=10, color=C_FORCE)
    ax.set_xlabel("$t$ / s"); ax.set_ylabel("$x$ / m" if spec.get("label", "x") == "x" else "$s$ / m")
    ax.set_xlim(min(ts_all) - 0.2 if ts_all else None, max(ts_all) + 0.3 if ts_all else None)
    ax.set_title(title or "位移—时间图像（$x$-$t$ 图：斜率 = 速度）", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 2. v-t 速度—时间图像
# ----------------------------------------------------------------------------
def draw_vt(spec, out="vt.png", title=None, size=(9.5, 5.6), pdf=False):
    """速度—时间图像。spec:
       {"segments":[{"t0":0,"t1":2,"v0":0,"a":2}, ...],
        "show_area": True, "show_slope": True}
       每段 v(t)=v0+a(t-t0)；面积=位移（可填色标注）。
    """
    segs = spec.get("segments", [])
    fig, ax = new_fig(*size)
    _axes(ax)
    area = 0.0
    for s in segs:
        t0, t1 = s["t0"], s["t1"]
        tt = np.linspace(t0, t1, 200)
        v0, a = s.get("v0", 0.0), s.get("a", 0.0)
        vv = v0 + a * (tt - t0)
        ax.plot(tt, vv, color=s.get("color", C_VEL), lw=2.6)
        if spec.get("show_area", True):
            ax.fill_between(tt, 0, vv, color=C_VEL, alpha=0.12)
        if spec.get("show_slope", True):
            mid = (t0 + t1) / 2
            vmid = v0 + a * (mid - t0)
            ax.annotate(f"$a={a:.3g}$", xy=(mid, vmid), xytext=(0, 12), textcoords="offset points",
                        ha="center", fontsize=10, color="#333")
        seg_area = 0.5 * (v0 + v0 + a * (t1 - t0)) * (t1 - t0)
        area += seg_area
        # 梯形/三角面积文字
        if spec.get("show_area", True) and t1 > t0:
            ax.text((t0 + t1) / 2, max(0, min(v0, v0 + a * (t1 - t0))) / 2 + 0.05 * max(1, abs(v0)),
                    f"$S_{{{len(ax.lines)}}}={abs(seg_area):.3g}$", ha="center", fontsize=9, color="#555")
    ax.text(0.01, 0.98, f"面积（位移）总和 $s$ = {area:.4g} m", transform=ax.transAxes, va="top", fontsize=11, color="#333")
    ax.set_xlabel("$t$ / s"); ax.set_ylabel("$v$ / (m·s$^{-1}$)")
    ts = [s["t0"] for s in segs] + [s["t1"] for s in segs]
    if ts: ax.set_xlim(min(ts) - 0.2, max(ts) + 0.3)
    ax.set_title(title or "速度—时间图像（$v$-$t$ 图：斜率 = 加速度，面积 = 位移）", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 3. a-t 加速度—时间图像
# ----------------------------------------------------------------------------
def draw_at(spec, out="at.png", title=None, size=(9.5, 4.6), pdf=False):
    """加速度—时间图像。spec: {"segments":[{"t0":0,"t1":2,"a":2}, ...]}"""
    segs = spec.get("segments", [])
    fig, ax = new_fig(*size)
    _axes(ax)
    for s in segs:
        t0, t1, a = s["t0"], s["t1"], s.get("a", 0.0)
        ax.plot([t0, t1], [a, a], color=s.get("color", C_ACC), lw=3.0)
        ax.fill_between([t0, t1], 0, [a, a], color=C_ACC, alpha=0.10)
        ax.text((t0 + t1) / 2, a, f"$a={a:.3g}$", ha="center", va="bottom" if a >= 0 else "top", fontsize=10, color="#333")
    ts = [s["t0"] for s in segs] + [s["t1"] for s in segs]
    if ts: ax.set_xlim(min(ts) - 0.2, max(ts) + 0.3)
    ax.set_xlabel("$t$ / s"); ax.set_ylabel("$a$ / (m·s$^{-2}$)")
    ax.set_title(title or "加速度—时间图像（$a$-$t$ 图：面积 = 速度变化量 $\\Delta v$）", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 4. 自由落体运动图像
# ----------------------------------------------------------------------------
def draw_freefall(spec, out="freefall.png", title=None, size=(11, 4.8), pdf=False):
    """自由落体：左 x-t 右 v-t（同一高度 H、时间 t=√(2H/g)）。
    spec: {"H":20, "g":9.8}
    """
    H = spec.get("H", 20.0); g = spec.get("g", G)
    T = math.sqrt(2 * H / g)
    tt = np.linspace(0, T, 300)
    fig, (a1, a2) = plt_subplots(1, 2, figsize=size)
    a1.plot(tt, 0.5 * g * tt ** 2, color=C_VEL, lw=2.6)
    a1.axhline(H, ls=":", color="gray"); a1.axvline(T, ls=":", color="gray")
    a1.plot([T], [H], "o", color=C_FORCE, ms=8)
    a1.annotate(f"落地 $t=\\sqrt{{2H/g}}={T:.3f}$ s", xy=(T, H), xytext=(-70, -30), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color=C_FORCE), fontsize=10, color=C_FORCE)
    a1.text(0.03, 0.95, f"$h=\\frac{{1}}{{2}}gt^2$\n$H={H:g}$ m", transform=a1.transAxes, va="top", fontsize=11)
    a1.set_xlabel("$t$ / s"); a1.set_ylabel("$h$ / m")
    a1.set_title("位移—时间（$h$-$t$）", fontsize=11)
    a2.plot(tt, g * tt, color=C_ACC, lw=2.6)
    a2.fill_between(tt, 0, g * tt, color=C_ACC, alpha=0.10)
    a2.axvline(T, ls=":", color="gray")
    a2.plot([T], [g * T], "o", color=C_FORCE, ms=8)
    a2.annotate(f"$v=\\sqrt{{2gH}}={g*T:.2f}$ m/s", xy=(T, g * T), xytext=(-95, -30), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color=C_FORCE), fontsize=10, color=C_FORCE)
    a2.text(0.03, 0.95, "$v=gt$\n斜率 = $g$，面积 = $h$", transform=a2.transAxes, va="top", fontsize=11)
    a2.set_xlabel("$t$ / s"); a2.set_ylabel("$v$ / (m·s$^{-1}$)")
    a2.set_title("速度—时间（$v$-$t$）", fontsize=11)
    for a in (a1, a2):
        a.grid(True, alpha=0.3); a.axhline(0, color="k", lw=0.8); a.axvline(0, color="k", lw=0.8)
    fig.suptitle(title or f"自由落体运动（$H={H:g}$ m，$g={g:g}$ m/s²）", fontsize=12)
    fig.tight_layout()
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 5. 竖直上抛运动图像
# ----------------------------------------------------------------------------
def draw_throw_up(spec, out="throw_up.png", title=None, size=(11, 4.8), pdf=False):
    """竖直上抛：左 h-t 右 v-t（向上为正）。spec: {"v0":20, "g":9.8}"""
    v0 = spec.get("v0", 20.0); g = spec.get("g", G)
    T_up = v0 / g
    T = 2 * v0 / g
    tt = np.linspace(0, T * 1.08, 400)
    h = v0 * tt - 0.5 * g * tt ** 2
    v = v0 - g * tt
    fig, (a1, a2) = plt_subplots(1, 2, figsize=size)
    a1.plot(tt, h, color=C_VEL, lw=2.6)
    a1.axhline(0, color="k", lw=0.9)
    a1.plot([T_up], [v0 ** 2 / (2 * g)], "o", color=C_FORCE, ms=8)
    a1.annotate(f"最高点 $t={T_up:.3f}$ s\n$H={v0**2/(2*g):.3f}$ m", xy=(T_up, v0 ** 2 / (2 * g)),
                xytext=(12, -34), textcoords="offset points", fontsize=10, color=C_FORCE)
    a1.plot([T], [0], "s", color=C_FORCE, ms=7)
    a1.annotate(f"落回 $t={T:.3f}$ s", xy=(T, 0), xytext=(-80, 18), textcoords="offset points", fontsize=10, color=C_FORCE)
    a1.set_xlabel("$t$ / s"); a1.set_ylabel("$h$ / m")
    a1.set_title("位移—时间（$h$-$t$，抛物线）", fontsize=11)
    a2.plot(tt, v, color=C_ACC, lw=2.6)
    a2.axhline(0, color="k", lw=0.9)
    a2.fill_between(tt, 0, v, where=v >= 0, color=C_ACC, alpha=0.15)
    a2.fill_between(tt, 0, v, where=v < 0, color=C_FORCE, alpha=0.12)
    a2.axvline(T_up, ls=":", color="gray")
    a2.annotate(f"$t=\\dfrac{{v_0}}{{g}}={T_up:.3f}$ s 时 $v=0$", xy=(T_up, 0), xytext=(T_up + 0.1, v0 * 0.55),
                fontsize=10, color="#333", arrowprops=dict(arrowstyle="->", color="#333"))
    a2.text(0.04, 0.06, "上方面积（正）↔ 上升位移\n下方面积（负）↔ 下落位移（等大）", transform=a2.transAxes, fontsize=9, color="#555")
    a2.set_xlabel("$t$ / s"); a2.set_ylabel("$v$ / (m·s$^{-1}$)")
    a2.set_title("速度—时间（$v$-$t$，直线，斜率 = $-g$）", fontsize=11)
    for a in (a1, a2):
        a.grid(True, alpha=0.3)
    fig.suptitle(title or f"竖直上抛运动（$v_0={v0:g}$ m/s，$g={g:g}$ m/s²，向上为正）", fontsize=12)
    fig.tight_layout()
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 6. 平抛及曲线运动轨迹
# ----------------------------------------------------------------------------
def draw_projectile(spec, out="projectile.png", title=None, size=(9.5, 6.0), pdf=False):
    """平抛运动轨迹。spec: {"v0":10, "h":20, "g":9.8, "angle":0, "show_velocity":true}
    angle=斜抛初速度角（缺省 0 平抛）。画：轨迹、v0 分解、落地速度分解、落地角、水平/竖直位移标注。
    """
    v0 = spec.get("v0", 10.0); h = spec.get("h", 20.0); g = spec.get("g", G)
    ang = math.radians(spec.get("angle", 0))
    vx = v0 * math.cos(ang); vy0 = v0 * math.sin(ang)
    # flight time: h = vy0 t + 0.5 g t^2 (down positive)
    T = (vy0 + math.sqrt(vy0 ** 2 + 2 * g * h)) / g
    tt = np.linspace(0, T, 300)
    x = vx * tt; y = h - (vy0 * tt + 0.5 * g * tt ** 2)   # y downward positive measured from top -> use upward coordinate
    # use upward coordinate: y_t = vy0 t - 0.5 g t^2 measured from launch point; show ground at y=-h
    yy = vy0 * tt - 0.5 * g * tt ** 2
    fig, ax = new_fig(*size)
    ax.axhline(-h, color="k", lw=1.2); ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.axvline(0, color="k", lw=0.9)
    ax.plot(x, yy, color=C_VEL, lw=2.6)
    ax.fill_between(x, -h, yy, color=C_VEL, alpha=0.05)
    # launch point
    ax.plot([0], [0], "o", color=C_OBJ, ms=9, zorder=6)
    ax.annotate("", xy=(vx * 0.45, vy0 * 0.45), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=2.2))
    ax.text(vx * 0.45 + 0.1, vy0 * 0.45 + 0.9, f"$v_0={v0:g}$ m/s", color=C_FORCE, fontsize=11)
    if spec.get("show_velocity", True):
        # velocity components at a mid point
        tm = 0.55 * T
        vym = vy0 - g * tm
        xm, ym = vx * tm, vy0 * tm - 0.5 * g * tm ** 2
        ax.annotate("", xy=(xm + vx * 0.4, ym + vym * 0.4), xytext=(xm, ym), arrowprops=dict(arrowstyle="-|>", color=C_ACC, lw=2.0))
        ax.annotate("", xy=(xm + vx * 0.4, ym), xytext=(xm, ym), arrowprops=dict(arrowstyle="-|>", color=C_VEL, lw=1.6, ls="--"))
        ax.annotate("", xy=(xm, ym + vym * 0.4), xytext=(xm, ym), arrowprops=dict(arrowstyle="-|>", color=C_GRAV, lw=1.6, ls="--"))
        ax.text(xm + 0.1, ym + vym * 0.42, f"$v_y={vym:.2f}$", color=C_GRAV, fontsize=9)
    # landing
    x_land = vx * T
    y_land = vy0 * T - 0.5 * g * T ** 2
    ax.plot([x_land], [-h], "o", color=C_FORCE, ms=9, zorder=6)
    vy_land = vy0 - g * T
    ax.annotate("", xy=(x_land + vx * 0.3, -h + vy_land * 0.3), xytext=(x_land, -h), arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=2.0))
    ax.text(x_land + vx * 0.3 + 0.1, -h + vy_land * 0.3 - 0.3, f"$v$合$={math.hypot(vx, vy_land):.2f}$ m/s", color=C_FORCE, fontsize=10)
    ax.annotate("", xy=(x_land / 2, -h - 0.11 * h), xytext=(0, -h - 0.11 * h), arrowprops=dict(arrowstyle="<->", color="#333", lw=1.0))
    ax.text(x_land / 2, -h - 0.16 * h, f"$x={x_land:.2f}$ m", ha="center", fontsize=10)
    ax.annotate("", xy=(-0.07 * x_land, 0), xytext=(-0.07 * x_land, -h), arrowprops=dict(arrowstyle="<->", color="#333", lw=1.0))
    ax.text(-0.10 * x_land, -h / 2, f"$h={h:g}$ m", ha="right", va="center", fontsize=10, rotation=90)
    t_label = f"$t=\\sqrt{{2h/g}}={T:.3f}$ s" if ang == 0 else f"$t={T:.3f}$ s"
    ax.text(0.98, 0.36, t_label, transform=ax.transAxes, ha="right", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.set_xlabel("$x$ / m"); ax.set_ylabel("$y$ / m")
    ax.set_xlim(-0.14 * x_land - 0.3, x_land * 1.12 + 0.5)
    ax.set_ylim(-h * 1.25, max(yy.max(), 0) + 0.12 * h)
    ax.set_title(title or (f"平抛运动轨迹（$v_0={v0:g}$ m/s，$h={h:g}$ m）" if ang == 0 else f"斜抛运动轨迹（$v_0={v0:g}$ m/s，θ={spec.get('angle', 0):g}°）"), fontsize=12)
    clean_axes(ax)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 7. 多阶段运动过程图 + 8. 追及相遇
# ----------------------------------------------------------------------------
def draw_multistage(spec, out="multistage.png", title=None, size=(10.5, 4.5), pdf=False):
    """多阶段运动过程示意（v-t 或 时间轴+阶段块）。
    spec: {"stages":[{"name":"匀加速","t0":0,"t1":2,"v0":0,"a":2}, ...], "mode":"vt|x"}
      mode='vt' 画 v-t；mode='timeline' 画阶段时间条（标每段运动性质、转换条件）
    """
    stages = spec.get("stages", [])
    mode = spec.get("mode", "vt")
    fig, ax = new_fig(*size)
    if mode == "vt":
        _axes(ax)
        for i, s in enumerate(stages):
            tt = np.linspace(s["t0"], s["t1"], 100)
            vv = s.get("v0", 0) + s.get("a", 0) * (tt - s["t0"])
            ax.plot(tt, vv, color=[C_VEL, C_ACC, C_FORCE, C_GRAV][i % 4], lw=2.6)
            ax.text((s["t0"] + s["t1"]) / 2, vv.max() * 0.92, s.get("name", f"阶段{i+1}"), ha="center", fontsize=10)
            ax.axvline(s["t1"], ls=":", color="gray", lw=1)
        ax.set_xlabel("$t$ / s"); ax.set_ylabel("$v$ / (m·s$^{-1}$)")
        ax.set_title(title or "多阶段运动 $v$-$t$ 图（虚线 = 阶段转换时刻）", fontsize=12)
    else:
        ax.set_yticks([])
        for i, s in enumerate(stages):
            ax.barh([0], [s["t1"] - s["t0"]], left=s["t0"], height=0.4, color=[C_VEL, C_ACC, C_FORCE, C_GRAV][i % 4], alpha=0.35, edgecolor="k")
            ax.text((s["t0"] + s["t1"]) / 2, 0, f"{s.get('name','')}\n{s['t0']:g}–{s['t1']:g} s", ha="center", va="center", fontsize=10)
            ax.text(s["t1"], 0.32, s.get("cond", ""), ha="center", va="bottom", fontsize=9, color="#555")
        ax.set_xlabel("$t$ / s"); ax.set_ylim(-0.5, 0.7)
        ax.set_title(title or "多阶段运动过程时间轴", fontsize=12)
        clean_axes(ax) if False else None
    return save(fig, out, pdf=pdf)


def draw_catchup(spec, out="catchup.png", title=None, size=(9.5, 5.6), pdf=False):
    """追及与相遇问题图像。
    spec: {"a":{"x0":0,"v":4}, "b":{"x0":10,"v":1,"a":0}, "t_max":10, "mode":"x|v"}
      a、b 为两物体：x(t)=x0+v t+0.5 a t^2；画 x-t（或 v-t）曲线并标交点（相遇/速度相等）。
    """
    A = spec.get("a", {"x0": 0, "v": 4}); B_ = spec.get("b", {"x0": 10, "v": 1})
    tmax = spec.get("t_max", 10)
    mode = spec.get("mode", "x")
    tt = np.linspace(0, tmax, 500)
    xa = A.get("x0", 0) + A.get("v", 0) * tt + 0.5 * A.get("a", 0) * tt ** 2
    xb = B_.get("x0", 0) + B_.get("v", 0) * tt + 0.5 * B_.get("a", 0) * tt ** 2
    fig, ax = new_fig(*size)
    _axes(ax)
    if mode == "x":
        ax.plot(tt, xa, color=C_VEL, lw=2.6, label="A：$x_A(t)$")
        ax.plot(tt, xb, color=C_FORCE, lw=2.6, label="B：$x_B(t)$")
        d = xb - xa
        idx = np.where(np.diff(np.sign(d)) != 0)[0]
        for i in idx:
            tm = tt[i] + (tt[i + 1] - tt[i]) * abs(d[i]) / (abs(d[i]) + abs(d[i + 1]) + 1e-12)
            xm = np.interp(tm, tt, xb)
            ax.plot([tm], [xm], "o", color="#333", ms=8, zorder=6)
            ax.annotate(f"相遇 $t={tm:.3f}$ s\n$x={xm:.3f}$ m", xy=(tm, xm), textcoords="offset points", xytext=(10, 10), fontsize=10)
        # 距离最大/最小处：d'(t)=0
        dd = (B_.get("v", 0) - A.get("v", 0)) + (B_.get("a", 0) - A.get("a", 0)) * tt
        j = np.argmin(np.abs(dd))
        if 0 < j < len(tt) - 1:
            tm = tt[j]; dm = abs(xb[j] - xa[j])
            ax.annotate(f"$Δx_{{\\max}}={dm:.3g}$ m（$v_A=v_B$）", xy=(tm, (xa[j] + xb[j]) / 2), textcoords="offset points", xytext=(-40, -30), fontsize=10, color="#555",
                        arrowprops=dict(arrowstyle="->", color="#555"))
            ax.plot([tm, tm], [xa[j], xb[j]], ls=":", color="#555")
        ax.set_ylabel("$x$ / m")
        ax.set_title(title or "追及与相遇问题的 $x$-$t$ 图像（交点 = 相遇）", fontsize=12)
    else:
        va = A.get("v", 0) + A.get("a", 0) * tt
        vb = B_.get("v", 0) + B_.get("a", 0) * tt
        ax.plot(tt, va, color=C_VEL, lw=2.6, label="A：$v_A(t)$")
        ax.plot(tt, vb, color=C_FORCE, lw=2.6, label="B：$v_B(t)$")
        diff = vb - va
        idx = np.where(np.diff(np.sign(diff)) != 0)[0]
        for i in idx:
            tm = tt[i] + (tt[i + 1] - tt[i]) * abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]) + 1e-12)
            ax.plot([tm], [np.interp(tm, tt, va)], "o", color="#333", ms=8)
            ax.annotate(f"$v_A=v_B$, $t={tm:.3f}$ s", xy=(tm, np.interp(tm, tt, va)), textcoords="offset points", xytext=(8, 8), fontsize=10)
        ax.set_ylabel("$v$ / (m·s$^{-1}$)")
        ax.set_title(title or "追及问题的 $v$-$t$ 图像（交点 = 速度相等，此时距离取极值）", fontsize=12)
    ax.set_xlabel("$t$ / s")
    ax.legend(fontsize=10)
    ax.set_xlim(0, tmax)
    return save(fig, out, pdf=pdf)


def plt_subplots(nrows, ncols, figsize=(10, 5)):
    import matplotlib.pyplot as plt
    return plt.subplots(nrows, ncols, figsize=figsize)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser(description="运动学图形 CLI")
    sub = ap.add_subparsers(dest="kind", required=True)
    for k in ("xt", "vt", "at", "freefall", "throw_up", "projectile", "multistage", "catchup"):
        p = sub.add_parser(k)
        p.add_argument("json")
        p.add_argument("--out", default=f"{k}.png")
        p.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.json, encoding="utf-8"))
    fn = {"xt": draw_xt, "vt": draw_vt, "at": draw_at, "freefall": draw_freefall, "throw_up": draw_throw_up,
          "projectile": draw_projectile, "multistage": draw_multistage, "catchup": draw_catchup}[a.kind]
    fn(spec, out=a.out, pdf=a.pdf)


if __name__ == "__main__":
    main()
