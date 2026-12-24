"""plot_em.py — 电磁学图形
  field      电场线及等势线图（点电荷/匀强电场/等量同种/等量异种）
  charge     带电粒子受力图（匀强电场中）
  circuit    电路及等效电路示意图
  iu         I-U 特性曲线（电阻/小灯泡/电源 U-I）
  magfield   磁场及磁感线示意图（匀强/直导线/圆电流）
  charged    带电粒子在电场、磁场中的运动轨迹（圆周/螺线/偏转）
  induction  电磁感应过程图（导体棒、磁通变化、感应电流方向）
  ac         交变电流图像（e-t / i-t 正弦、有效值）
CLI: python3 plot_em.py <kind> <spec.json> --out x.png [--pdf]
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsp_style import (C_ACC, C_ELEC, C_FORCE, C_GRAV, C_KEY, C_MAG, C_NORM, C_OBJ, C_VEL, arrow,
                       clean_axes, new_fig, save)  # noqa: E402


def _field_arrows(ax, X, Y, Ex, Ey, color=C_ELEC, density=0.7, lw=1.2):
    """场矢量箭头（streamplot-like 但更可控）。"""
    from matplotlib.collections import LineCollection
    n = X.shape[1]
    step = max(1, int(1 / max(density, 0.2)))
    ax.quiver(X[::step, ::step], Y[::step, ::step], Ex[::step, ::step], Ey[::step, ::step],
              color=color, alpha=0.85, angles="xy", scale_units="xy", scale=1, width=0.003, headwidth=3.5)


# ----------------------------------------------------------------------------
# 1. 电场线及等势线
# ----------------------------------------------------------------------------
def draw_field(spec, out="field.png", title=None, size=(8, 7), pdf=False):
    """电场线及等势线图。spec:
      {"kind":"point|uniform|dipole|same",
       "q":1,                 # point: 单点电荷（正）
       "E":100, "d":0.02,     # uniform: 场强/板间距
       "q1":1,"q2":-1,"sep":2 # dipole/same
       "xlim":[-3,3],"ylim":[-3,3]}
    """
    kind = spec.get("kind", "point")
    fig, ax = new_fig(*size)
    xs = np.linspace(*spec.get("xlim", [-3, 3]), 300)
    ys = np.linspace(*spec.get("ylim", [-3, 3]), 300)
    X, Y = np.meshgrid(xs, ys)

    def _phi(Q, cx, cy):
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) + 1e-9
        return Q / r

    if kind == "point":
        q = spec.get("q", 1)
        phi = _phi(q, 0, 0)
        Ex, Ey = np.gradient(-phi, xs, ys)
        cs = ax.contour(X, Y, phi, levels=14, colors="#888", linewidths=0.8, alpha=0.7)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")
        _field_arrows(ax, X, Y, Ex, Ey, density=0.35, color=C_ELEC)
        ax.plot([0], [0], "o", color=C_FORCE if q > 0 else C_VEL, ms=14, zorder=6)
        ax.text(0.12, 0.12, "+q" if q > 0 else "−q", fontsize=13, color=C_FORCE if q > 0 else C_VEL)
    elif kind == "uniform":
        d = spec.get("d", 0.02); E = spec.get("E", 100)
        # 平行板（板间距 d，画在 y=±d/2 并放大比例）
        gap = 1.6
        ax.plot([-1.2, 1.2], [gap / 2, gap / 2], color=C_OBJ, lw=3.5)
        ax.plot([-1.2, 1.2], [-gap / 2, -gap / 2], color=C_OBJ, lw=3.5)
        ax.text(1.3, gap / 2, "+", fontsize=16, color=C_FORCE)
        ax.text(1.3, -gap / 2, "−", fontsize=16, color=C_VEL)
        for xx in np.linspace(-1.0, 1.0, 7):
            for yy0 in np.linspace(gap / 2, -gap / 2, 3):
                ax.annotate("", xy=(xx, yy0 - gap / 3), xytext=(xx, yy0),
                            arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=1.2))
        for k in range(-2, 3):
            ax.plot([-1.2, 1.2], [k * gap / 5, k * gap / 5], color="#888", lw=0.8, ls=":")
        ax.text(0, gap / 2 + 0.15, f"$E={E:g}$ N/C", ha="center", fontsize=11)
        ax.text(0, -gap / 2 - 0.28, f"$d={d * 100:g}$ cm", ha="center", fontsize=11)
        ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.4, 1.4)
    else:
        # dipole or same charges
        q1 = spec.get("q1", 1); q2 = spec.get("q2", -1); sep = spec.get("sep", 2)
        x1, x2 = -sep / 2, sep / 2
        phi = _phi(q1, x1, 0) + _phi(q2, x2, 0)
        Ex, Ey = np.gradient(-phi, xs, ys)
        ax.contour(X, Y, phi, levels=18, colors="#888", linewidths=0.8, alpha=0.7)
        _field_arrows(ax, X, Y, Ex, Ey, density=0.35, color=C_ELEC)
        ax.plot([x1], [0], "o", color=C_FORCE, ms=14, zorder=6)
        ax.plot([x2], [0], "o", color=C_FORCE if q2 > 0 else C_VEL, ms=14, zorder=6)
        ax.text(x1, 0.25, "+q" if q1 > 0 else "−q", ha="center", fontsize=12)
        ax.text(x2, 0.25, "+q" if q2 > 0 else "−q", ha="center", fontsize=12)
    ax.set_aspect("equal")
    clean_axes(ax)
    ax.set_title(title or "电场线与等势线（青色箭头=电场线，灰线=等势线）", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 2. 带电粒子受力图（匀强电场中）
# ----------------------------------------------------------------------------
def draw_charge(spec, out="charge.png", title=None, size=(8, 6), pdf=False):
    """带电粒子受力图。spec: {"q":1,"E":100,"v0":0,"L":0.05,"d":0.02,"kind":"deflect|accelerate","m":9.1e-31}
      kind='deflect' 两平行板间偏转；'accelerate' 加速
    """
    kind = spec.get("kind", "deflect")
    q = spec.get("q", 1); E = spec.get("E", 100); v0 = spec.get("v0", 0)
    fig, ax = new_fig(*size)
    if kind == "deflect":
        L = 1.6; d = 1.0
        ax.plot([0, L], [d / 2, d / 2], color=C_OBJ, lw=3.5)
        ax.plot([0, L], [-d / 2, -d / 2], color=C_OBJ, lw=3.5)
        ax.text(L + 0.08, d / 2, "+", fontsize=15, color=C_FORCE)
        ax.text(L + 0.08, -d / 2, "−", fontsize=15, color=C_VEL)
        # 电场方向（向下）
        for xx in np.linspace(0.15, L - 0.15, 5):
            ax.annotate("", xy=(xx, -d / 2 + 0.05), xytext=(xx, d / 2 - 0.05),
                        arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=1.0, alpha=0.7))
        ax.text(L / 2, d / 2 + 0.14, f"$E={E:g}$ N/C", ha="center", fontsize=11, color=C_ELEC)
        # 粒子 从左侧进入
        ax.plot([0], [0], "o", color=C_FORCE, ms=11, zorder=6)
        ax.text(-0.12, 0.18, "q", fontsize=13, color=C_FORCE)
        arrow(ax, -0.05, 0, -0.7, 0, color=C_VEL, lw=2.0)
        ax.text(-0.65, 0.14, f"$v_0={v0:g}$ m/s", fontsize=10, color=C_VEL)
        # 受力：电场力向上/下（看 q 符号），重力（若给）
        Fe = q * E
        arrow(ax, 0.02, 0.02, 0.02, 0.02 + (0.45 if Fe > 0 else -0.45), color=C_FORCE, lw=2.2)
        ax.text(0.14, 0.5 if Fe > 0 else -0.5, f"$F=qE={abs(Fe):g}$ N", fontsize=10, color=C_FORCE)
        # 偏转轨迹
        tt = np.linspace(0, 1, 60)
        yy = (0.5 * (Fe / max(spec.get("m", 1e-30), 1e-40)) * (tt * 0.6) ** 2) if Fe > 0 else -(0.5 * (abs(Fe) / max(spec.get("m", 1e-30), 1e-40)) * (tt * 0.6) ** 2)
        yy = np.clip(yy * 1e30 * 1e-0, -d / 2, d / 2) * 0  # 不画夸张轨迹
        ax.set_xlim(-0.9, L + 0.4); ax.set_ylim(-d / 2 - 0.5, d / 2 + 0.5)
    else:
        # 加速场：两板，粒子从正极向负极加速
        ax.plot([0, 0], [-0.8, 0.8], color=C_OBJ, lw=3.5)
        ax.plot([1.2, 1.2], [-0.8, 0.8], color=C_OBJ, lw=3.5)
        ax.text(-0.15, 0.9, "+", fontsize=16, color=C_FORCE)
        ax.text(1.35, 0.9, "−", fontsize=16, color=C_VEL)
        for yy in np.linspace(-0.6, 0.6, 5):
            ax.annotate("", xy=(1.1, yy), xytext=(0.1, yy), arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=1.2))
        ax.plot([0.05], [0], "o", color=C_FORCE, ms=11, zorder=6)
        arrow(ax, 0.05, 0, 0.9, 0, color=C_FORCE, lw=2.0)
        ax.text(0.5, 0.16, "$F=qE$", fontsize=11, color=C_FORCE)
        ax.text(0.6, -1.0, "$U$", fontsize=13, ha="center")
        ax.set_xlim(-0.4, 1.6); ax.set_ylim(-1.2, 1.2)
    clean_axes(ax)
    ax.set_title(title or "带电粒子在电场中的受力图", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 3. 电路及等效电路示意图
# ----------------------------------------------------------------------------
def _battery(ax, x, y, label="E, r"):
    """电池符号（长线=正极 短线=负极），(x,y) 为中心。"""
    ax.plot([x - 0.08, x - 0.08], [y - 0.28, y + 0.28], color="k", lw=3.0)
    ax.plot([x + 0.08, x + 0.08], [y - 0.14, y + 0.14], color="k", lw=3.0)
    if label:
        ax.text(x, y - 0.42, label, ha="center", fontsize=10)


def _resistor(ax, x, y, label="", vertical=False, w=0.5, h=0.18):
    from matplotlib.patches import Rectangle
    if vertical:
        ax.add_patch(Rectangle((x - h / 2, y - w / 2), h, w, fc="white", ec="k", lw=1.6, zorder=3))
    else:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec="k", lw=1.6, zorder=3))
    if label:
        ax.text(x, y + (0.25 if not vertical else 0), label, ha="center", va="bottom", fontsize=10)


def draw_circuit(spec, out="circuit.png", title=None, size=(9, 6), pdf=False):
    """电路及等效电路图。
    spec: {"kind":"series|parallel|mixed|internal",
           "E":12,"r":1,"R1":4,"R2":6,"R3":3,"key":true,"switch":true,"ammeter":true,"voltmeter":true}
      series : 电源(E,r) + 开关 + R1 + R2 串
      parallel: 电源 + 干路开关 + R1∥R2
      mixed  : R1 串 (R2∥R3)
      internal: 电源内阻电路（闭合电路欧姆定律）R1 串 + 电压表跨 R1
    """
    kind = spec.get("kind", "series")
    E, r = spec.get("E", 12), spec.get("r", 1)
    R1, R2, R3 = spec.get("R1", 4), spec.get("R2", 6), spec.get("R3", 3)
    fig, ax = new_fig(*size)
    ax.set_xlim(-1.2, 8.6); ax.set_ylim(-2.2, 3.0)

    if kind == "series":
        # 矩形回路：底边 电源+开关，上边 R1 R2
        ax.plot([0, 0], [0, 2]); ax.plot([0, 8], [2, 2]); ax.plot([8, 8], [0, 2]); ax.plot([0, 8], [0, 0])
        _battery(ax, 2.2, 0, f"$E={E:g}$ V, $r={r:g}$ Ω")
        # 开关
        ax.plot([4.6, 5.1], [0, 0.0])
        ax.plot([5.1, 5.6], [0, 0.28], color=C_FORCE, lw=2.0)
        ax.plot([5.6, 5.6], [0, 0]); ax.text(5.1, -0.45, "S", ha="center")
        _resistor(ax, 2.0, 2.0, f"$R_1={R1:g}$ Ω")
        _resistor(ax, 6.0, 2.0, f"$R_2={R2:g}$ Ω")
        ax.set_title(title or f"串联电路：$R$总$=R_1+R_2$，$I=\\dfrac{{E}}{{R_1+R_2+r}}$", fontsize=11)
    elif kind == "parallel":
        ax.plot([0, 0], [0, 2]); ax.plot([0, 8], [2, 2]); ax.plot([8, 8], [0, 2]); ax.plot([0, 8], [0, 0])
        _battery(ax, 2.0, 0, f"$E={E:g}$ V, $r={r:g}$ Ω")
        # 节点 (4,2) → (4,0)，两并联支路
        ax.plot([4, 8], [1.0, 1.0]); ax.plot([4, 4], [0.2, 1.8]) if False else None
        ax.plot([4, 4], [1.0, 2.0]); ax.plot([4, 4], [1.0, 0.0])
        _resistor(ax, 6.0, 2.0, f"$R_1={R1:g}$ Ω")
        _resistor(ax, 6.0, 1.0, "", )
        ax.text(6.0, 0.62, f"$R_2={R2:g}$ Ω", ha="center", fontsize=10)
        ax.set_title(title or "并联电路：1/R并 = 1/R1 + 1/R2", fontsize=11)
    elif kind == "mixed":
        ax.plot([0, 0], [0, 2.2]); ax.plot([0, 8], [2.2, 2.2]); ax.plot([8, 8], [0, 2.2]); ax.plot([0, 8], [0, 0])
        _battery(ax, 2.0, 0, f"$E={E:g}$ V")
        _resistor(ax, 2.2, 2.2, f"$R_1={R1:g}$ Ω")
        ax.plot([4.2, 4.2], [0.3, 2.2]); ax.plot([4.2, 8], [0.3, 0.3]) if False else None
        ax.plot([4.2, 4.2], [0.3, 2.2]); ax.plot([4.2, 8], [0.3, 0.3]); ax.plot([4.2, 8], [2.2, 2.2])
        _resistor(ax, 6.0, 2.2, f"$R_2={R2:g}$ Ω")
        _resistor(ax, 6.0, 1.2, "")
        ax.text(6.0, 0.82, f"$R_3={R3:g}$ Ω", ha="center", fontsize=10)
        ax.set_title(title or f"混联：$R_1$ 串 ($R_2$∥$R_3$)", fontsize=11)
    elif kind == "internal":
        ax.plot([0, 0], [0, 2]); ax.plot([0, 8], [2, 2]); ax.plot([8, 8], [0, 2]); ax.plot([0, 8], [0, 0])
        _battery(ax, 2.0, 0, f"$E={E:g}$ V, $r={r:g}$ Ω")
        _resistor(ax, 5.0, 2.0, f"$R={R1:g}$ Ω")
        # 电压表跨 R
        ax.plot([4.2, 4.2], [1.1, 2.0]); ax.plot([5.8, 5.8], [1.1, 2.0]); ax.plot([4.2, 5.8], [1.1, 1.1])
        from matplotlib.patches import Circle
        ax.add_patch(Circle((5.0, 1.1), 0.28, fc="white", ec="k", lw=1.4))
        ax.text(5.0, 1.1, "V", ha="center", va="center", fontsize=10)
        ax.set_title(title or "闭合电路欧姆定律：$E=U_{外}+Ir$", fontsize=11)
    clean_axes(ax)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 3b. 通用电路图（节点-边拓扑）
# ----------------------------------------------------------------------------
def _circ_elem(ax, kind, x0, y0, x1, y1, label="", value=None):
    """在 (x0,y0)-(x1,y1) 的线段上画一个元件（水平或竖直）。"""
    from matplotlib.patches import Rectangle, Circle
    horiz = abs(y1 - y0) < 1e-9
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.plot([x0, x1], [y0, y1], color="k", lw=1.6)
    if kind == "wire":
        return
    if kind == "R":          # 电阻：矩形
        w, h = (0.7, 0.28) if horiz else (0.28, 0.7)
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec="k", lw=1.6, zorder=4))
    elif kind == "lamp":     # 灯泡：圆内 ×
        ax.add_patch(Circle((cx, cy), 0.25, fc="white", ec="k", lw=1.4, zorder=4))
        ax.plot([cx - 0.17, cx + 0.17], [cy - 0.17, cy + 0.17], color="k", lw=1.1, zorder=5)
        ax.plot([cx - 0.17, cx + 0.17], [cy + 0.17, cy - 0.17], color="k", lw=1.1, zorder=5)
    elif kind == "battery":  # 电源（长=正 短=负）
        if horiz:
            ax.plot([cx - 0.12, cx - 0.12], [cy - 0.3, cy + 0.3], color="k", lw=3.0, zorder=5)
            ax.plot([cx + 0.12, cx + 0.12], [cy - 0.16, cy + 0.16], color="k", lw=3.0, zorder=5)
        else:
            ax.plot([cx - 0.3, cx + 0.3], [cy + 0.12, cy + 0.12], color="k", lw=3.0, zorder=5)
            ax.plot([cx - 0.16, cx + 0.16], [cy - 0.12, cy - 0.12], color="k", lw=3.0, zorder=5)
    elif kind == "switch":   # 开关（断开）
        if horiz:
            ax.plot([cx - 0.25, cx - 0.1], [cy, cy], color="k", lw=1.6)
            ax.plot([cx - 0.1, cx + 0.22], [cy, cy + 0.22], color=C_FORCE, lw=2.0)
            ax.plot([cx + 0.22, cx + 0.25], [cy, cy], color="k", lw=1.6) if False else None
        else:
            ax.plot([cx, cx], [cy - 0.25, cy - 0.1], color="k", lw=1.6)
            ax.plot([cx, cx + 0.22], [cy - 0.1, cy + 0.22], color=C_FORCE, lw=2.0)
    elif kind == "A":        # 电流表
        ax.add_patch(Circle((cx, cy), 0.25, fc="white", ec="k", lw=1.4, zorder=4))
        ax.text(cx, cy, "A", ha="center", va="center", fontsize=10, zorder=5)
    elif kind == "V":        # 电压表
        ax.add_patch(Circle((cx, cy), 0.25, fc="white", ec="k", lw=1.4, zorder=4))
        ax.text(cx, cy, "V", ha="center", va="center", fontsize=10, zorder=5)
    elif kind == "rheostat": # 滑动变阻器：矩形 + 斜箭头
        w, h = (0.9, 0.28) if horiz else (0.28, 0.9)
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec="k", lw=1.6, zorder=4))
        ax.annotate("", xy=(cx + 0.1, cy + 0.42), xytext=(cx - 0.3, cy - 0.42) if horiz else (cx - 0.3, cy - 0.4),
                    arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=1.3))
    elif kind == "C":        # 电容
        if horiz:
            ax.plot([cx - 0.08, cx - 0.08], [cy - 0.25, cy + 0.25], color="k", lw=2.4)
            ax.plot([cx + 0.08, cx + 0.08], [cy - 0.25, cy + 0.25], color="k", lw=2.4)
        else:
            ax.plot([cx - 0.25, cx + 0.25], [cy - 0.08, cy + 0.08], color="k", lw=2.4)
            ax.plot([cx - 0.25, cx + 0.25], [cy + 0.08, cy - 0.08], color="k", lw=2.4)
    elif kind == "source":   # 电源（圆圈内 ~ 或 V）
        ax.add_patch(Circle((cx, cy), 0.25, fc="white", ec="k", lw=1.4, zorder=4))
        ax.text(cx, cy, "~", ha="center", va="center", fontsize=11, zorder=5)
    else:  # 未知 → 标签
        ax.text(cx, cy, kind, fontsize=8)
    if label:
        if horiz:
            ax.text(cx, cy + 0.36, label, ha="center", va="bottom", fontsize=9)
        else:
            ax.text(cx + 0.32, cy, label, ha="left", va="center", fontsize=9)


def _polyline_point_split(pts):
    """沿折线按弧长比例取 0.2 与 0.8 位置（返回中间段两端点 q1,q2 与前后引线折线）。"""
    pts = np.asarray(pts, dtype=float)
    seg = np.diff(pts, axis=0)
    sl = np.hypot(seg[:, 0], seg[:, 1])
    tot = sl.sum() or 1.0
    cum = np.concatenate([[0], np.cumsum(sl)])

    def at(frac):
        t = frac * tot
        i = int(np.searchsorted(cum, t, side="right") - 1)
        i = max(0, min(i, len(seg) - 1))
        if sl[i] < 1e-12:
            return pts[i]
        return pts[i] + seg[i] * ((t - cum[i]) / sl[i])

    q1, q2 = at(0.2), at(0.8)
    head = [pts[0]] + [p for p in pts[1:] if np.linalg.norm(p - q1) < np.linalg.norm(p - pts[0]) and np.linalg.norm(p - q1) < 1e-12]
    return q1, q2


def _ortho_route(p1, p2, style="hv", mid_frac=0.5):
    """两点之间的正交折线（L 形或 Z 形）。
    style="hv": 先水平后垂直；"vh": 先垂直后水平；"auto": 差异大的方向先走；
    "z": 中段水平（Z 形）；"bridge": 拱桥（跨越用，避免与其它线同线）。"""
    p1 = np.asarray(p1, float); p2 = np.asarray(p2, float)
    dx, dy = p2 - p1
    if abs(dx) < 1e-9 or abs(dy) < 1e-9:
        return [p1, p2]
    if style == "hv":
        return [p1, np.array([p2[0], p1[1]]), p2]
    if style == "vh":
        return [p1, np.array([p1[0], p2[1]]), p2]
    if style == "z":
        m = p1 + mid_frac * (p2 - p1)
        if abs(dx) >= abs(dy):
            return [p1, np.array([m[0], p1[1]]), np.array([m[0], p2[1]]), p2]
        return [p1, np.array([p1[0], m[1]]), np.array([p2[0], m[1]]), p2]
    # auto：先走较长的方向
    return [p1, np.array([p2[0], p1[1]]), p2] if abs(dx) >= abs(dy) else [p1, np.array([p1[0], p2[1]]), p2]


def draw_circuit_graph(spec, out="circuit_graph.png", title=None, size=(10, 6), pdf=False):
    """通用电路图：节点-边拓扑（支持自动正交走线）。

    spec:
      {"nodes": {"A":[0,0], "B":[6,0], ...},
       "edges": [["A","B","R","$R_1$"],          # [n1, n2, 类型, 标签]
                 ["B","C","battery","$E$"], ["C","A","wire"]],
       "route": "auto" | "straight" | "hv" | "vh",   # 节点不在同一水平/竖直时的走线方式
       "edge_route": {"B-C": [[3,0],[3,3]]},         # 单独给某条边指定折线拐点（可选）
       "junction_dots": true}
    元件类型：R/lamp/battery/switch/A/V/rheostat/C/source/wire
    route="auto"：节点对齐则直连；否则走正交 L 形（与 classic 电路图一致）。
    """
    spec_nodes = spec["nodes"]; edges = spec["edges"]
    nodes = {k: np.array(v, dtype=float) for k, v in spec_nodes.items()}
    route = spec.get("route", "auto")
    fig, ax = new_fig(*size)
    for e in edges:
        n1, n2 = e[0], e[1]
        kind = e[2] if len(e) > 2 else "wire"
        label = e[3] if len(e) > 3 else ""
        p1, p2 = nodes[n1], nodes[n2]
        # 1) 显式折线拐点
        key = f"{n1}-{n2}"; key2 = f"{n2}-{n1}"
        if "edge_route" in spec and (key in spec["edge_route"] or key2 in spec["edge_route"]):
            wp = spec["edge_route"].get(key, spec["edge_route"].get(key2))
            pts = [p1] + [np.array(q, float) for q in wp] + [p2]
        else:
            aligned = abs(p1[0] - p2[0]) < 1e-9 or abs(p1[1] - p2[1]) < 1e-9
            if route == "straight" or aligned:
                pts = [p1, p2]
            elif route in ("hv", "vh", "auto", "z"):
                pts = _ortho_route(p1, p2, route)
            else:
                pts = [p1, p2]
        # 2) 弧长参数化 → 中间 60% 放元件
        pts_a = np.asarray(pts, float)
        seg = np.diff(pts_a, axis=0)
        sl = np.hypot(seg[:, 0], seg[:, 1]); tot = sl.sum() or 1.0
        cum = np.concatenate([[0], np.cumsum(sl)])

        def at(frac):
            t = frac * tot
            i = int(np.searchsorted(cum, t, side="right") - 1)
            i = max(0, min(i, len(seg) - 1))
            if sl[i] < 1e-12:
                return pts_a[i]
            return pts_a[i] + seg[i] * ((t - cum[i]) / sl[i])

        q1, q2 = at(0.2), at(0.8)
        # 3) 引线：从 p1 沿折线走到 q1（跳过 q1→q2），再 q2 走到 p2
        idx_q1 = None
        for i in range(len(pts_a) - 1):
            d0 = np.linalg.norm(pts_a[i] - q1); d1 = np.linalg.norm(pts_a[i + 1] - q1)
            if abs(d0 + d1 - sl[i]) < 1e-6:
                idx_q1 = i; break
        idx_q2 = None
        for i in range(len(pts_a) - 1):
            d0 = np.linalg.norm(pts_a[i] - q2); d1 = np.linalg.norm(pts_a[i + 1] - q2)
            if abs(d0 + d1 - sl[i]) < 1e-6:
                idx_q2 = i; break
        if idx_q1 is not None and idx_q2 is not None:
            head = [pts_a[j] for j in range(0, idx_q1 + 1)] + [q1]
            tail = [q2] + [pts_a[j] for j in range(idx_q2 + 1, len(pts_a))]
        else:
            head = [p1, q1]; tail = [q2, p2]
        head = np.array(head); tail = np.array(tail)
        if len(head) > 1:
            ax.plot(head[:, 0], head[:, 1], color="k", lw=1.6)
        if len(tail) > 1:
            ax.plot(tail[:, 0], tail[:, 1], color="k", lw=1.6)
        _circ_elem(ax, kind, q1[0], q1[1], q2[0], q2[1], label)
        # 至少画连接线（若 elem 长度 0 → 画 wire）
        if np.linalg.norm(q2 - q1) < 1e-9:
            ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color="k", lw=1.6)
    if spec.get("junction_dots", True):
        deg = {}
        for e in edges:
            deg[e[0]] = deg.get(e[0], 0) + 1; deg[e[1]] = deg.get(e[1], 0) + 1
        for k, p in nodes.items():
            if deg.get(k, 0) >= 3:
                ax.plot(p[0], p[1], "o", color="k", ms=6, zorder=6)
    ax.set_aspect("equal"); clean_axes(ax)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 4. I-U 特性曲线
# ----------------------------------------------------------------------------
def draw_iu(spec, out="iu.png", title=None, size=(8, 6), pdf=False):
    """I-U 特性曲线。spec: {"kind":"resistor|bulb|emf|series_parallel|load",
        "R":5, "I_max":2, "points":[[U,V],...], "E":12,"r":1}
      resistor: 直线 I=U/R
      bulb: 非线性（小灯泡，电阻随温度升高增大）I = k U^0.6 形式
      emf: 电源 U-I 图 U=E-Ir
      load: 电源 U-I 与外电阻 U=IR 交点（工作点）
    """
    kind = spec.get("kind", "resistor")
    fig, ax = new_fig(*size)
    ax.axhline(0, color="k", lw=0.9); ax.axvline(0, color="k", lw=0.9)

    if kind in ("resistor", "emf", "load", "bulb"):
        if kind == "resistor":
            R = spec.get("R", 5); I = np.linspace(0, spec.get("I_max", 2), 100)
            ax.plot(R * I, I, color=C_VEL, lw=2.6, label=f"$I=U/R$，$R={R:g}$ Ω")
            ax.set_xlabel("$U$ / V"); ax.set_ylabel("$I$ / A")
            ax.text(0.03, 0.9, "斜率 $k=\\dfrac{1}{R}$", transform=ax.transAxes)
        elif kind == "bulb":
            I = np.linspace(0, spec.get("I_max", 1.5), 200)
            U = 0.5 * I + 2.0 * I ** 1.6
            ax.plot(U, I, color=C_FORCE, lw=2.6, label="小灯泡 $I$-$U$ 曲线")
            ax.set_xlabel("$U$ / V"); ax.set_ylabel("$I$ / A")
            for i in range(0, len(I), 40):
                x0, y0 = U[i], I[i]
                k = (I[min(i + 1, len(I) - 1)] - I[max(i - 1, 0)]) / (U[min(i + 1, len(U) - 1)] - U[max(i - 1, 0)] + 1e-12)
                ax.plot([x0 - 0.3, x0 + 0.3], [y0 - 0.3 * k, y0 + 0.3 * k], ls=":", color="gray", lw=1.0)
            ax.text(0.05, 0.7, "电阻随温度升高而增大\\n（切线斜率 $1/R$ 变小）", transform=ax.transAxes, fontsize=10, color="#555")
        elif kind == "emf":
            E, r = spec.get("E", 12), spec.get("r", 1)
            I = np.linspace(0, E / r * 0.98, 100)
            ax.plot(I, E - r * I, color=C_ACC, lw=2.6)
            ax.plot([0], [E], "o", color=C_FORCE); ax.annotate(f"$E={E:g}$ V（纵截距）", xy=(0, E), textcoords="offset points", xytext=(8, 8), fontsize=10)
            ax.plot([E / r], [0], "o", color=C_FORCE); ax.annotate(f"$I_{{短}}=E/r={E/r:g}$ A", xy=(E / r, 0), textcoords="offset points", xytext=(-100, -20), fontsize=10)
            ax.set_xlabel("$I$ / A"); ax.set_ylabel("$U$ / V")
            ax.text(0.3, 0.8, "纵截距 = $E$，斜率 $|k|=r$", transform=ax.transAxes, fontsize=10)
        elif kind == "load":
            E, r, R = spec.get("E", 12), spec.get("r", 1), spec.get("R", 5)
            I = np.linspace(0, E / r * 0.98, 100)
            ax.plot(I, E - r * I, color=C_ACC, lw=2.4, label="电源 $U=E-Ir$")
            ax.plot(I, R * I, color=C_VEL, lw=2.4, label="外电阻 $U=IR$")
            Iw = E / (R + r); Uw = Iw * R
            ax.plot([Iw], [Uw], "o", color=C_FORCE, ms=9, zorder=6)
            ax.annotate(f"工作点(${Iw:.2f}$ A, ${Uw:.2f}$ V)", xy=(Iw, Uw), textcoords="offset points", xytext=(10, 10), fontsize=10, color=C_FORCE)
            ax.set_xlabel("$I$ / A"); ax.set_ylabel("$U$ / V"); ax.legend(fontsize=9)
    elif kind == "series_parallel":
        R1, R2 = spec.get("R1", 4), spec.get("R2", 6)
        I = np.linspace(0, 2, 50)
        ax.plot(R1 * I, I, color=C_VEL, lw=2.4, label=f"$R_1={R1:g}$ Ω")
        ax.plot(R2 * I, I, color=C_ACC, lw=2.4, label=f"$R_2={R2:g}$ Ω")
        ax.plot((R1 + R2) * I, I, color=C_FORCE, lw=2.6, label=f"$R_1+R_2={R1+R2:g}$ Ω（串）")
        Rp = R1 * R2 / (R1 + R2)
        ax.plot(Rp * I, I, color="#9467bd", lw=2.6, ls="--", label=f"$R$并$={Rp:.2f}$ Ω")
        ax.set_xlabel("$U$ / V"); ax.set_ylabel("$I$ / A"); ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(title or "I-U 特性曲线", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 5. 磁场及磁感线
# ----------------------------------------------------------------------------
def _field_direction(ax, kind, x, y, cx=0, cy=0):
    """返回 (nx, ny) 磁场方向单位向量（示意）。"""
    if kind == "uniform":
        return (0, 1)
    if kind == "wire":     # 直导线电流垂直纸面向外 → 逆时针圆
        dx, dy = x - cx, y - cy
        r = math.hypot(dx, dy) + 1e-9
        return (-dy / r, dx / r)
    if kind == "loop":     # 圆形电流（俯视）
        return (0, 0)
    return (0, 1)


def draw_magfield(spec, out="magfield.png", title=None, size=(8, 7), pdf=False):
    """磁场及磁感线示意图。spec: {"kind":"uniform|wire|loop|bar","B":0.5,"R":1.0,"direction":"out|in|up|down"}
      uniform: 匀强磁场，点 ⊙(out) / ⊙(in) 或箭头
      wire   : 直导线周围磁感线（同心圆，右手螺旋）
      loop   : 圆形电流 Magnetic field of a loop（简化：环上电流 + 轴线上磁场）
    """
    kind = spec.get("kind", "uniform")
    direction = spec.get("direction", "out")
    B = spec.get("B", 0.5)
    fig, ax = new_fig(*size)
    if kind == "uniform":
        n = 7
        for i in range(n):
            for j in range(n):
                x = -3 + 6 * i / (n - 1); y = -3 + 6 * j / (n - 1)
                if direction == "out":
                    ax.plot(x, y, "o", mfc="white", mec=C_MAG, ms=10)
                    ax.plot(x, y, "o", color=C_MAG, ms=2.5)
                elif direction == "in":
                    ax.plot(x, y, "o", mfc="white", mec=C_MAG, ms=10)
                    ax.plot([x - 0.09, x + 0.09], [y, y], color=C_MAG, lw=1.0)
                    ax.plot([x, x], [y - 0.09, y + 0.09], color=C_MAG, lw=1.0)
                elif direction == "up":
                    ax.annotate("", xy=(x, y + 0.4), xytext=(x, y - 0.3), arrowprops=dict(arrowstyle="-|>", color=C_MAG, lw=1.2))
                else:
                    ax.annotate("", xy=(x, y - 0.4), xytext=(x, y + 0.3), arrowprops=dict(arrowstyle="-|>", color=C_MAG, lw=1.2))
        ax.text(-2.9, 3.3, f"匀强磁场 $B={B:g}$ T（" + {"out": "垂直纸面向外 ⊙", "in": "垂直纸面向里 ⊗", "up": "向上", "down": "向下"}[direction] + "）", fontsize=10)
        ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.6)
    elif kind == "wire":
        R = spec.get("R", 1.0)
        ax.plot([0], [0], "o", color=C_FORCE, ms=14, zorder=6)
        ax.text(0.12, 0.12, "I（垂直纸面向外）", fontsize=10, color=C_FORCE)
        for r in (0.8, 1.5, 2.3):
            th = np.linspace(0, 2 * np.pi, 200)
            ax.plot(r * np.cos(th), r * np.sin(th), color=C_MAG, lw=1.2, ls="--")
            # 方向（逆时针）
            for a in np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3:
                ax.annotate("", xy=((r + 0.05) * math.cos(a + 0.12), (r + 0.05) * math.sin(a + 0.12)),
                            xytext=(r * math.cos(a), r * math.sin(a)), arrowprops=dict(arrowstyle="-|>", color=C_MAG, lw=1.4))
        ax.text(0.5 * 0 + 1.1, 1.3, "右手螺旋：磁感线逆时针", fontsize=10, color=C_MAG)
        ax.set_xlim(-2.8, 2.8); ax.set_ylim(-2.8, 2.8)
    elif kind == "loop":
        R = spec.get("R", 1.0)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(R * np.cos(th), R * np.sin(th), color=C_FORCE, lw=2.0)
        # 电流方向（逆时针）
        for a in np.linspace(0, 2 * np.pi, 4, endpoint=False):
            ax.annotate("", xy=((R + 0.08) * math.cos(a + 0.2), (R + 0.08) * math.sin(a + 0.2)),
                        xytext=(R * math.cos(a), R * math.sin(a)), arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=1.8))
        # 轴线磁场（中心向外/内）
        ax.plot([0], [0], "x", color=C_MAG, ms=12)
        ax.text(0.12, 0.12, "⊙" if direction == "out" else "⊗", fontsize=16, color=C_MAG)
        ax.text(0.2, -0.6, "环中心 $B$ 方向由安培定则定", fontsize=10, color=C_MAG)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    clean_axes(ax)
    ax.set_title(title or "磁场及磁感线示意图", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 6. 带电粒子在电场、磁场中的运动轨迹
# ----------------------------------------------------------------------------
def draw_charged(spec, out="charged.png", title=None, size=(8.5, 7), pdf=False):
    """带电粒子在匀强磁场（或电场）中的轨迹。

    spec:
      field     : "mag" | "elec"
      B, q, m, v: 磁感应强度 / 电荷 / 质量 / 速率
      direction : "out"(⊙) | "in"(⊗)
      region    : {"x0","x1","y0","y1"}  矩形区域（field=mag, region_type="rect" 默认）
                  或 {"shape":"circle","cx","cy","r"}  圆形区域
      v_angle   : 入射速度与 +x 方向夹角（度，默认 0 → 水平向右）
      entry     : 入点（默认取区域左边界中点）
      R         : 直接指定半径（否则 R=mv/(qB)）
      kind      : "circle"（默认）| "helix"（速度与 B 有夹角 → 螺旋，仅示意）
    """
    field = spec.get("field", "mag")
    q = spec.get("q", 1.6e-19); m = spec.get("m", 1.67e-27); v = spec.get("v", 1e6); B = spec.get("B", 0.01)
    direction = spec.get("direction", "out")
    fig, ax = new_fig(*size)

    if field == "mag":
        reg = spec.get("region", {"x0": -2.2, "x1": 2.2, "y0": -2.2, "y1": 0.0})
        shape = reg.get("shape", "rect")
        if shape == "circle":
            ccx, ccy, cr = reg.get("cx", 0), reg.get("cy", 0), reg.get("r", 1.5)
            def inside_mask(xx, yy):
                return (xx - ccx) ** 2 + (yy - ccy) ** 2 <= cr ** 2
            th_ = np.linspace(0, 2 * np.pi, 300)
            ax.plot(ccx + cr * np.cos(th_), ccy + cr * np.sin(th_), color="#888", ls="--", lw=1.1)
            # 磁场符号铺在圆内（网格筛选）
            xs_ = np.linspace(ccx - cr, ccx + cr, 9); ys_ = np.linspace(ccy - cr, ccy + cr, 9)
            for px in xs_:
                for py in ys_:
                    if (px - ccx) ** 2 + (py - ccy) ** 2 <= (cr * 0.9) ** 2:
                        _mag_symbol(ax, px, py, direction)
            # 入点：圆的左边界
            x_in, y_in = ccx - cr, ccy
        else:
            x0, x1, y0, y1 = reg["x0"], reg["x1"], reg["y0"], reg["y1"]
            def inside_mask(xx, yy):
                return (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            nx, ny = 6, 3
            for i in range(nx):
                for j in range(ny):
                    px = x0 + (x1 - x0) * (i + 0.5) / nx
                    py = y0 + (y1 - y0) * (j + 0.5) / ny
                    _mag_symbol(ax, px, py, direction)
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#888", ls="--", lw=1.0)
            x_in, y_in = x0, 0.0

        R = spec.get("R", None)
        if R is None:
            R = m * v / (q * B)
        # 入射方向
        ang = math.radians(spec.get("v_angle", 0.0))
        vx, vy = math.cos(ang), math.sin(ang)
        if "entry" in spec:
            x_in, y_in = spec["entry"]
        # 洛伦兹力方向 → 圆心方向
        if direction == "out":
            cx_dir, cy_dir = vy, -vx
        else:
            cx_dir, cy_dir = -vy, vx
        if q < 0:
            cx_dir, cy_dir = -cx_dir, -cy_dir
        C = (x_in + R * cx_dir, y_in + R * cy_dir)
        th = np.linspace(0, 2 * np.pi, 2400)
        xx = C[0] + R * np.cos(th); yy = C[1] + R * np.sin(th)
        ax.plot(xx, yy, ls=":", color="gray", lw=1.0)
        inside = inside_mask(xx, yy)
        ins = inside.astype(int)
        segs = []
        if ins.all():
            segs = [(xx, yy)]
        else:
            z = int(np.argmin(ins))
            ins_r = np.roll(ins, -z); xx_r = np.roll(xx, -z); yy_r = np.roll(yy, -z)
            edges = np.flatnonzero(np.diff(ins_r) != 0)
            for ei in range(0, len(edges), 2):
                a_ = edges[ei] + 1; b_ = edges[ei + 1] if ei + 1 < len(edges) else len(ins_r) - 1
                segs.append((xx_r[a_:b_ + 1], yy_r[a_:b_ + 1]))
        exit_seg = None
        for (sx, sy) in segs:
            if len(sx) < 3:
                continue
            ax.plot(sx, sy, color=C_FORCE, lw=2.6)
            ax.plot([sx[0]], [sy[0]], "o", color=C_FORCE, ms=8)
            ax.plot([sx[-1]], [sy[-1]], "o", color=C_FORCE, ms=8)
            exit_seg = (sx, sy)
        if exit_seg is not None and spec.get("extend_exit", True):
            sx, sy = exit_seg
            # 出界点切线方向 = 半径的垂线（v 的方向）
            ex, ey = sx[-1], sy[-1]
            rvx, rvy = ex - C[0], ey - C[1]
            rn = math.hypot(rvx, rvy) or 1.0
            # 取与前一段方向一致的那一个切向
            tx, ty = -rvy / rn, rvx / rn
            if len(sx) >= 2:
                dx_, dy_ = sx[-1] - sx[-2], sy[-1] - sy[-2]
                if tx * dx_ + ty * dy_ < 0:
                    tx, ty = -tx, -ty
            L_exit = spec.get("exit_len", 0.45 * R)
            ax.plot([ex, ex + tx * L_exit], [ey, ey + ty * L_exit], color=C_FORCE, lw=2.0, ls="--")
            ax.annotate("", xy=(ex + tx * L_exit, ey + ty * L_exit), xytext=(ex, ey),
                        arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=1.6, ls="--"))
            # 偏转角（圆心角）
            vx0_, vy0_ = vx, vy
            ang = math.degrees(math.acos(max(-1.0, min(1.0, tx * vx0_ + ty * vy0_))))
            ax.text(ex, ey + 0.06 * R, f"出界", fontsize=9, color=C_FORCE, ha="left")
            ax.text(0.02, 0.02, f"偏转角 θ = {ang:.1f}°（圆心角 = 偏转角；弦切角 = θ/2）", transform=ax.transAxes, fontsize=9, color="#333")
        ax.plot([C[0]], [C[1]], "o", color="#333", ms=6)
        ax.text(C[0] + 0.06, C[1] + 0.08, "$O$", fontsize=12)
        ax.plot([C[0], x_in], [C[1], y_in], ls="--", color="#9467bd", lw=1.0)
        ax.text((C[0] + x_in) / 2 + 0.07, (C[1] + y_in) / 2 + 0.15, f"$R={R:.3g}$", color="#9467bd", fontsize=10)
        arrow(ax, x_in, y_in, x_in + 0.5 * vx, y_in + 0.5 * vy, color=C_VEL, lw=2.0)
        ax.text(x_in + 0.55 * vx + 0.05, y_in + 0.55 * vy + 0.08, "$v$", color=C_VEL, fontsize=12)
        fdx, fdy = C[0] - x_in, C[1] - y_in
        fl = math.hypot(fdx, fdy) + 1e-9
        arrow(ax, x_in, y_in, x_in + 0.5 * fdx / fl, y_in + 0.5 * fdy / fl, color=C_FORCE, lw=2.0)
        ax.text(x_in + 0.55 * fdx / fl - 0.05, y_in + 0.55 * fdy / fl + (0.22 if fdy > 0 else -0.25), "$F=q vB$",
                color=C_FORCE, fontsize=10, ha="left")
        if shape == "circle":
            ax.set_xlim(ccx - cr - 0.6, ccx + cr + 0.6); ax.set_ylim(ccy - cr - 0.6, ccy + cr + 0.6)
            ax.set_aspect("equal", adjustable="box")
        else:
            ax.set_xlim(x0 - 0.6, x1 + 0.6); ax.set_ylim(y0 - 0.6, y1 + 1.4)
        _ = B
    elif field == "em":
        # 正交电磁场：E 沿 +y，B 沿 +z(out)（或 in）；qE 与 qvB 比较 → 速度选择器直线 or 摆线
        E_ = spec.get("E", 1.0e3); B_ = spec.get("B", 0.01)
        qf = abs(q); mf = m; vf = v
        # 3D 实际: B out (+z), v=+x → F_L 向下(-y)：F = q v B 向下；电场力 qE 指 +y
        sign = 1 if q > 0 else -1
        direction = spec.get("direction", "out")
        # 数值积分：a = (q/m)(E + v × B)
        dt = 1e-9 * max(1.0, 1e6 / vf)   # 自适应时间步
        nstep = int(spec.get("nstep", 6000)); substeps = 4
        x = np.zeros(nstep // substeps); y = np.zeros(nstep // substeps)
        vx = np.zeros(nstep // substeps); vy = np.zeros(nstep // substeps)
        px_, py_ = 0.0, 0.0; vx_, vy_ = vf, 0.0
        dt_sub = dt / substeps
        Bz = B_ if direction == "out" else -B_
        for i in range(len(x)):
            x[i] = px_; y[i] = py_; vx[i] = vx_; vy[i] = vy_
            for _ in range(substeps):
                ax_ = (qf * (0.0 + vy_ * Bz) * sign) / mf   # F_L = q v×B: (vy Bz, -vx Bz)*q
                ay_ = (qf * (E_ - vx_ * Bz) * sign) / mf
                vx_ += ax_ * dt_sub; vy_ += ay_ * dt_sub
                px_ += vx_ * dt_sub; py_ += vy_ * dt_sub
        # 限制显示范围：只看 dx ≤ 2*2π m 或路径最大
        R = mf * vf / (qf * B_)
        Lmax = spec.get("xlim", 2 * math.pi * R * 1.1)
        m_ok = (x <= Lmax) & (np.abs(y) <= 3.0 * R)
        # 画场：E 箭头向上；B 符号
        for i in range(1, len(x), max(1, len(x) // 200)):
            pass
        # 背景：E 箭头（向上）+ B 符号
        xs_ = np.linspace(0, Lmax, 5)
        ys_ = np.linspace(-2.5 * R, 2.5 * R, 5)
        for px in xs_:
            for py in ys_:
                ax.annotate("", xy=(px, py + 0.35 * R), xytext=(px, py), arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=1.0, alpha=0.55))
                _mag_symbol(ax, px + 0.5 * R, py - 0.5 * R, direction, s=0.04 * R * 4, ms=11)
        ax.plot([0], [0], "o", color=C_FORCE, ms=8, zorder=9)
        ax.annotate("", xy=(0.3 * R, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=C_VEL, lw=2.0))
        ax.text(0.32 * R, -0.12 * R, "$v$", color=C_VEL, fontsize=11)
        ax.plot(x[m_ok], y[m_ok], color=C_FORCE, lw=2.2)
        # 若 qE = qvB → 直线
        eq_zero = abs(E_ - vf * B_)
        concl = "qE = qvB → 直线（速度选择器）" if eq_zero < 1e-6 * max(1, E_) else "qE ≠ qvB → 摆线"
        ax.text(0.03, 0.95, f"$E={E_:g}$ V/m, $B={B_:g}$ T；$v={vf:g}$ m/s\n" + concl,
                transform=ax.transAxes, va="top", fontsize=9, color="#333",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ccc", alpha=0.9))
        ax.set_xlim(-0.2 * R, Lmax + 0.2 * R)
        ax.set_ylim(-3.0 * R, 3.0 * R)
        ax.set_xlabel("$x$ / m"); ax.set_ylabel("$y$ / m")
    else:
        # 电场中偏转（类比 projectile）
        ax.plot([0, 1.8], [0.6, 0.6], color=C_OBJ, lw=3.5); ax.plot([0, 1.8], [-0.6, -0.6], color=C_OBJ, lw=3.5)
        ax.text(1.9, 0.6, "+", fontsize=15, color=C_FORCE); ax.text(1.9, -0.6, "−", fontsize=15, color=C_VEL)
        for xx in np.linspace(0.15, 1.65, 5):
            ax.annotate("", xy=(xx, -0.55), xytext=(xx, 0.55), arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=1.0, alpha=0.6))
        ax.set_xlim(-0.5, 2.6); ax.set_ylim(-1.3, 1.3)
    clean_axes(ax)
    if title is None:
        if field == "mag":
            title = "带电粒子在匀强磁场中的运动（匀速圆周运动，洛伦兹力提供向心力）"
        elif field == "em":
            title = "带电粒子在正交电磁场中（E 向上、B " + ("向外⊙" if direction == "out" else "向里⊗") + "）"
        else:
            title = "带电粒子在匀强电场中的偏转"
    ax.set_title(title, fontsize=11)
    return save(fig, out, pdf=pdf)


def _mag_symbol(ax, px, py, direction, s=0.07, ms=9):
    """画磁场方向符号：out → ⊙；in → ⊗。"""
    ax.plot(px, py, "o", mfc="white", mec=C_MAG, ms=ms)
    if direction == "out":
        ax.plot(px, py, "o", color=C_MAG, ms=2.2)
    else:
        ax.plot([px - s, px + s], [py, py], color=C_MAG, lw=1.0)
        ax.plot([px, px], [py - s, py + s], color=C_MAG, lw=1.0)


# ----------------------------------------------------------------------------
# 7. 电磁感应过程图
# ----------------------------------------------------------------------------
def draw_induction(spec, out="induction.png", title=None, size=(9, 5.5), pdf=False):
    """电磁感应过程图。spec: {"kind":"rod|cross|loop",
        "L":0.5,"v":2,"B":0.5,"R":1, "direction":"out|in" }
      rod   : 导体棒在导轨上切割磁感线（U 形导轨 + 棒 v + B）
      cross : 导体棒匀速穿过有界磁场（进入→在磁场中→离开 三阶段）
      loop  : 条形磁铁/线圈磁通变化（简图）
    """
    kind = spec.get("kind", "rod")
    B = spec.get("B", 0.5); direction = spec.get("direction", "in")
    fig, ax = new_fig(*size)
    if kind == "rod":
        L = spec.get("L", 0.5); v = spec.get("v", 2); R = spec.get("R", 1)
        xr, xl = 0.4, 0.4
        # U 形导轨（水平）
        ax.plot([0, 3.2], [0.9, 0.9], color=C_OBJ, lw=2.0)
        ax.plot([0, 3.2], [0.1, 0.1], color=C_OBJ, lw=2.0)
        ax.plot([0, 0], [0.1, 0.9], color=C_OBJ, lw=2.0)
        # 电阻 R 在左臂
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((-0.08, 0.32), 0.16, 0.36, fc="white", ec="k", lw=1.5, zorder=4))
        ax.text(-0.35, 0.5, f"$R={R:g}$ Ω", ha="right", va="center", fontsize=10)
        # 导轨间距对应的有效长度 L
        ax.annotate("", xy=(3.35, 0.9), xytext=(3.35, 0.1), arrowprops=dict(arrowstyle="<->", color="#333", lw=1.0))
        ax.text(3.45, 0.5, f"$L={L:g}$ m", va="center", fontsize=10)
        # 导体棒
        ax.plot([1.6, 1.6], [0.1, 0.9], color=C_FORCE, lw=4.0, zorder=5)
        arrow(ax, 1.7, 0.5, 2.4, 0.5, color=C_VEL, lw=2.2)
        ax.text(2.1, 0.62, f"$v={v:g}$ m/s", color=C_VEL, fontsize=10)
        # 磁场符号（区域内）
        for i in range(7):
            for j in range(2):
                px = 0.25 + i * 0.45; py = 0.3 + j * 0.4
                if direction == "out":
                    ax.plot(px, py, "o", mfc="white", mec=C_MAG, ms=8); ax.plot(px, py, "o", color=C_MAG, ms=2)
                else:
                    ax.plot(px, py, "o", mfc="white", mec=C_MAG, ms=8)
                    ax.plot([px - 0.06, px + 0.06], [py, py], color=C_MAG, lw=0.9)
                    ax.plot([px, px], [py - 0.06, py + 0.06], color=C_MAG, lw=0.9)
        ax.text(2.6, 1.15, f"$B={B:g}$ T（" + ("向外 ⊙" if direction == "out" else "向里 ⊗") + "）", fontsize=10, color=C_MAG)
        ax.text(0.05, -0.45, "$E=BLv$，$I=\\dfrac{BLv}{R+r}$，$F$安$=BIL$（方向由右手定则 / 楞次定律判断）", fontsize=10)
        ax.set_xlim(-0.8, 3.9); ax.set_ylim(-0.7, 1.4)
    elif kind == "cross":
        v = spec.get("v", 2); B = spec.get("B", 0.5); L = spec.get("L", 0.5)
        # 有界磁场区域 x∈[1.5,3.5]，棒从 x=0 向右
        ax.axvspan(1.5, 3.5, ymin=0.12, ymax=0.88, color=C_MAG, alpha=0.10)
        ax.plot([1.5, 1.5], [0.1, 1.2], ls="--", color=C_MAG, lw=1.0)
        ax.plot([3.5, 3.5], [0.1, 1.2], ls="--", color=C_MAG, lw=1.0)
        ax.plot([0, 5.5], [1.1, 1.1], color=C_OBJ, lw=2.0)
        ax.plot([0, 5.5], [0.1, 0.1], color=C_OBJ, lw=2.0)
        # 三个阶段位置
        for xr, lab in ((0.9, "①进入磁场"), (2.5, "②在磁场中"), (4.1, "③离开磁场")):
            ax.plot([xr, xr], [0.1, 1.1], color=C_FORCE, lw=3.0)
            ax.text(xr, 1.25, lab, ha="center", fontsize=10)
        ax.text(2.5, -0.35, "阶段①：只有进入时磁通变化；阶段②：磁通不变（回路内无感应电流）→ 若棒很长则电流为 0；阶段③：出磁场再产生反向感应电流", fontsize=9)
        ax.set_xlim(-0.2, 5.8); ax.set_ylim(-0.7, 1.6)
    else:
        # loop: 磁铁插入线圈（简化）
        ax.plot([0, 0.8], [0.4, 0.4], color=C_FORCE, lw=2.0)
        ax.text(0.4, 0.55, "$v$ →", ha="center", fontsize=10, color=C_FORCE)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((0.7, 0.75), 0.35, 0.5, fc="#ffcc80", ec="k"))
        ax.add_patch(Rectangle((0.7, 0.25), 0.35, 0.5, fc="#90caf9", ec="k"))
        ax.text(0.875, 0.25, "N", ha="center", va="center", fontsize=9)
        ax.text(0.875, 0.75, "S", ha="center", va="center", fontsize=9)
        for k in range(4):
            ax.plot([1.6, 1.9, 1.9], [0.3 + k * 0.18, 0.3 + k * 0.18, 0.42 + k * 0.18], color="#555", lw=1.2)
        ax.text(1.5, 0.1, "线圈（检流计）", fontsize=9)
        ax.text(0.3, 0.05, "磁铁插入/拔出 → Φ 变化 → 感应电流（楞次定律）", fontsize=9)
        ax.set_xlim(-0.3, 3.2); ax.set_ylim(0.0, 1.6)
    clean_axes(ax)
    ax.set_title(title or "电磁感应过程图", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 8. 交变电流图像
# ----------------------------------------------------------------------------
def draw_ac(spec, out="ac.png", title=None, size=(10, 5), pdf=False):
    """交变电流图像。spec: {"Em":311,"f":50,"kind":"e|i","R":10,"t_max":0.04,"show_rms":true}
      e(t)=Em sin(ωt)，ω=2πf；有效值 E=Em/√2。
    """
    Em = spec.get("Em", 311); f = spec.get("f", 50); kind = spec.get("kind", "e")
    R = spec.get("R", 10)
    w = 2 * math.pi * f
    T = 1 / f
    tmax = spec.get("t_max", 2.2 * T)
    tt = np.linspace(0, tmax, 1000)
    yy = Em * np.sin(w * tt)
    fig, ax = new_fig(*size)
    ax.axhline(0, color="k", lw=0.9)
    ax.plot(tt, yy, color=C_VEL, lw=2.6)
    Erms = Em / math.sqrt(2)
    if spec.get("show_rms", True):
        ax.axhline(Em, ls=":", color="gray"); ax.axhline(-Em, ls=":", color="gray")
        ax.axhline(Erms, ls="--", color=C_FORCE, lw=1.0); ax.axhline(-Erms, ls="--", color=C_FORCE, lw=1.0)
        ax.text(tmax, Em, " $E_m$", va="bottom", fontsize=10)
        ax.text(tmax, Erms, " $E=\\dfrac{E_m}{\\sqrt{2}}$", va="bottom", fontsize=10, color=C_FORCE)
        ax.text(tmax, -Erms, "  $-E$", va="top", fontsize=10, color=C_FORCE)
    # period marker
    ax.annotate("", xy=(T, -Em * 0.75), xytext=(0, -Em * 0.75), arrowprops=dict(arrowstyle="<->", color=C_ACC, lw=1.2))
    ax.text(T / 2, -Em * 0.78, f"$T={T * 1000:g}$ ms（$f={f:g}$ Hz）", ha="center", va="top", fontsize=10, color=C_ACC)
    unit = "V" if kind == "e" else "A"
    ax.set_xlabel("$t$ / s"); ax.set_ylabel(("$e$" if kind == "e" else "$i$") + f" / {unit}")
    ax.set_xlim(0, tmax); ax.set_ylim(-Em * 1.45, Em * 1.45)
    extra = f"，$I_m={Em / R:.3g}$ A" if kind == "e" else ""
    ax.set_title(title or f"正弦式交变电流：$E_m={Em:g}$ V，$f={f:g}$ Hz，有效值 $E={Erms:g}$ V{extra}", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser(description="电磁学图形 CLI")
    sub = ap.add_subparsers(dest="kind", required=True)
    for k in ("field", "charge", "circuit", "iu", "magfield", "charged", "induction", "ac", "graph"):
        p = sub.add_parser(k)
        p.add_argument("json"); p.add_argument("--out", default=f"{k}.png"); p.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.json, encoding="utf-8"))
    if a.kind == "graph":
        draw_circuit_graph(spec, out=a.out, pdf=a.pdf)
    else:
        {"field": draw_field, "charge": draw_charge, "circuit": draw_circuit, "iu": draw_iu,
         "magfield": draw_magfield, "charged": draw_charged, "induction": draw_induction, "ac": draw_ac}[a.kind](spec, out=a.out, pdf=a.pdf)


if __name__ == "__main__":
    main()
