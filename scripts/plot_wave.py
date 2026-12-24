"""plot_wave.py — 振动与波动图形
  shm         简谐运动 x-t 图像（A, T, ω, 初相；标振幅/周期/关键点）
  wave        波形图 y-x（t 时刻的波形，标波长、波速方向、相位）
  compare     振动图像 vs 波形图 对照（同物体：左 x-t、右 y-x）
  interference 两波叠加/干涉示意图
CLI: python3 plot_wave.py <kind> <spec.json> --out x.png [--pdf]
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsp_style import (C_ACC, C_FORCE, C_GRAV, C_OBJ, C_VEL, clean_axes, new_fig, save)  # noqa: E402


def _pi_ticks(ax, lo, hi, n=8, axis="x"):
    """π 刻度。"""
    from matplotlib.ticker import MultipleLocator, FuncFormatter
    step = (hi - lo) / n
    ticks = np.arange(lo, hi + step / 2, step)
    labels = []
    for t in ticks:
        fr = t / np.pi
        if abs(fr) < 1e-6:
            labels.append("0")
        elif abs(fr - round(fr)) < 1e-6:
            labels.append(f"{int(round(fr))}π" if abs(round(fr)) != 1 else ("π" if fr > 0 else "-π"))
        else:
            labels.append(f"{fr:.2g}π")
    if axis == "x":
        ax.set_xticks(ticks); ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks); ax.set_yticklabels(labels)


def draw_shm(spec, out="shm.png", title=None, size=(9.5, 5.0), pdf=False):
    """简谐运动 x-t 图。spec: {"A":0.1,"T":2.0,"phi0":0,"x_unit":"m","t_max":6,"mark":"points"}
    x(t)=A sin(ωt+φ0), ω=2π/T。标：振幅、周期、平衡位置、t=0 位置、速度为零/最大点。
    """
    A = spec.get("A", 0.1); T = spec.get("T", 2.0); phi0 = spec.get("phi0", 0.0)
    w = 2 * math.pi / T
    tmax = spec.get("t_max", 3.2 * T)
    tt = np.linspace(0, tmax, 800)
    xx = A * np.sin(w * tt + phi0)
    fig, ax = new_fig(*size)
    ax.axhline(0, color="k", lw=0.9); ax.axvline(0, color="k", lw=0.9)
    ax.plot(tt, xx, color=C_VEL, lw=2.6)
    ax.axhline(A, ls=":", color="gray", lw=1.0); ax.axhline(-A, ls=":", color="gray", lw=1.0)
    ax.text(tmax, A, "  振幅 $A$", va="bottom", fontsize=10, color="gray")
    ax.text(tmax, -A, "  $-A$", va="top", fontsize=10, color="gray")
    # period arrows
    ax.annotate("", xy=(T, -A * 0.75), xytext=(0, -A * 0.75), arrowprops=dict(arrowstyle="<->", color=C_ACC, lw=1.4))
    ax.text(T / 2, -A * 0.8, f"周期 $T={T:g}$ s", ha="center", va="top", fontsize=10, color=C_ACC)
    # key points: max, zero, min in one period
    mark_pts = []
    for k in range(0, int(tmax / T) + 2):
        for frac, kind in ((0.25, "max"), (0.5, "zero"), (0.75, "min")):
            tm = T * (k + frac) - phi0 / w
            if 0 <= tm <= tmax:
                xm = A * math.sin(w * tm + phi0)
                mark_pts.append((tm, xm, kind))
    for tm, xm, kind in mark_pts:
        ax.plot([tm], [xm], "o", color=C_FORCE, ms=6, zorder=5)
    # annotate first occurrences
    shown = set()
    for tm, xm, kind in mark_pts:
        if kind not in shown:
            shown.add(kind)
            lab = {"max": f"$x=A$（$v=0$）", "zero": "平衡位置（$|v|$最大）", "min": "$x=-A$（$v=0$）"}[kind]
            ax.annotate(lab, xy=(tm, xm), textcoords="offset points", xytext=(10, 12 if kind != "min" else -26), fontsize=9, color=C_FORCE)
    ax.set_xlabel("$t$ / s"); ax.set_ylabel("$x$ / " + spec.get("x_unit", "m"))
    ax.set_xlim(0, tmax); ax.set_ylim(-A * 1.6, A * 1.6)
    ax.set_title(title or f"简谐运动图像 $x=A\\sin(\\omega t+\\varphi_0)$：$A={A:g}$ m，$T={T:g}$ s，$\\varphi_0={phi0:g}$ rad", fontsize=12)
    return save(fig, out, pdf=pdf)


def draw_wave(spec, out="wave.png", title=None, size=(9.5, 5.0), pdf=False):
    """波形图 y-x。spec: {"A":0.1,"lambda":0.8,"x_max":2.0,"phase":"right|left","t":0,"T":2.0}
    在给定时刻的波形 y(x)=A sin(2πx/λ + φ)（φ 由 t 决定），标波长 λ 与传播方向。
    """
    A = spec.get("A", 0.1); lam = spec.get("lambda", 0.8); xmax = spec.get("x_max", 2.4)
    direction = spec.get("phase", "right")
    phi = spec.get("phi", 0.0)
    k = 2 * math.pi / lam
    xx = np.linspace(0, xmax, 1000)
    yy = A * np.sin(k * xx + phi)
    fig, ax = new_fig(*size)
    ax.axhline(0, color="k", lw=0.9); ax.axvline(0, color="k", lw=0.9)
    ax.plot(xx, yy, color=C_VEL, lw=2.6)
    ax.axhline(A, ls=":", color="gray"); ax.axhline(-A, ls=":", color="gray")
    # wavelength bracket between two crests
    crests = []
    x0 = (math.pi / 2 - phi) / k % lam
    x0 = x0 if x0 >= 0 else x0 + lam
    if x0 > lam * 0.4: x0 -= lam
    c1, c2 = x0, x0 + lam
    if c2 <= xmax:
        ax.annotate("", xy=(c2, A * 1.15), xytext=(c1, A * 1.15), arrowprops=dict(arrowstyle="<->", color=C_ACC, lw=1.4))
        ax.text((c1 + c2) / 2, A * 1.2, f"波长 $\\lambda={lam:g}$ m", ha="center", va="bottom", fontsize=10, color=C_ACC)
    # propagation arrow
    ax.annotate("", xy=(xmax * 0.82, -A * 1.35), xytext=(xmax * 0.62, -A * 1.35),
                arrowprops=dict(arrowstyle="->", color=C_FORCE, lw=2.0))
    ax.text(xmax * 0.72, -A * 1.5, f"波的传播方向（{'向右' if direction == 'right' else '向左'}）",
            ha="center", fontsize=10, color=C_FORCE)
    # a marked point P and its velocity direction (rightward wave: up if slope<0)
    xp = lam * 0.75
    yp = A * math.sin(k * xp + phi)
    ax.plot([xp], [yp], "o", color=C_FORCE, ms=7, zorder=6)
    ax.annotate("$P$", xy=(xp, yp), textcoords="offset points", xytext=(8, 6), fontsize=12, color=C_FORCE)
    # 质点速度：波形向右平移时，v_y = -∂y/∂x·v；方向由斜率符号决定
    slope = math.cos(k * xp + phi)
    if abs(slope) > 0.15:                      # 在峰值处斜率为 0 → 速度为 0，不画箭头
        vy = -slope if direction == "right" else slope
        ax.annotate("", xy=(xp, yp + (0.5 * A) * (1 if vy > 0 else -1)), xytext=(xp, yp),
                    arrowprops=dict(arrowstyle="->", color=C_FORCE, lw=1.6))
        ax.text(xp + 0.03 * xmax, yp + (0.6 * A) * (1 if vy > 0 else -1), "$v_P$", color=C_FORCE, fontsize=10)
    else:
        ax.text(xp + 0.03 * xmax, yp - 0.3 * A, "$v_P=0$", color=C_FORCE, fontsize=10)
    ax.set_xlabel("$x$ / m"); ax.set_ylabel("$y$ / " + spec.get("y_unit", "m"))
    ax.set_xlim(0, xmax); ax.set_ylim(-A * 2.0, A * 1.7)
    ax.set_title(title or f"波形图（$t$ 时刻）：$\\lambda={lam:g}$ m，$A={A:g}$ m", fontsize=12)
    return save(fig, out, pdf=pdf)


def draw_compare(spec, out="compare.png", title=None, size=(11, 5), pdf=False):
    """振动图像与波形图对比：左为某质点 x-t（时间轴），右为某时刻 y-x（空间轴）。
    spec: {"A":0.1,"T":2.0,"lambda":0.8,"x0":0.2}
    """
    A = spec.get("A", 0.1); T = spec.get("T", 2.0); lam = spec.get("lambda", 0.8)
    w = 2 * math.pi / T; k = 2 * math.pi / lam
    fig, (a1, a2) = _subplots(1, 2, figsize=size)
    tt = np.linspace(0, 2 * T, 500)
    a1.plot(tt, A * np.sin(w * tt), color=C_VEL, lw=2.6)
    a1.axhline(0, color="k", lw=0.9)
    a1.annotate("", xy=(T, -A * 1.2), xytext=(0, -A * 1.2), arrowprops=dict(arrowstyle="<->", color=C_ACC, lw=1.2))
    a1.text(T / 2, -A * 1.3, f"$T={T:g}$ s", ha="center", va="top", fontsize=10, color=C_ACC)
    a1.set_xlabel("$t$ / s"); a1.set_ylabel("$y$ / m")
    a1.set_title("振动图像：同一质点的位移—时间", fontsize=11)
    a1.set_ylim(-A * 1.9, A * 1.7)
    xx = np.linspace(0, 2.5 * lam, 500)
    a2.plot(xx, A * np.sin(k * xx), color=C_VEL, lw=2.6)
    a2.axhline(0, color="k", lw=0.9)
    a2.annotate("", xy=(lam, -A * 1.2), xytext=(0, -A * 1.2), arrowprops=dict(arrowstyle="<->", color=C_ACC, lw=1.2))
    a2.text(lam / 2, -A * 1.3, f"$\\lambda={lam:g}$ m", ha="center", va="top", fontsize=10, color=C_ACC)
    a2.set_xlabel("$x$ / m"); a2.set_ylabel("$y$ / m")
    a2.set_title("波形图：某时刻沿传播方向的位移分布", fontsize=11)
    a2.set_ylim(-A * 1.9, A * 1.7)
    for a in (a1, a2):
        a.grid(True, alpha=0.3); a.axvline(0, color="k", lw=0.9)
    fig.suptitle(title or "振动图像 vs 波形图（横轴：时间 vs 空间）", fontsize=12)
    fig.tight_layout()
    return save(fig, out, pdf=pdf)


def draw_interference(spec, out="interference.png", title=None, size=(10.5, 6.2), pdf=False):
    """波的叠加 / 干涉。
    spec: {"kind":"superpose|double",
           "A1":1,"A2":1,"k1":2,"k2":2,"phi":0,  (superpose: 两列波叠加)
           "d":2,  "x_max":10}                   (double: 两波源间距，求干涉加强/减弱点)
    """
    kind = spec.get("kind", "superpose")
    fig, ax = new_fig(*size)
    if kind == "superpose":
        A1, A2 = spec.get("A1", 1.0), spec.get("A2", 1.0)
        k1, k2 = spec.get("k1", 2.0), spec.get("k2", 2.0)
        phi = spec.get("phi", 0.0)
        x = np.linspace(0, spec.get("x_max", 10), 800)
        y1 = A1 * np.sin(k1 * x); y2 = A2 * np.sin(k2 * x + phi); ys = y1 + y2
        ax.axhline(0, color="k", lw=0.9)
        ax.plot(x, y1 + 4, color=C_VEL, lw=1.8, label="$y_1$")
        ax.plot(x, y2 + 2, color=C_ACC, lw=1.8, label="$y_2$")
        ax.plot(x, ys, color=C_FORCE, lw=2.6, label="$y=y_1+y_2$（叠加原理）")
        ax.set_xlabel("$x$ / m"); ax.set_yticks([]); ax.set_ylim(ys.min() - 1.5, 6.2)
        ax.legend(loc="upper right", fontsize=9, ncol=3)
        ax.set_title(title or "波的叠加（两列波在同一介质中各自独立传播，位移矢量和）", fontsize=12)
    else:
        # 双波源干涉：真实波场 u = A1·sin(k r1)/√r1 + A2·sin(k r2)/√r2
        d = spec.get("d", 2.0); xmax = spec.get("x_max", 10); lam = spec.get("lambda", 1.0)
        k = 2 * math.pi / lam
        S1 = (-d / 2, 0.0); S2 = (d / 2, 0.0)
        X = np.linspace(-xmax * 0.45, xmax * 0.55, 420)
        Y = np.linspace(-xmax * 0.40, xmax * 0.40, 400)
        XX, YY = np.meshgrid(X, Y)
        r1 = np.sqrt((XX - S1[0]) ** 2 + (YY - S1[1]) ** 2) + 0.05
        r2 = np.sqrt((XX - S2[0]) ** 2 + (YY - S2[1]) ** 2) + 0.05
        u = np.sin(k * r1) / np.sqrt(r1) + np.sin(k * r2) / np.sqrt(r2)
        ax.imshow(u, extent=[X.min(), X.max(), Y.min(), Y.max()], origin="lower", cmap="RdBu",
                  vmin=-2.05, vmax=2.05, aspect="equal", alpha=0.85)
        # 波源位置
        for (px, py), nm in zip((S1, S2), ("$S_1$", "$S_2$")):
            ax.plot([px], [py], "o", color="k", ms=13, zorder=6, mfc="#ffd54f")
            ax.text(px, py - 0.55, nm, ha="center", fontsize=12, zorder=6)
        # 加强线（|d1-d2| = nλ）：双曲线
        for n in range(1, 8):
            a_ = n * lam / 2
            if a_ >= d / 2:
                break
            c = d / 2; b_ = math.sqrt(c * c - a_ * a_)
            tt = np.linspace(-2.2, 2.2, 200)
            xs = a_ * np.cosh(tt); ys_ = b_ * np.sinh(tt)
            ax.plot(xs, ys_, color="#d62728", lw=1.0, alpha=0.8)
            ax.plot(-xs, ys_, color="#d62728", lw=1.0, alpha=0.8)
        # 减弱线（(n+0.5)λ）
        for n in range(0, 8):
            a_ = (n + 0.5) * lam / 2
            if a_ >= d / 2:
                break
            c = d / 2; b_ = math.sqrt(c * c - a_ * a_)
            tt = np.linspace(-2.2, 2.2, 200)
            xs = a_ * np.cosh(tt); ys_ = b_ * np.sinh(tt)
            ax.plot(xs, ys_, color="#555555", lw=0.7, ls="--", alpha=0.7)
            ax.plot(-xs, ys_, color="#555555", lw=0.7, ls="--", alpha=0.7)
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xlim(X.min(), X.max()); ax.set_ylim(Y.min(), Y.max())
        ax.set_xlabel("$x$ / m"); ax.set_ylabel("$y$ / m")
        ax.set_title(title or f"双波源干涉（$d={d:g}$ m，$\\lambda={lam:g}$ m；红实线=加强，灰虚线=减弱）", fontsize=11)
        ax.grid(False)
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color="#d62728", lw=1.4, label=r"加强区 $\Delta r=n\lambda$"),
                           Line2D([], [], color="#555", lw=1.0, ls="--", label=r"减弱区 $\Delta r=(n+\frac{1}{2})\lambda$")],
                  fontsize=8, loc="upper right", framealpha=0.9)
    return save(fig, out, pdf=pdf)


def _subplots(nr, nc, figsize=(11, 5)):
    import matplotlib.pyplot as plt
    return plt.subplots(nr, nc, figsize=figsize)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="振动与波动图形 CLI")
    sub = ap.add_subparsers(dest="kind", required=True)
    for k in ("shm", "wave", "compare", "interference"):
        p = sub.add_parser(k)
        p.add_argument("json"); p.add_argument("--out", default=f"{k}.png"); p.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.json, encoding="utf-8"))
    {"shm": draw_shm, "wave": draw_wave, "compare": draw_compare, "interference": draw_interference}[a.kind](spec, out=a.out, pdf=a.pdf)


if __name__ == "__main__":
    main()
