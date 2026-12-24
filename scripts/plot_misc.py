"""plot_misc.py — 其他物理图形
  gas        气体状态变化图像（p-V / V-T / p-T 与循环过程）
  optics     光路及成像示意图（折射/反射/透镜成像/全反射）
  apparatus  实验装置示意图（打点计时器/斜面小车/摆/电路实验等常见）
  datacurve  实验数据曲线（散点+拟合+斜率含义，如 a-F、T²-L）
  process    综合物理过程图（分阶段受力-运动示意）
CLI: python3 plot_misc.py <kind> <spec.json> --out x.png [--pdf]
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsp_style import (C_ACC, C_ELEC, C_FORCE, C_FRIC, C_GRAV, C_NORM, C_OBJ, C_VEL, arrow,
                       clean_axes, new_fig, save)  # noqa: E402


# ----------------------------------------------------------------------------
# 1. 气体状态变化图像
# ----------------------------------------------------------------------------
def draw_gas(spec, out="gas.png", title=None, size=(8, 6.2), pdf=False):
    """气体状态变化图像。spec:
       {"coords":"pV|VT|pT", "cycle":[[p1,V1],[p2,V2],...], "labels":["A","B",...],
        "arrows":true}
       坐标：pV (p-V 图)、VT (V-T 图)、pT (p-T 图)；cycle 为状态点序列（直线段连接）。
       自动在每段中点画过程箭头（方向按序列）。
    """
    coords = spec.get("coords", "pV")
    cyc = spec.get("cycle", [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]])
    labels = spec.get("labels", [chr(65 + i) for i in range(len(cyc))])
    fig, ax = new_fig(*size)
    xs = [p[0] for p in cyc]; ys = [p[1] for p in cyc]
    for i in range(len(cyc) - 1):
        (x0, y0), (x1, y1) = cyc[i], cyc[i + 1]
        ax.plot([x0, x1], [y0, y1], color=C_VEL, lw=2.4)
        if spec.get("arrows", True):
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy) or 1
            ax.annotate("", xy=(mx + 0.12 * dx, my + 0.12 * dy), xytext=(mx - 0.12 * dx, my - 0.12 * dy),
                        arrowprops=dict(arrowstyle="-|>", color=C_VEL, lw=1.6))
    for i, (x, y) in enumerate(cyc[:-1]):
        ax.plot([x], [y], "o", color=C_FORCE, ms=7, zorder=6)
        ax.annotate(labels[i] if i < len(labels) else "", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=12, color=C_FORCE)
    ax.set_xlabel({"pV": "$V$", "VT": "$V$", "pT": "$p$"}[coords] + " / 对应单位")
    ax.set_ylabel({"pV": "$p$", "VT": "$T$", "pT": "$T$"}[coords])
    ax.set_title(title or f"气体状态变化图（{coords} 图）", fontsize=11)
    ax.grid(True, alpha=0.3)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 2. 光路及成像示意
# ----------------------------------------------------------------------------
def draw_optics(spec, out="optics.png", title=None, size=(9, 6), pdf=False):
    """光路及成像示意图。spec:
       {"kind":"refract|mirror|lens|prism|total",
        "n1":1.0, "n2":1.5, "theta":45,     # refract: 入射角（度）
        "f":2.0, "u":3.0, "h":1.0,          # lens/mirror: 焦距、物距、物高（u>0 物在镜/透镜左侧）
        "convex":true }                      # lens: 凸透镜/凹透镜
    """
    kind = spec.get("kind", "lens")
    fig, ax = new_fig(*size)
    if kind == "refract":
        n1, n2 = spec.get("n1", 1.0), spec.get("n2", 1.5)
        th1 = math.radians(spec.get("theta", 45))
        th2 = math.asin(n1 * math.sin(th1) / n2)
        ax.axhline(0, color="k", lw=1.2); ax.plot([0, 0], [-1, 1], ls=":", color="gray")
        ax.text(1.5, -0.15, f"介质1 $n_1={n1:g}$", fontsize=10)
        ax.text(1.5, 0.12, f"介质2 $n_2={n2:g}$", fontsize=10)
        # normal (dashed)
        ax.plot([0, 0], [-1.5, 1.5], ls="--", color="#888", lw=1.0)
        # incident ray from top-left to origin
        ax.plot([-1.2 * math.sin(th1), 0], [1.2 * math.cos(th1), 0], color=C_FORCE, lw=2.2)
        ax.plot([0, 1.2 * math.sin(th2)], [0, -1.2 * math.cos(th2)], color=C_VEL, lw=2.2)
        # reflected ray
        ax.plot([0, 1.2 * math.sin(th1)], [0, 1.2 * math.cos(th1)], ls=":", color="#aaa", lw=1.0)
        ax.text(-0.9, 0.9, f"入射角 $\\theta_1={spec.get('theta', 45):g}^\\circ$", color=C_FORCE, fontsize=10)
        ax.text(0.5, -0.45, f"折射角 $\\theta_2={math.degrees(th2):.1f}^\\circ$", color=C_VEL, fontsize=10)
        txt = "折射定律：$n_1\\sin\\theta_1=n_2\\sin\\theta_2$"
        ax.text(-1.4, -1.4, txt, fontsize=10)
        ax.set_xlim(-1.6, 2.4); ax.set_ylim(-1.6, 1.6)
    elif kind == "mirror":
        # 球面镜成像：凹面镜 convex=True (f>0)，凸面镜 convex=False (f<0)，主轴 x 轴，镜顶点在原点。
        # 物在镜前左侧 x=-u 处，高 h；实像在镜前 x=-v（v>0），虚像在镜后 x=|v|。
        f = spec.get("f", 2.0); u = spec.get("u", 3.0); h = spec.get("h", 1.0)
        convex = spec.get("convex", True)
        if not convex:
            f = -abs(f)
        R_m = 2 * abs(f)
        # 镜面弧：凹面镜 → 弧向右凹（开口向左），极点在 x=0
        th_m = np.linspace(-1.15, 1.15, 200)
        if convex:
            mx = R_m * (1 - np.cos(th_m))           # >=0，向 +x 偏
        else:
            mx = -R_m * (1 - np.cos(th_m))
        my = R_m * np.sin(th_m) * 0.55
        ax.plot(mx, my, color=C_OBJ, lw=2.4)
        ax.axhline(0, color="k", lw=1.0)
        ax.axvline(0, ls=":", color="#999", lw=0.8)
        # 焦点 F（凹：主轴 x=−|f|；凸：虚焦点 x=+|f|）
        Fx = -abs(f) if convex else abs(f)
        ax.plot([Fx], [0], "o", color=C_FORCE, ms=6) if convex else ax.plot([Fx], [0], "o", color=C_FORCE, ms=5, mfc="white")
        ax.text(Fx - 0.08 if convex else Fx + 0.08, -0.22, "$F$", color=C_FORCE, fontsize=11, ha="center")
        # 物
        ax.annotate("", xy=(-u, h), xytext=(-u, 0), arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=2.0))
        ax.text(-u - 0.1, h, "物", fontsize=10, ha="right")

        # 球面镜公式：1/u + 1/v = 1/f （u>0）；v>0 → 实像（镜前），v<0 → 虚像（镜后）
        inv_v = 1.0 / f - 1.0 / u
        v = 1.0 / inv_v if abs(inv_v) > 1e-9 else float("inf")
        m = -(v / u) if v != float("inf") else 0.0
        hi = h * m
        if convex:
            # 实像在镜前 x = -v（v>0），虚像在镜后 x = |v| = -v（v<0）
            x_img = -v
        else:
            x_img = -v if v > 0 else -v   # 凸面镜 v<0 → x = |v| > 0（镜后虚像）

        # 三条特殊光线（示意）：
        # ① 平行主轴入射 → 反射过 F（凹）/ 反射光反向延长过 F（凸）
        ax.plot([-u, 0], [h, h], color=C_VEL, lw=1.1)
        if convex:
            # 光纤从 (0,h) 向 F(-|f|,0) 方向：反射光过 F
            t_ = (-abs(f) - 0) / (0 - 0) if False else None
            ax.plot([0, -abs(f) * 2 - 0], [h, h - h * (2 * abs(f)) / abs(f) * 0], color=C_VEL, lw=0) if False else None
            # 反射线：过 (0,h) 和 F(−|f|,0)，延长到像点方向
            k1 = (0 - h) / (Fx - 0) if Fx != 0 else 0
            x_end = x_img if v > 0 else -u - 0.5
            ax.plot([0, x_end], [h, h + k1 * (x_end - 0)], color=C_VEL, lw=1.1)
            ax.plot([x_end, Fx], [h + k1 * (x_end), 0], color=C_VEL, lw=0) if False else None
        else:
            # 凸面镜：反射光反向延长过 F(+|f|)
            k1 = (0 - h) / (Fx - 0)
            ax.plot([0, -u - 0.5], [h, h + k1 * (-u - 0.5 - 0)], color=C_VEL, lw=1.1)
            ax.plot([0, Fx], [h, 0], color=C_VEL, lw=0.8, ls=":")
        # ② 过焦点 F 入射 → 反射平行主轴
        if abs(u - abs(f)) > 1e-9:
            k2 = (0 - h) / (Fx - (-u))
            y_at0 = h + k2 * (0 - (-u))
            if abs(y_at0) < 1.8 and convex:
                ax.plot([-u, 0], [h, y_at0], color=C_FORCE, lw=1.0, ls="-.")
                ax.plot([0, x_img], [y_at0, y_at0], color=C_FORCE, lw=1.0, ls="-.")
        # ③ 过曲率中心 C（凹：x=-2f；凸：x=+2|f|）入射 → 沿原路返回
        Cx = -2 * abs(f) if convex else 2 * abs(f)
        if abs(u - abs(Cx)) > 1e-9 and convex:
            k3 = (0 - h) / (Cx - (-u))
            x3end = x_img if (abs(v) < 30 and v > 0) else Cx
            ax.plot([-u, x3end], [h, h + k3 * (x3end - (-u))], color=C_ACC, lw=1.0)
        # 像
        if abs(v) < 30 and abs(hi) < 12:
            ax.annotate("", xy=(x_img, hi), xytext=(x_img, 0), arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=2.0, ls="--"))
            ax.text(x_img, hi, "像", fontsize=10, color=C_ELEC)
            ax.text(-u, -2.05, f"$u={u:g}$，$v={v:.2f}$，$f={f:g}$；放大率 $m={m:.2f}$；" + ("实像（倒立）" if v > 0 else "虚像（正立）"), fontsize=10)
        else:
            ax.text(-u, -2.05, f"$u={u:g}$，$v$ 趋于无穷（物在焦点）", fontsize=10)
        ax.set_xlim(min(-u - 1.2, x_img - 1 if np.isfinite(x_img) else -u - 1), 1.5 if convex else 2.0)
        ax.set_ylim(-2.3, h + 1.3)
    elif kind == "lens":
        f = spec.get("f", 2.0); u = spec.get("u", 3.0); h = spec.get("h", 1.0)
        convex = spec.get("convex", True)
        f = f if convex else -abs(f)        # 凹透镜 f<0
        ax.axhline(0, color="k", lw=1.0)
        # 透镜（双凸/双凹）
        yy = np.linspace(-1.6, 1.6, 100)
        bulge = 0.18
        if convex:
            ax.plot(bulge * (1 - (yy / 1.6) ** 2), yy, color=C_OBJ, lw=2.4)
            ax.plot(-bulge * (1 - (yy / 1.6) ** 2), yy, color=C_OBJ, lw=2.4)
        else:
            ax.plot(bulge * (1 - (yy / 1.6) ** 2) - 0.25, yy, color=C_OBJ, lw=2.4)
            ax.plot(-bulge * (1 - (yy / 1.6) ** 2) + 0.25, yy, color=C_OBJ, lw=2.4)
        ax.axvline(0, ls=":", color="#888")
        # 焦点与二倍焦距（凸透镜左右对称；凹透镜虚焦点）
        for xx, lab in ((-abs(f), "$F$"), (abs(f), "$F'$")):
            if convex:
                ax.plot([xx], [0], "o", color=C_FORCE, ms=6)
                ax.text(xx - 0.1 if xx < 0 else xx + 0.1, -0.28, lab, color=C_FORCE, fontsize=11, ha="center")
            else:
                ax.plot([xx], [0], "o", color=C_FORCE, ms=5, mfc="white")
                ax.text(xx - 0.1 if xx < 0 else xx + 0.1, -0.28, lab, color=C_FORCE, fontsize=11, ha="center")
        if convex:
            ax.plot([-2 * abs(f)], [0], "o", color=C_FORCE, ms=4)
            ax.plot([2 * abs(f)], [0], "o", color=C_FORCE, ms=4)
            ax.text(2 * abs(f) + 0.05, 0.12, "$2F'$", fontsize=9)

        # 物（物高 h，底在光轴、顶在 (-u, h)）；物在透镜左侧 u>0
        x_top = (-u, h); x_bot = (-u, 0.0)
        ax.annotate("", xy=x_top, xytext=x_bot, arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=2.0))
        ax.text(-u - 0.12, h + 0.05, "物", fontsize=10, ha="right")

        # 成像公式：1/v - 1/u' = 1/f，u' = -u（物距 u 为正，物在左）→ 1/v = 1/f + 1/u  (凸)/ 1/f - 1/u（凹 f<0）
        inv_v = 1.0 / f + 1.0 / u          # 由 1/u + 1/v = 1/f → 1/v = 1/f − 1/u
        # 注意符号约定：1/u + 1/v = 1/f，u>0（物在透镜左侧），v>0 实像（右侧），v<0 虚像
        inv_v = 1.0 / f - 1.0 / u
        try:
            v = 1.0 / inv_v if abs(inv_v) > 1e-9 else 1e9
        except Exception:
            v = float("inf")
        m = -(v / u) if v != float("inf") else 0.0     # 放大率（负 = 倒立）
        hi = h * m

        # ---- 三条特殊光线 ----
        # (1) 平行光轴入射 → 经透镜后过 F'（凸）或反向延长过 F'（凹）
        ax.plot([-u, 0], [h, h], color=C_VEL, lw=1.1)
        if convex:
            # 从 (0,h) 出发穿过 F'(f,0) 的直线：斜率 = -h/f
            k1 = -h / f
            ax.plot([0, f], [h, 0], color=C_VEL, lw=1.1)
            if v != float("inf"):
                ax.plot([f, v], [0, hi], color=C_VEL, lw=1.1) if abs(v) < 30 else None
        else:
            # 凹透镜：出射光线的反向延长线过 F'(−|f|? 虚焦点在物侧)：过 (−f? ) 用 (0,h) 到 F(=−|f|) 
            Fv = -abs(f)   # 虚焦点在左侧
            k1 = h / (0 - Fv)      # 从 (0,h) 向 F' 方向 (向左) 延长 → 出射光向右发散，反向延长过 F'
            # 出射光线：斜率 = h/Fv ？ 光线反向延长过 Fv（左侧虚焦点）
            slope = (0 - h) / (Fv - 0)   # 连线 (0,h)-Fv 的斜率
            ax.plot([0, 0 + 1.2 * (f if f > 0 else abs(f)) * 2], [h, h + slope * 1.2 * abs(f) * 2], color=C_VEL, lw=1.1)
            ax.plot([Fv, 0], [0, h], color=C_VEL, lw=0.8, ls=":")
        # (2) 过光心 → 不改变方向
        ax.plot([-u, v if abs(v) < 30 else 2 * abs(f)], [h, h * (v / u) if abs(v) < 30 else h * 2 * abs(f) / u], color=C_ACC, lw=1.1) if abs(v) < 30 else ax.plot([-u, 2 * abs(f)], [h, h * (2 * abs(f)) / u + 0 * 0], color=C_ACC, lw=1.1) if False else None
        # 用直线过 (0,0) 精确画：从 (-u,h) 向 (0,0) 延长
        kc = (0 - h) / (0 - (-u))
        x_end = v if abs(v) < 30 else 3 * abs(f)
        if convex:
            ax.plot([-u, x_end], [h, h + kc * (x_end + u)], color=C_ACC, lw=1.1)
        else:
            ax.plot([-u, 1.5 * abs(f)], [h, h + kc * (1.5 * abs(f) + u)], color=C_ACC, lw=1.1)
        # (3) 过焦点入射 → 出射平行光轴（凸）/ 反方向过对面焦点（凹）
        if convex:
            # 入射光从 (-u,h) 过 F(-f,0) → 到透镜点 (0, y0)，y0 = h + (0-(-u))*(0-h)/((-f)-(-u))
            if abs(u - f) > 1e-9:
                k3 = (0 - h) / ((-f) - (-u))
                y_inc_at_lens = h + k3 * (0 - (-u))
                if abs(y_inc_at_lens) < 1.6:
                    ax.plot([-u, 0], [h, y_inc_at_lens], color=C_FORCE, lw=1.0, ls="-.")
                    ax.plot([0, x_end], [y_inc_at_lens, y_inc_at_lens], color=C_FORCE, lw=1.0, ls="-.")
        # ---- 像 ----
        if abs(v) < 30 and abs(hi) < 12:
            ax.annotate("", xy=(v, hi), xytext=(v, 0), arrowprops=dict(arrowstyle="-|>", color=C_ELEC, lw=2.0, ls="--"))
            ax.text(v + 0.08, hi, "像", fontsize=10, color=C_ELEC)
            kind_txt = "实像（倒立）" if v > 0 else "虚像（正立）"
            ax.text(-u, -2.05, f"$u={u:g}$，$v={v:.2f}$，$f={f:g}$；放大率 $m={m:.2f}$；{kind_txt}", fontsize=10)
            ax.set_xlim(min(-u - 1, -1.5 * abs(f)), max(abs(v) + 1 if v > 0 else 2 * abs(f), 1.5 * abs(f)))
        else:
            ax.set_xlim(-u - 1, 2.5 * abs(f))
        # 图例
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color=C_VEL, label="①平行光轴→过$F'$"),
                           Line2D([], [], color=C_ACC, label="②过光心→方向不变"),
                           Line2D([], [], color=C_FORCE, ls="-.", label="③过$F$→平行光轴")],
                  fontsize=8, loc="upper right")
        ax.set_ylim(-2.2, h + 1.5)
    elif kind == "total":
        # 全反射：光从光密到光疏
        ax.axhline(0, color="k", lw=1.2)
        ax.plot([0, 0], [-1.5, 1.5], ls="--", color="#888")
        ax.text(1.2, 0.1, "光疏 $n_2$", fontsize=10); ax.text(1.2, -0.25, "光密 $n_1$", fontsize=10)
        ax.plot([0, 1.2 * math.sin(math.radians(60))], [0, 1.2 * math.cos(math.radians(60))], color=C_FORCE, lw=2.0)
        ax.plot([-1.0 * math.sin(math.radians(60)), 0], [1.0 * math.cos(math.radians(60)), 0], color=C_FORCE, lw=2.0)
        ax.text(-0.9, 0.5, "入射角 > 临界角 → 全反射", fontsize=10, color=C_FORCE)
        ax.set_xlim(-1.3, 2.3); ax.set_ylim(-0.5, 1.5)
    clean_axes(ax)
    ax.set_title(title or "光路及成像示意图", fontsize=11)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 3. 实验装置示意图
# ----------------------------------------------------------------------------
def draw_apparatus(spec, out="apparatus.png", title=None, size=(9.5, 5.5), pdf=False):
    """实验装置示意图。spec: {"kind":"ticker|incline_cart|pendulum|circuit_exp|freefall"}
    """
    kind = spec.get("kind", "ticker")
    fig, ax = new_fig(*size)
    if kind == "ticker":
        # 打点计时器 + 纸带 + 小车
        ax.plot([0, 8], [0, 0], color=C_OBJ, lw=2.0)
        for k in np.linspace(0, 8, 20):
            ax.plot([k, k - 0.08], [0, -0.1], color="#888", lw=0.8)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((0.6, 0.45), 1.2, 0.6, fc="#cfd8dc", ec="k", lw=1.5))
        ax.text(1.2, 0.75, "打点计时器", ha="center", va="center", fontsize=9)
        ax.plot([1.8, 4.6], [0.75, 0.55], color="k", lw=1.0)   # 纸带
        for k in np.linspace(1.9, 4.5, 12):
            ax.plot([k], [0.75 - (k - 1.8) * 0.071], "o", color=C_FORCE, ms=2.5)
        ax.add_patch(Rectangle((4.8, 0.0), 1.0, 0.6, fc="#cfd8dc", ec="k", lw=1.5))
        ax.text(5.3, 0.3, "小车", ha="center", va="center", fontsize=9)
        ax.plot([4.8, 1.9], [0.3, 0.45], color="k", lw=0.8, ls=":")
        ax.plot([5.8, 6.2], [0.3, 0.3], color=C_FORCE, lw=1.5)
        ax.text(6.3, 0.38, "$F$", color=C_FORCE, fontsize=11)
        ax.set_title(title or "实验装置：打点计时器 + 小车（研究匀变速直线运动）", fontsize=10)
        ax.set_xlim(0, 8.5); ax.set_ylim(-0.4, 1.4)
    elif kind == "incline_cart":
        from hsp_style import incl_plane
        incl_plane(ax, 0.6, 0.4, 6.5, 20)
        ax.add_patch(__import__("matplotlib").patches.Rectangle((3.0, 1.3), 0.9, 0.45, fc="#cfd8dc", ec="k", lw=1.5))
        ax.text(3.45, 1.52, "小车", ha="center", va="center", fontsize=9)
        ax.set_title(title or "斜面小车实验（测加速度/验证牛顿第二定律）", fontsize=10)
        ax.set_xlim(0.2, 8.2); ax.set_ylim(0.0, 3.6)
    elif kind == "pendulum":
        L = 2.0
        ax.plot([0, 3], [2.6, 2.6], color=C_OBJ, lw=2.0)
        ax.plot([1.5, 1.5], [2.6, 0.6], color="k", lw=1.2)
        ax.plot([1.5], [0.6], "o", color=C_FORCE, ms=12)
        ax.plot([1.5, 1.15], [2.6, 0.75], ls=":", color="gray")
        ax.text(1.8, 1.5, "$L$", fontsize=12)
        ax.annotate("", xy=(1.62, 2.45), xytext=(1.75, 2.45), arrowprops=dict(arrowstyle="<->", color="#333"))
        ax.text(1.9, 2.4, "$\\theta$", fontsize=11)
        ax.text(23.0 / 15, -0.2, "单摆：$T=2\\pi\\sqrt{L/g}$", ha="center", fontsize=10)
        ax.set_xlim(0.4, 3.0); ax.set_ylim(-0.4, 3.0)
    else:
        # 电路实验（伏安法测电阻）
        ax.plot([0, 4], [1.5, 1.5], color="k", lw=1.5); ax.plot([0, 4], [0.0, 0.0], color="k", lw=1.5)
        ax.plot([0, 0], [0, 1.5]); ax.plot([4, 4], [0, 1.5])
        ax.plot([0.9], [0.75], "o", color=C_OBJ, ms=10)  # 电源位置
        ax.text(0.9, 0.2, "电源", ha="center", fontsize=9)
        ax.plot([2.0, 2.6], [1.5, 1.5], color="white"); ax.plot([2.0, 2.6], [1.5, 1.5], color="k", lw=1.5)
        ax.plot([2.1, 2.5], [1.2, 1.2], color="k", lw=1.5); ax.plot([2.1, 2.5], [1.2, 1.2], color="white")
        ax.text(2.3, 1.0, "待测电阻 $R_x$", ha="center", fontsize=9)
        ax.text(2.3, 2.0, "伏安法测电阻：$R=U/I$", ha="center", fontsize=10)
        ax.set_xlim(-0.3, 4.4); ax.set_ylim(-0.3, 2.3)
    clean_axes(ax)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 4. 实验数据曲线（散点 + 线性拟合 + 斜率含义）
# ----------------------------------------------------------------------------
def draw_datacurve(spec, out="datacurve.png", title=None, size=(8.5, 5.8), pdf=False):
    """实验数据曲线。spec:
       {"x":[..],"y":[..], "xlabel":"F / N","ylabel":"a / (m·s⁻²)", "fit":true,
        "fit_through_zero":true, "slope_meaning":"$k=1/m$"}
      最小二乘拟合 + 标注斜率/截距 + R²。
    """
    x = np.asarray(spec.get("x", [1, 2, 3, 4, 5]), dtype=float)
    y = np.asarray(spec.get("y", [0.5, 1.1, 1.4, 2.1, 2.5]), dtype=float)
    fig, ax = new_fig(*size)
    ax.plot(x, y, "o", color=C_FORCE, ms=8, zorder=5, label="实验数据")
    if spec.get("fit", True):
        if spec.get("fit_through_zero", False):
            k = float(np.sum(x * y) / np.sum(x * x))
            b = 0.0
        else:
            k, b = np.polyfit(x, y, 1)
        xs = np.linspace(min(x) * 0.95, max(x) * 1.05, 100)
        yhat = k * xs + b
        ax.plot(xs, yhat, color=C_VEL, lw=2.2, label=f"拟合直线 $y={k:.4g}x{'+' if b >= 0 else '-'}{abs(b):.4g}$")
        pred = k * x + b
        ss_res = float(np.sum((y - pred) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-12
        r2 = 1 - ss_res / ss_tot
        ax.text(0.02, 0.95, f"斜率 $k={k:.4g}$\\n截距 $b={b:.4g}$\\n$R^2={r2:.4f}$", transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
        if spec.get("slope_meaning"):
            ax.text(0.02, 0.55, spec["slope_meaning"], transform=ax.transAxes, fontsize=10, color="#555")
    ax.set_xlabel(spec.get("xlabel", "$x$"))
    ax.set_ylabel(spec.get("ylabel", "$y$"))
    ax.set_title(title or "实验数据曲线（散点 + 线性拟合）", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 5. 综合物理过程图
# ----------------------------------------------------------------------------
def draw_process(spec, out="process.png", title=None, size=(11, 4.2), pdf=False):
    """综合物理过程图：沿时间轴分阶段画（每阶段给出受力/运动特征）。
    spec: {"stages":[{"name":"释放","t0":0,"t1":1,"v0":0,"a":5,"desc":"F推, a=F/m"} ...]}
      每段画一栏：标题 + 关键量 + 运动性质。
    """
    stages = spec.get("stages", [])
    n = max(len(stages), 1)
    fig, axes = __import__("matplotlib.pyplot", fromlist=["plt"]).subplots(1, n, figsize=size)
    if n == 1:
        axes = [axes]
    for i, (ax, s) in enumerate(zip(axes, stages)):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axhline(0.15, color="k", lw=2)   # 地面
        # 画一个势能/位置示意：简单画物体在水平面上的位置
        ax.plot([0.5], [0.15], "s", color=C_FORCE, ms=14)
        ax.annotate("", xy=(0.85, 0.15), xytext=(0.55, 0.15), arrowprops=dict(arrowstyle="-|>", color=C_VEL, lw=2))
        ax.text(0.07, 0.9, s.get("name", f"阶段{i+1}"), fontsize=12, fontweight="bold")
        ax.text(0.07, 0.75, f"$t$: {s.get('t0', 0):g}→{s.get('t1', 0):g} s", fontsize=10)
        ax.text(0.07, 0.6, f"$v_0={s.get('v0', 0):g}$, $a={s.get('a', 0):g}$", fontsize=10)
        ax.text(0.07, 0.45, s.get("desc", ""), fontsize=9.5, wrap=True)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
    fig.suptitle(title or "综合物理过程图（分阶段）", fontsize=12)
    fig.tight_layout()
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# 6. 原子物理：能级跃迁图 / 光电效应图
# ----------------------------------------------------------------------------
def draw_atom(spec, out="atom.png", title=None, size=(9, 5.8), pdf=False):
    """原子物理图。spec: {"kind":"levels|photoelectric",
      levels:  {"n_max":4, "E1":-13.6}       → 氢原子能级图 + 允许跃迁箭头
      photoelectric: {"W0":2.0}                → 光电效应 Ek-ν 图（W0 单位 eV）
    }
    """
    kind = spec.get("kind", "levels")
    fig, ax = new_fig(*size)
    if kind == "levels":
        n_max = int(spec.get("n_max", 4)); E1 = spec.get("E1", -13.6)
        for n in range(1, n_max + 1):
            En = E1 / n ** 2
            ax.hlines(En, 0, 1.6, color=["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf"][n % len(["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf"])], lw=2.0)
            ax.text(1.62, En, f"$n={n}$, {En:.2f} eV", va="center", fontsize=9)
        ax.axhline(0, color="k", lw=0.9)
        ax.text(1.62, 0.3, "$n=\\infty$ (0 eV)", fontsize=9)
        # 跃迁箭头（从高能级到低能级）
        for n in range(2, n_max + 1):
            for m in range(1, n):
                En, Em = E1 / n ** 2, E1 / m ** 2
                x0 = 0.25 + 0.16 * ((n + m) % 3)
                ax.annotate("", xy=(x0, Em), xytext=(x0, En),
                            arrowprops=dict(arrowstyle="-|>", color=C_FORCE, lw=1.1, alpha=0.8))
                ax.text(x0 + 0.03, (En + Em) / 2, f"$\\Delta E={En - Em:.2f}$", fontsize=7, alpha=0.8)
        ax.set_xlim(0, 2.45); ax.set_ylim(E1 * 1.1, 1.2)
        ax.set_yticks([])
        ax.set_xlabel("能级 (eV)"); ax.set_title(title or "氢原子能级图与跃迁", fontsize=11)
    else:
        # 光电效应：Ek–ν 图 (或 I–U)
        W0 = spec.get("W0", 2.0)   # 逸出功 (eV)
        h = 4.135667e-15; c = 3e8
        nu0 = W0 / h  # 截止频率 (Hz) = W0/h
        nu = np.linspace(nu0 * 0.5, nu0 * 2.2, 400)
        Ek = h * nu - W0
        ax.plot(nu / 1e15, np.where(Ek > 0, Ek, np.nan), color=C_FORCE, lw=2.6)
        ax.axvline(nu0 / 1e15, ls="--", color="#555")
        ax.text(nu0 / 1e15, 0.1, f" 截止频率 $\\nu_0=W_0/h={nu0/1e15:.3f}\\times10^{{15}}$ Hz", fontsize=9)
        ax.axhline(0, color="k", lw=0.8)
        ax.text(0.02, 0.9, f"$E_k=h\\nu-W_0$，$W_0={W0}$ eV\n斜率 = h（普朗克常量）", transform=ax.transAxes, fontsize=10)
        ax.set_xlabel("$\\nu$ / (10$^{15}$ Hz)"); ax.set_ylabel("$E_k$ / eV")
        ax.set_title(title or "光电效应：$E_k$−$\\nu$ 图像（斜率 = h，横截距 = 截止频率）", fontsize=11)
    ax.grid(True, alpha=0.25)
    return save(fig, out, pdf=pdf)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="其他物理图形 CLI")
    sub = ap.add_subparsers(dest="kind", required=True)
    for k in ("gas", "optics", "apparatus", "datacurve", "process", "atom"):
        p = sub.add_parser(k)
        p.add_argument("json"); p.add_argument("--out", default=f"{k}.png"); p.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.json, encoding="utf-8"))
    {"gas": draw_gas, "optics": draw_optics, "apparatus": draw_apparatus, "datacurve": draw_datacurve, "process": draw_process, "atom": draw_atom}[a.kind](spec, out=a.out, pdf=a.pdf)


if __name__ == "__main__":
    main()
