"""plot_mech.py — 力学图形（受力分析、力的合成与分解、斜面、连接体、滑轮、圆周运动）

所有函数返回 PNG 路径（300 dpi）；pdf=True 同时输出 PDF。
CLI: python3 plot_mech.py <kind> <spec.json> --out x.png [--pdf]
  kind ∈ {fbd, decompose, incline, connected, pulley, circular}
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsp_style import (C_ACC, C_ELEC, C_FORCE, C_FRIC, C_GRAV, C_NORM, C_OBJ, C_VEL, arrow, block,
                       clean_axes, ground, incl_plane, new_fig, save)  # noqa: E402


def _color_of(label):
    s = str(label)
    if any(k in s for k in ("G", "重力", "mg", "W")):
        return C_GRAV
    if any(k in s for k in ("N", "支持", "法向", "T", "拉", "绳")):
        return C_NORM
    if any(k in s for k in ("f", "摩擦")):
        return C_FRIC
    if any(k in s for k in ("F", "推", "外")):
        return C_FORCE
    if "a" in s:
        return C_ACC
    return "#333333"


# ----------------------------------------------------------------------------
# 1. 物体受力分析图（force body diagram）
# ----------------------------------------------------------------------------
def draw_fbd(spec, out="fbd.png", title=None, show_axes=False, size=(7.2, 7.2), pdf=False):
    """受力分析图。spec 字段：
      object : {"shape":"block|sphere|point|rect|circle","w":0.8,"h":0.6,"x":0,"y":0,"label":"m"}
      forces : [{"name":"G","dir":-90,"mag":1.0,"at":[0,-0.3],"note":"mg"}, ...]
               dir 为度数（0=+x 向右，90=+y 向上）；at 省略时作用在物体中心
    """
    fig, ax = new_fig(*size)
    obj = spec.get("object", {"shape": "block", "w": 0.9, "h": 0.6, "label": "m"})
    shape = obj.get("shape", "block")
    x0, y0 = obj.get("x", 0), obj.get("y", 0)
    w, h = obj.get("w", 0.9), obj.get("h", 0.6)
    label = obj.get("label", "m")

    if shape in ("sphere", "circle"):
        r = obj.get("r", 0.35)
        from matplotlib.patches import Circle
        ax.add_patch(Circle((x0, y0), r, facecolor=C_OBJ, alpha=0.18, edgecolor=C_OBJ, lw=1.8, zorder=3))
        if label:
            ax.text(x0, y0, label, ha="center", va="center", fontsize=12, zorder=4)
        top = (x0, y0 + r); bot = (x0, y0 - r); right = (x0 + r, y0); left = (x0 - r, y0)
    elif shape == "point":
        ax.plot([x0], [y0], "o", color=C_OBJ, ms=10, zorder=5)
        if label:
            ax.text(x0 + 0.15, y0 + 0.12, label, fontsize=12)
        top = bot = right = left = (x0, y0)
    else:
        block(ax, x0 - w / 2, y0 - h / 2, w, h, label=label)
        top = (x0, y0 + h / 2); bot = (x0, y0 - h / 2); right = (x0 + w / 2, y0); left = (x0 - w / 2, y0)

    L0 = spec.get("force_scale", 1.0)
    for f in spec.get("forces", []):
        d = f.get("dir", 90)
        th = math.radians(d)
        at = f.get("at")
        if at is None:
            best = None
            for nm, (dx, dy) in (("top", (0, 1)), ("bot", (0, -1)), ("right", (1, 0)), ("left", (-1, 0))):
                cosv = (dx * math.cos(th) + dy * math.sin(th))
                if best is None or cosv > best[0]:
                    best = (cosv, nm)
            at = {"top": top, "bot": bot, "right": right, "left": left}[best[1]]
        x_a, y_a = at
        mag = f.get("ratio") or (f.get("mag", 1.0) * L0)
        x1, y1 = x_a + mag * math.cos(th), y_a + mag * math.sin(th)
        col = f.get("color", _color_of(f.get("name", f.get("label", "F"))))
        lab = f.get("label", f.get("name", "F"))
        note = f.get("note", "")
        arrow(ax, x_a, y_a, x1, y1, color=col, label=None, lw=2.4)
        tx = x1 + (x1 - x_a) * 0.14
        ty = y1 + (y1 - y_a) * 0.14
        ax.text(tx, ty, lab, color=col, fontsize=13, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
        if note:
            ax.text(tx + (x1 - x_a) * 0.35, ty + (y1 - y_a) * 0.35, note, color=col, fontsize=9,
                    ha="center", va="center")
        ax.plot([x_a], [y_a], "o", color=col, ms=4, zorder=5)

    if show_axes:
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.axvline(0, color="gray", lw=0.8, ls=":")
        ax.text(max(1.4, x0 + 1.4), 0, "$x$", fontsize=10, va="bottom")
        ax.text(0, max(1.4, y0 + 1.4), "$y$", fontsize=10, ha="left")

    xs = [x0]; ys = [y0]
    for f in spec.get("forces", []):
        d = math.radians(f.get("dir", 90))
        m = f.get("ratio") or (f.get("mag", 1.0) * L0)
        xs.append(x0 + m * math.cos(d) * 1.35); ys.append(y0 + m * math.sin(d) * 1.35)
    pad = 0.45
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    clean_axes(ax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title or "受力分析图（研究对象：%s）" % label, fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 2. 力的合成与正交分解
# ----------------------------------------------------------------------------
def draw_decompose(spec, out="decompose.png", title=None, size=(7.5, 6.5), pdf=False):
    """力的合成 / 正交分解图。mode = "decompose" | "sum"。"""
    v = spec.get("vectors", [])
    fig, ax = new_fig(*size)
    ax.axhline(0, color="k", lw=0.9); ax.axvline(0, color="k", lw=0.9)
    mode = spec.get("mode", "decompose")
    if mode == "decompose":
        F = v[0]
        th = math.radians(F.get("dir", 30)); m = F.get("mag", 1.0)
        fx, fy = m * math.cos(th), m * math.sin(th)
        col = F.get("color", C_FORCE)
        arrow(ax, 0, 0, fx, fy, color=col, lw=2.6)
        ax.text(fx * 1.10 + 0.04, fy * 1.10, F.get("name", "F"), color=col, fontsize=13)
        ax.plot([fx, fx], [0, fy], ls=":", color="gray", lw=1.2)
        ax.plot([0, fx], [0, 0], ls=":", color="gray", lw=1.2)
        arrow(ax, 0, 0, fx, 0, color=C_VEL, lw=2.0)
        arrow(ax, 0, 0, 0, fy, color=C_ACC, lw=2.0)
        ax.text(fx / 2, -0.12, f"$F_x=F\\cos\\theta={fx:.3g}$", color=C_VEL, ha="center", fontsize=11)
        ax.text(-0.12, fy / 2, f"$F_y=F\\sin\\theta={fy:.3g}$", color=C_ACC, ha="right", va="center", fontsize=11, rotation=90)
        ang = np.linspace(0, th, 30)
        r = 0.3 * m
        ax.plot(r * np.cos(ang), r * np.sin(ang), color="#333", lw=1.2)
        ax.text(r * 1.25 * math.cos(th / 2), r * 1.25 * math.sin(th / 2), f"${F.get('dir', 30):g}^\\circ$", fontsize=11)
        R = max(abs(fx), abs(fy), 1.0) * 1.5
        ax.set_xlim(-R * 0.5, R); ax.set_ylim(-R * 0.5, R)
    elif mode == "sum":
        F1, F2 = v[0], v[1]
        a1, a2 = math.radians(F1.get("dir", 0)), math.radians(F2.get("dir", 90))
        m1, m2 = F1.get("mag", 1.0), F2.get("mag", 1.0)
        x1, y1 = m1 * math.cos(a1), m1 * math.sin(a1)
        x2, y2 = m2 * math.cos(a2), m2 * math.sin(a2)
        arrow(ax, 0, 0, x1, y1, color=C_VEL, lw=2.4)
        arrow(ax, 0, 0, x2, y2, color=C_ACC, lw=2.4)
        ax.text(x1 * 1.08, y1 * 1.08, F1.get("name", "$F_1$"), color=C_VEL, fontsize=13)
        ax.text(x2 * 1.08, y2 * 1.08, F2.get("name", "$F_2$"), color=C_ACC, fontsize=13)
        ax.plot([x1, x1 + x2], [y1, y1 + y2], ls="--", color="gray", lw=1.0)
        ax.plot([x2, x2 + x1], [y2, y2 + y1], ls="--", color="gray", lw=1.0)
        rx, ry = x1 + x2, y1 + y2
        arrow(ax, 0, 0, rx, ry, color=C_FORCE, lw=2.8)
        ax.text(rx * 1.08, ry * 1.08, "$F$合", color=C_FORCE, fontsize=13)
        R = max(abs(rx), abs(ry), abs(x1), abs(y1), abs(x2), abs(y2)) * 1.45
        ax.set_xlim(-R * 0.6, R); ax.set_ylim(-R * 0.6, R)
    clean_axes(ax)
    ax.set_title(title or ("力的正交分解" if mode == "decompose" else "力的合成（平行四边形法则）"), fontsize=12)
    return save(fig, out, pdf=pdf)

# ----------------------------------------------------------------------------
# 2b. 从题目文字自动推断受力（半自动，关键词规则）
# ----------------------------------------------------------------------------
def _parse_theta(text):
    """从文本里找角度 θ（“倾角为 30°”“30度”“θ=37°”），找不到返回 None。"""
    import re
    m = re.search(r"(?:倾角|角度|θ|theta)\s*(?:为|=|＝|是)?\s*(\d+(?:\.\d+)?)\s*(?:°|度|deg)", str(text))
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|度)", str(text))
    return float(m.group(1)) if m else None


def _parse_mu(text):
    import re
    m = re.search(r"(?:动摩擦因数|摩擦因数|μ|mu)\s*(?:为|=|＝|是)?\s*(0?\.\d+|\d+\.\d+)", str(text))
    return float(m.group(1)) if m else None


def infer_forces(text):
    """从中文题目文字推断受力（返回 (forces, notes, geometry)）。

    方向按几何算（不再一律竖直/水平）：
      - 斜面（倾角 θ）：N 方向 = 90°+θ（垂直斜面向外）；G 分解为 mg sinθ（沿斜面向下）、mg cosθ
      - 沿斜面向上方向 = 180°−θ；沿斜面向下 = −θ
      - 光滑 → 无摩擦；粗糙/μ → 摩擦沿斜面（下滑→向上；上滑→向下）
      - 绳/悬挂 → T 竖直向上；水平推力 F → 0°；斜面拉力 F → 沿斜面向上
    geometry: {"kind":"incline|horizontal","theta":θ|null,"mu":μ|null}
    """
    t = str(text)
    notes = []
    th = _parse_theta(t)
    mu = _parse_mu(t)
    on_incline = any(k in t for k in ("斜面", "倾角", "斜坡", "沿斜")) or (th is not None)
    theta = th if th is not None else (30.0 if on_incline else None)
    if on_incline and theta is not None:
        geom = {"kind": "incline", "theta": theta, "mu": mu}
        n_dir = 90.0 + theta
        up_dir = 180.0 - theta
        down_dir = -theta
        notes.append(f"斜面 θ={theta:g}°：N 垂直斜面（方向 {n_dir:.0f}°），重力沿斜面分力 mg sinθ（方向 {down_dir:.0f}°），垂直分力 mg cosθ（方向 {n_dir + 180:.0f}°）")
    else:
        geom = {"kind": "horizontal", "theta": None, "mu": mu}
        n_dir = 90.0
        up_dir = 90.0
        down_dir = -90.0

    forces = [{"name": "G", "dir": -90.0, "mag": 1.0, "label": "$G=mg$"}]
    if on_incline:
        forces.append({"name": "N", "dir": n_dir, "mag": 0.9, "label": "$N=mg\\cos\\theta$"})
    elif any(k in t for k in ("支持", "地面", "桌面", "水平面", "水平地", "接触", "放在")):
        forces.append({"name": "N", "dir": 90.0, "mag": 1.0, "label": "$N$"})

    rough = any(k in t for k in ("粗糙", "摩擦", "动摩擦", "μ")) or (mu is not None)
    smooth = any(k in t for k in ("光滑", "不计摩擦", "无摩擦"))
    if smooth:
        notes.append("光滑 → 无摩擦力（受力图不画 f）")
    elif rough:
        sliding_up = any(k in t for k in ("沿斜面向上运动", "上滑", "向上滑", "沿斜面向上滑"))
        f_dir = down_dir if sliding_up else up_dir
        forces.append({"name": "f", "dir": f_dir, "mag": 0.5, "label": "$f=\\mu N$"})
        if on_incline:
            notes.append(f"摩擦沿斜面（方向 {f_dir:.0f}°）：下滑时沿斜面向上，上滑时沿斜面向下")
        else:
            notes.append("水平面摩擦：方向与运动（趋势）相反，图中默认向左 180°（按题改）")
    elif any(k in t for k in ("地面", "桌面", "水平面")):
        notes.append("未说“光滑”也未提摩擦 → 若题说光滑则不画 f")

    if any(k in t for k in ("绳", "细线", "悬挂", "挂")):
        forces.append({"name": "T", "dir": 90.0, "mag": 0.8, "label": "$T$"})
    if any(k in t for k in ("拉力", "沿斜面向上拉", "沿斜面向上施加", "拉")):
        if on_incline:
            forces.append({"name": "F", "dir": up_dir, "mag": 0.8, "label": "$F$"})
            notes.append(f"沿斜面向上拉力 → 方向 {up_dir:.0f}°")
        else:
            forces.append({"name": "F", "dir": 0.0, "mag": 0.8, "label": "$F$"})
    elif any(k in t for k in ("推力", "水平力", "恒力F", "水平推力", "F=")):
        forces.append({"name": "F", "dir": 0.0, "mag": 0.8, "label": "$F$"})

    if "电场" in t or "qE" in t:
        forces.append({"name": "F电", "dir": 0.0, "mag": 0.8, "label": "$F=qE$"})
        notes.append("电场力：正电荷沿 E，负电荷反向；方向按题给 E 方向定")
    if "磁场" in t or "洛伦兹" in t:
        forces.append({"name": "F洛", "dir": 0.0, "mag": 0.8, "label": "$F=qvB$"})
        notes.append("洛伦兹力：左手定则（负电荷反向），F⊥v，不做功；方向需按 v、B 定")
    if any(k in t for k in ("浮力", "浸没", "浸在", "水中")):
        forces.append({"name": "F浮", "dir": 90.0, "mag": 0.6, "label": "$F$浮"})
    if any(k in t for k in ("匀速", "静止", "平衡")):
        notes.append("平衡 → 合力为 0（受力图应能合成闭合多边形）")
    return forces, notes, geom


def auto_fbd(text, out="fbd_auto.png", title=None, **kw):
    """从题目文字推断受力，返回清单（若判定为斜面，可用 .draw_incline() 出斜面图）。

    返回对象是 list 子类，带：
      .geom          几何判定 {"kind", "theta", "mu"}
      .notes         注意事项
      .draw(out_path=None)          → 平面受力图 draw_fbd（方向已按几何算好）
      .draw_incline(out_path=None)  → 斜面受力图 draw_incline（带 G 的分力虚线）
    """
    forces, notes, geom = infer_forces(text)

    class _R(list):
        def draw(self_local, out_path=None, **kw2):
            return draw_fbd({"object": {"shape": "block", "w": 0.9, "h": 0.6, "label": "m"}, "forces": forces},
                            out=out_path or out,
                            title=title or ("受力分析图（自动推断：" + "、".join(f["name"] for f in forces) + "）"), **kw2)

        def draw_incline(self_local, out_path=None, **kw2):
            if geom.get("kind") != "incline":
                return self_local.draw(out_path, **kw2)
            return draw_incline({"angle": geom["theta"], "mu": geom.get("mu"), "show_components": True},
                                out=out_path or out, title=title, **kw2)

        def print_summary(self_local):
            print("[auto_fbd] 初步受力清单（需人工确认）：")
            for f in forces:
                print(f"   - {f['name']:4s} 方向 {f['dir']:7.1f}°  {f.get('label','')}")
            for n in notes:
                print("   note:", n)
            print("   geom:", geom)
            return self_local

    r = _R(forces)
    r.geom = geom
    r.notes = notes
    r.print_summary()
    return r


# ----------------------------------------------------------------------------
# 3. 斜面受力分析图
# ----------------------------------------------------------------------------
def draw_incline(spec, out="incline.png", title=None, size=(9, 6), pdf=False):
    """斜面受力分析图。
    spec: {"angle":30, "m":1, "mu":0.2, "G":9.8, "F":0, "Fdir":"up", "show_components":true,
           "force_len": 1.0}
      angle      斜面倾角（度）    m 质量(仅作标注)   G 重力大小(决定箭头长度比例)
      F 沿斜面外力（可选）；Fdir: "up"(沿斜面向上) / "down" / "horizontal"
      show_components: 画 G 沿斜面与垂直斜面的两个分力虚线
    """
    ang = spec.get("angle", 30)
    th = math.radians(ang)
    G = spec.get("G", 9.8)
    mu = spec.get("mu", None)
    Fext = spec.get("F", 0)
    Fdir = spec.get("Fdir", "up")
    sc = spec.get("force_len", 1.0) / max(G, 1e-9)   # 每牛顿对应长度
    fig, ax = new_fig(*size)

    # 斜面：直角三角 (0,0)-(L,0)-(L,L tanθ)
    L = 4.2
    A = (0.0, 0.0); B = (L, 0.0); Cc = (L, L * math.tan(th))
    ax.plot([A[0], B[0]], [A[1], B[1]], color=C_OBJ, lw=1.8)
    ax.plot([B[0], Cc[0]], [B[1], Cc[1]], color=C_OBJ, lw=1.8)
    ax.plot([A[0], Cc[0]], [A[1], Cc[1]], color=C_OBJ, lw=2.2)   # 斜面
    for k in np.linspace(0, 1, 12):
        ax.plot([k * L, k * L - 0.12], [0, -0.10], color="#666", lw=0.8)
    # 角度标记（画在左下角顶点 A）
    arc = np.linspace(0, th, 30)
    ax.plot(0.75 * np.cos(arc), 0.75 * np.sin(arc), color="#333", lw=1.2)
    ax.text(0.95, 0.14, f"${ang:g}^\\circ$", fontsize=12)

    # 物块放在斜面中点
    s_mid = 0.52
    P = (A[0] + s_mid * (Cc[0] - A[0]), A[1] + s_mid * (Cc[1] - A[1]))
    # 沿斜面单位向量（向上）与法向（指向斜面上方外侧）
    u = np.array([Cc[0] - A[0], Cc[1] - A[1]]); u = u / np.linalg.norm(u)
    nvec = np.array([-u[1], u[0]])  # 法向朝外（左上）
    if nvec[1] < 0: nvec = -nvec
    # 物块：旋转矩形
    bw, bh = 0.62, 0.36
    corners = []
    for sx, sy in ((-bw / 2, -bh / 2), (bw / 2, -bh / 2), (bw / 2, bh / 2), (-bw / 2, bh / 2)):
        corners.append(np.array(P) + sx * u + sy * nvec)
    corners = np.array(corners)
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon(corners, closed=True, facecolor=C_OBJ, alpha=0.18, edgecolor=C_OBJ, lw=1.8, zorder=3))
    ax.text(P[0] - 0.10 * u[0], P[1] - 0.10 * u[1] - 0.02, "m", ha="center", va="center", fontsize=11, zorder=4)

    # 作用点：重心
    cent = P
    forces = []
    # 重力：竖直向下
    forces.append(("G", np.array([0.0, -1.0]), f"$G=mg$", "#8c564b"))
    # 支持力：垂直斜面向上（法向）
    forces.append(("N", nvec, f"$N$", "#9467bd"))
    # 摩擦力：沿斜面向上（若没给 mu 且 F 没推，默认画向上）
    if mu is not None:
        forces.append(("f", u, f"$f=\\mu N$", "#ff7f0e"))
    if Fext:
        if Fdir == "up":
            forces.append(("F", u, f"$F={Fext:g}$", "#d62728"))
        elif Fdir == "down":
            forces.append(("F", -u, f"$F={Fext:g}$", "#d62728"))
        else:
            forces.append(("F", np.array([1.0, 0.0]), f"$F={Fext:g}$", "#d62728"))

    # 用 G 的长度作为基准
    base_len = 1.0
    for nm, dvec, lab, col in forces:
        dvec = dvec / np.linalg.norm(dvec)
        ln = base_len if nm == "G" else base_len * spec.get(f"len_{nm}", 1.0)
        if nm == "N":
            ln = base_len * spec.get("len_N", 0.9)
        p0 = cent
        p1 = cent + dvec * ln
        arrow(ax, p0[0], p0[1], p1[0], p1[1], color=col, lw=2.3)
        ox_ = dvec[0] * 0.22; oy_ = dvec[1] * 0.22
        if nm == "G":
            ox_, oy_ = 0.30, -0.02          # 重力标签放右侧，避免压在地面线
            ha_, va_ = "left", "center"
        else:
            ha_, va_ = "center", "center"
        ax.text(p1[0] + ox_, p1[1] + oy_, lab, color=col, fontsize=12, ha=ha_, va=va_,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))

    # 重力分力（虚线）：沿斜面向下的 mg sinθ；垂直斜面向下的 mg cosθ
    if spec.get("show_components", True):
        g_along = -u * base_len * math.sin(th)
        g_perp = -nvec * base_len * math.cos(th)
        ax.plot([cent[0], cent[0] + g_along[0]], [cent[1], cent[1] + g_along[1]], ls="--", color="#8c564b", lw=1.3)
        ax.plot([cent[0], cent[0] + g_perp[0]], [cent[1], cent[1] + g_perp[1]], ls="--", color="#8c564b", lw=1.3)
        ax.plot([cent[0] + g_along[0], cent[0] + g_along[0] + g_perp[0]], [cent[1] + g_along[1], cent[1] + g_along[1] + g_perp[1]], ls=":", color="#8c564b", lw=1.0)
        ax.plot([cent[0] + g_perp[0], cent[0] + g_along[0] + g_perp[0]], [cent[1] + g_perp[1], cent[1] + g_along[1] + g_perp[1]], ls=":", color="#8c564b", lw=1.0)
        ax.text(cent[0] + g_along[0] * 1.35 - 0.15, cent[1] + g_along[1] * 1.35 - 0.22, "$mg\\sin\\theta$", color="#8c564b", fontsize=10, ha="center")
        ax.text(cent[0] + g_perp[0] * 1.20 - 0.30, cent[1] + g_perp[1] * 1.20 - 0.25, "$mg\\cos\\theta$", color="#8c564b", fontsize=10, ha="right")

    ax.set_xlim(-0.6, L + 1.0)
    ax.set_ylim(-0.7, L * math.tan(th) + 1.2)
    clean_axes(ax)
    ax.set_title(title or f"斜面受力分析（$\\theta={ang:g}^\\circ$）", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 4. 连接体受力分析图
# ----------------------------------------------------------------------------
def draw_connected(spec, out="connected.png", title=None, size=(9, 5.5), pdf=False):
    """连接体（两物体通过绳/杆相连，水平面或斜面）。
    spec: {"m1":2,"m2":3,"F":10, "mu1":0,"mu2":0, "angle":0, "force_dir":"right"}
      m1 在前（被 F 拉），m2 在后；可加 angle 使整体在斜面上
      forces: 是否在框内标注力（默认画外部力 + 绳张力 N/T 于各自隔离体）
    """
    m1, m2, Fp = spec.get("m1", 2), spec.get("m2", 3), spec.get("F", 10)
    ang = spec.get("angle", 0)
    th = math.radians(ang)
    mu1, mu2 = spec.get("mu1", 0), spec.get("mu2", 0)
    fig, ax = new_fig(*size)

    if ang == 0:
        # 水平面
        ground(ax, -0.5, 9.5, 0)
        x1, x2 = 3.2, 4.6
        y0 = 0.0
        w1, w2, h = 1.1, 1.3, 0.75
        block(ax, x2, y0, w2, h, label="$m_2$")
        block(ax, x1, y0, w1, h, label="$m_1$")
        # 绳
        ax.plot([x1 + w1, x2], [y0 + h / 2, y0 + h / 2], color=C_OBJ, lw=1.8)
        # 外力 F 拉 m1 向右
        arrow(ax, x1, y0 + h / 2, x1 - 1.1, y0 + h / 2, color=C_FORCE, lw=2.6)
        ax.text(x1 - 1.2, y0 + h / 2 + 0.16, f"$F={Fp:g}\\,$N", color=C_FORCE, fontsize=11, ha="left")
        # 分离体：画出 m1、m2 上的力（隔离法示意）——把力画在各自方块旁边
        # m1: 绳张力 T 向左, F 向右(已画) ；m2: T 向右
        # 标 T 位置
        mid = (x1 + w1 + x2) / 2
        ax.text(mid, y0 + h / 2 + 0.22, "$T$", fontsize=12, ha="center")
        # m2 受力提示（在方块上方标出）
        ax.annotate("", xy=(x2 + w2 + 0.55, y0 + h / 2 + 0.0), xytext=(x2 + w2, y0 + h / 2 + 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=C_NORM, lw=1.8))
        ax.text(x2 + w2 + 0.65, y0 + h / 2 + 0.05, "$T$", color=C_NORM, fontsize=11)
        # 摩擦力标注
        if mu1:
            ax.annotate("", xy=(x1 + 0.45, y0 - 0.0), xytext=(x1, y0), arrowprops=dict(arrowstyle="-|>", color=C_FRIC, lw=1.5))
            ax.text(x1 + 0.3, y0 - 0.30, f"$f_1=\\mu_1 m_1g$", color=C_FRIC, fontsize=9)
        if mu2:
            ax.annotate("", xy=(x2 + 0.55, y0 - 0.0), xytext=(x2 + 0.1, y0), arrowprops=dict(arrowstyle="-|>", color=C_FRIC, lw=1.5))
            ax.text(x2 + 0.35, y0 - 0.30, f"$f_2=\\mu_2 m_2g$", color=C_FRIC, fontsize=9)
        ax.annotate("", xy=(x2 + w2 * 0.5, y0 - 0.45), xytext=(x2 + w2 * 0.5, y0 - 0.05),
                    arrowprops=dict(arrowstyle="-|>", color=C_VEL, lw=1.8))
        ax.text(x2 + w2 * 0.5 + 0.15, y0 - 0.45, "$a$", color=C_VEL, fontsize=12)
        ax.set_xlim(-0.8, 9.8); ax.set_ylim(-1.1, 2.1)
    else:
        # 斜面连接体（可简化：斜面画出来，两物块沿斜面）
        (x0, y0), (x1, y1) = incl_plane(ax, 0, 0, 5.5, ang)
        u = np.array([x1 - x0, y1 - y0]); u = u / np.linalg.norm(u)
        nvec = np.array([-u[1], u[0]])
        p1 = np.array([x0, y0]) + u * 1.4
        p2 = np.array([x0, y0]) + u * 3.0
        for (P, lab, w) in ((p1, "$m_1$", 0.8), (p2, "$m_2$", 0.9)):
            c = []
            for sx, sy in ((-w / 2, 0), (w / 2, 0), (w / 2, 0.45), (-w / 2, 0.45)):
                c.append(P + sx * u + sy * nvec)
            from matplotlib.patches import Polygon
            ax.add_patch(Polygon(np.array(c), closed=True, facecolor=C_OBJ, alpha=0.18, edgecolor=C_OBJ, lw=1.6, zorder=3))
            t = P + 0.22 * nvec
            ax.text(t[0], t[1], lab, ha="center", va="center", fontsize=11, zorder=4)
        # 绳
        ax.plot([p1[0] + 0.4 * u[0], p2[0] - 0.45 * u[0]], [p1[1] + 0.4 * u[1], p2[1] - 0.45 * u[1]], color=C_OBJ, lw=1.6)
        # F 沿斜面向上拉 m1
        tip = p1 + u * 1.1 + 0.22 * nvec
        arrow(ax, (p1 + 0.22 * nvec)[0], (p1 + 0.22 * nvec)[1], tip[0], tip[1], color=C_FORCE, lw=2.4)
        ax.text(tip[0] + 0.1, tip[1] + 0.15, f"$F={Fp:g}\\,$N", color=C_FORCE, fontsize=11)
        ax.set_xlim(-0.5, 5.5 * math.cos(th) + 1.2)
        ax.set_ylim(-0.5, 5.5 * math.sin(th) + 1.3)

    clean_axes(ax)
    ax.set_title(title or "连接体受力分析（$m_1$、$m_2$ 通过绳相连）", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 5. 滑轮及绳索模型
# ----------------------------------------------------------------------------
def draw_pulley(spec, out="pulley.png", title=None, size=(8, 7), pdf=False):
    """滑轮及绳索模型示意图。
    spec: {"type":"fixed|movable|atwood",
           "m1":2,"m2":3, "show_forces":true}
      fixed   定滑轮，一端挂 m1，另一端挂 m2（或拉力 F）
      movable 动滑轮
      atwood  阿特伍德机（定滑轮两侧悬挂）
    """
    kind = spec.get("type", "fixed")
    m1, m2 = spec.get("m1", 2), spec.get("m2", 3)
    fig, ax = new_fig(*size)
    R = 0.55
    cx, cy = 0.0, 2.6

    from matplotlib.patches import Circle, Arc
    ax.add_patch(Circle((cx, cy), R, facecolor="white", edgecolor=C_OBJ, lw=2.0, zorder=3))
    ax.plot([cx], [cy], "o", color=C_OBJ, ms=4, zorder=5)
    # 轴 / 支架
    ax.plot([cx, cx], [cy + R, cy + R + 0.6], color=C_OBJ, lw=2.0)
    ax.plot([cx - 0.5, cx + 0.5], [cy + R + 0.6, cy + R + 0.6], color=C_OBJ, lw=2.5)

    if kind in ("fixed", "atwood"):
        # 绳：从滑轮顶部两侧垂下
        ax.plot([cx - R, cx - R], [cy, cy - 1.8], color=C_OBJ, lw=1.8)
        ax.plot([cx + R, cx + R], [cy, cy - 1.2], color=C_OBJ, lw=1.8)
        # m1 左侧
        y1 = cy - 1.8 - 0.55
        block(ax, cx - R - 0.38, y1, 0.76, 0.55, label="$m_1$", fs=12)
        # m2 右侧
        y2 = cy - 1.2 - 0.55
        block(ax, cx + R - 0.38, y2, 0.76, 0.55, label="$m_2$", fs=12)
        if spec.get("show_forces", True):
            # 各自受重力与绳张力
            arrow(ax, cx - R, y1, cx - R, y1 - 0.7, color=C_GRAV, lw=2.0)
            ax.text(cx - R - 0.32, y1 - 0.55, "$m_1g$", color=C_GRAV, fontsize=10, ha="right")
            arrow(ax, cx - R, y1 + 0.55, cx - R, y1 + 1.05, color=C_NORM, lw=2.0)
            ax.text(cx - R - 0.32, y1 + 0.95, "$T$", color=C_NORM, fontsize=11, ha="right")
            arrow(ax, cx + R, y2, cx + R, y2 - 0.7, color=C_GRAV, lw=2.0)
            ax.text(cx + R + 0.32, y2 - 0.55, "$m_2g$", color=C_GRAV, fontsize=10, ha="left")
            arrow(ax, cx + R, y2 + 0.55, cx + R, y2 + 1.05, color=C_NORM, lw=2.0)
            ax.text(cx + R + 0.32, y2 + 0.95, "$T$", color=C_NORM, fontsize=11, ha="left")
        ax.text(cx, cy + R + 0.9, "定滑轮", ha="center", fontsize=11, color="#333")
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-0.6, 4.1)
    elif kind == "movable":
        # 动滑轮：绳一端固定在天花板，绕过动滑轮，另一端向上拉
        ax.plot([cx - 0.6, cx + 0.6], [cy + R + 0.6, cy + R + 0.6], color=C_OBJ, lw=2.5)
        # 动滑轮在下方
        ox, oy = cx, 1.0
        ax.add_patch(Circle((ox, oy), R * 0.8, facecolor="white", edgecolor=C_OBJ, lw=2.0, zorder=3))
        ax.plot([ox], [oy], "o", color=C_OBJ, ms=4)
        # 绳：固定端 → 滑轮左侧 → 滑轮底 → 右侧 → 上
        ax.plot([-R * 0.8, ox - R * 0.8], [cy + R, oy], color=C_OBJ, lw=1.8)
        ax.plot([ox - R * 0.8, ox + R * 0.8], [oy, oy], color=C_OBJ, lw=1.8)
        ax.plot([ox + R * 0.8, ox + R * 0.8], [oy, cy + R], color=C_OBJ, lw=1.8)
        arrow(ax, ox + R * 0.8, cy + R, ox + R * 0.8 + 0.6, cy + R + 0.5, color=C_FORCE, lw=2.2)
        ax.text(ox + R * 0.8 + 0.7, cy + R + 0.55, "$F$", color=C_FORCE, fontsize=12)
        # 重物
        block(ax, ox - 0.38, oy - R * 0.8 - 0.85, 0.76, 0.55, label="$G$", fs=12)
        ax.set_xlim(-2.0, 2.4); ax.set_ylim(-0.4, 4.0)
    clean_axes(ax)
    ax.set_title(title or "滑轮模型示意图", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# 6. 圆周运动受力分析图
# ----------------------------------------------------------------------------
def draw_circular(spec, out="circular.png", title=None, size=(7.5, 7.5), pdf=False):
    """圆周运动受力分析图。
    spec: {"R":1.0, "kind":"horizontal|vertical|conical",
           "v":3.0, "g":9.8, "pos":"bottom|top|side",  # 竖直: 所在位置
           "theta":30}   # 圆锥摆夹角
    """
    kind = spec.get("kind", "horizontal")
    R = spec.get("R", 1.0)
    g = spec.get("g", 9.8)
    fig, ax = new_fig(*size)

    if kind == "horizontal":
        # 水平面内匀速圆周：俯视图
        th = np.linspace(0, 2 * np.pi, 300)
        ax.plot(R * np.cos(th), R * np.sin(th), ls="--", color="gray", lw=1.2)
        th0 = math.radians(spec.get("angle", 30))
        px, py = R * math.cos(th0), R * math.sin(th0)
        ax.plot([px], [py], "o", color=C_OBJ, ms=11, zorder=6)
        ax.plot([0], [0], "o", color="#333", ms=4)
        ax.text(0.05, -0.18, "$O$", fontsize=12)
        # 向心力指向圆心
        arrow(ax, px, py, 0, 0, color=C_FORCE, lw=2.4)
        ax.text(px * 0.45, py * 0.45 + 0.12, "$F$向心", color=C_FORCE, fontsize=12)
        # 速度方向（切线）
        tx, ty = -math.sin(th0), math.cos(th0)
        arrow(ax, px, py, px + tx * 0.9, py + ty * 0.9, color=C_VEL, lw=2.2)
        ax.text(px + tx * 1.0 + 0.12, py + ty * 1.0 + 0.1, "$v$", color=C_VEL, fontsize=13)
        ax.text(R * 1.05, 0.06, "$R$", fontsize=11)
        ax.set_xlim(-R * 1.5, R * 1.5); ax.set_ylim(-R * 1.5, R * 1.5)
    elif kind == "vertical":
        pos = spec.get("pos", "bottom")
        th = np.linspace(0, 2 * np.pi, 300)
        ax.plot(R * np.cos(th), R * np.sin(th) + R, ls="--", color="gray", lw=1.2)
        ax.plot([0], [R], "o", color="#333", ms=4)
        ax.text(0.06, R + 0.1, "$O$", fontsize=12)
        # 在最低点或最高点画小球
        if pos == "bottom":
            px, py = 0.0, 0.0
        elif pos == "top":
            px, py = 0.0, 2 * R
        else:
            px, py = R, R
        ax.plot([px], [py], "o", color=C_OBJ, ms=12, zorder=6)
        if pos == "bottom":
            arrow(ax, px, py, px, py - 0.9, color=C_GRAV, lw=2.4)
            ax.text(0.15, py - 0.9, "$mg$", color=C_GRAV, fontsize=12)
            arrow(ax, px, py, px, py + 0.9, color=C_NORM, lw=2.4)
            ax.text(0.15, py + 0.85, "$N$", color=C_NORM, fontsize=12)
            arrow(ax, px, py, px, py + 0.45, color=C_FORCE, lw=2.0, ls="--")
            ax.text(-0.55, py + 0.5, "$F$向 $=N-mg$", color=C_FORCE, fontsize=10)
        elif pos == "top":
            arrow(ax, px, py, px, py - 0.9, color=C_GRAV, lw=2.4)
            ax.text(0.15, py - 0.9, "$mg$", color=C_GRAV, fontsize=12)
            arrow(ax, px, py, px, py - 1.5, color=C_NORM, lw=2.4)
            ax.text(-0.3, py - 1.5, "$N$", color=C_NORM, fontsize=12)
        ax.set_xlim(-R * 1.5, R * 1.5); ax.set_ylim(-R * 0.5, 2 * R + R * 0.8)
    elif kind == "conical":
        # 圆锥摆：绳长 L 与竖直成 θ，半径 r=L sinθ
        th0 = math.radians(spec.get("theta", 30))
        L = 2.0
        r = L * math.sin(th0)
        h = L * math.cos(th0)
        # 悬点
        ax.plot([0], [h], "o", color="#333", ms=5)
        ax.text(0.05, h + 0.12, "$O$", fontsize=12)
        # 绳
        ax.plot([0, r], [h, 0], color=C_OBJ, lw=1.8)
        # 圆周（椭圆）
        tt = np.linspace(0, 2 * np.pi, 200)
        ax.plot(r * np.cos(tt), 0.25 * r * np.sin(tt), ls="--", color="gray", lw=1.2)
        # 小球在右侧
        ax.plot([r], [0], "o", color=C_OBJ, ms=11, zorder=6)
        # 重力、绳张力、向心力
        arrow(ax, r, 0, r, -1.0, color=C_GRAV, lw=2.2)
        ax.text(r + 0.15, -1.0, "$mg$", color=C_GRAV, fontsize=12)
        # 张力沿绳向上
        ux, uy = (0 - r) / L, (h - 0) / L
        arrow(ax, r, 0, r + ux * 0.95, 0 + uy * 0.95, color=C_NORM, lw=2.2)
        ax.text(r + ux * 1.0 + 0.05, uy * 1.0 + 0.12, "$T$", color=C_NORM, fontsize=12)
        # 向心力水平指向圆心
        arrow(ax, r, 0, 0, 0, color=C_FORCE, lw=2.0, ls="--")
        ax.text(r * 0.5, 0.14, "$F$向 $=mg\\tan\\theta$", color=C_FORCE, fontsize=10)
        # 角度
        ax.plot([0, 0], [h, 0], ls=":", color="gray", lw=1.0)
        ax.text(0.06, h * 0.55, "$\\theta$", fontsize=11)
        ax.set_xlim(-r * 1.4, r * 1.9); ax.set_ylim(-1.4, h + 0.5)

    clean_axes(ax)
    ax.set_title(title or "圆周运动受力分析", fontsize=12)
    return save(fig, out, pdf=pdf)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser(description="力学图形 CLI")
    sub = ap.add_subparsers(dest="kind", required=True)
    for k in ("fbd", "decompose", "incline", "connected", "pulley", "circular"):
        p = sub.add_parser(k)
        p.add_argument("json")
        p.add_argument("--out", default=f"{k}.png")
        p.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.json, encoding="utf-8"))
    fn = {"fbd": draw_fbd, "decompose": draw_decompose, "incline": draw_incline,
          "connected": draw_connected, "pulley": draw_pulley, "circular": draw_circular}[a.kind]
    fn(spec, out=a.out, pdf=a.pdf)


if __name__ == "__main__":
    main()
