"""hsp_style.py — high-school-physics 共享绘图配置（Agg 后端 + 简体中文字体 + mathtext）。

独立于 high-school-math（各自 fonts/ 目录），互不影响。
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = os.path.join(SKILL_DIR, "fonts")
OUT_DIR = os.environ.get("HSP_OUT", "/var/minis/workspace/hsp_out")
os.makedirs(OUT_DIR, exist_ok=True)


def _ensure_sc_faces():
    need = ["NotoSansCJKsc-Regular.otf", "NotoSansCJKsc-Bold.otf"]
    if all(os.path.exists(os.path.join(FONT_DIR, n)) for n in need):
        return
    try:
        from fontTools.ttLib import TTCollection
        for w in ("Regular", "Bold"):
            ttc = f"/usr/share/fonts/noto/NotoSansCJK-{w}.ttc"
            if os.path.exists(ttc):
                TTCollection(ttc).fonts[2].save(os.path.join(FONT_DIR, f"NotoSansCJKsc-{w}.otf"))
    except Exception as e:  # noqa: BLE001
        print("font extract failed:", e)


_ensure_sc_faces()
for _n in ("NotoSansCJKsc-Regular.otf", "NotoSansCJKsc-Bold.otf"):
    _f = os.path.join(FONT_DIR, _n)
    if os.path.exists(_f):
        fm.fontManager.addfont(_f)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

# 物理常用配色
C_FORCE = "#d62728"     # 力（红）
C_VEL = "#1f77b4"       # 速度/位移（蓝）
C_ACC = "#2ca02c"       # 加速度（绿）
C_FRIC = "#ff7f0e"      # 摩擦力（橙）
C_NORM = "#9467bd"      # 支持力/法向（紫）
C_GRAV = "#8c564b"      # 重力（棕）
C_ELEC = "#17becf"      # 电场/电荷（青）
C_MAG = "#e377c2"       # 磁场（粉）
C_OBJ = "#1f3b57"       # 物体/结构线（深蓝灰）
C_KEY = "#d62728"


def new_fig(w=10, h=6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_facecolor("white")
    return fig, ax


def save(fig, name, pdf=False):
    """保存 PNG（300 dpi）；pdf=True 时同时输出同名 PDF。返回 PNG 路径。"""
    path = name if os.path.isabs(name) else os.path.join(OUT_DIR, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    if pdf:
        pp = os.path.splitext(path)[0] + ".pdf"
        fig.savefig(pp, bbox_inches="tight", facecolor="white")
        print("SAVED_PDF", pp)
    plt.close(fig)
    print("SAVED", path)
    return path


def clean_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ("left", "right", "top", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_aspect("equal")


def phys_axes(ax, xlabel="x", ylabel="y", xunit="", yunit=""):
    """物理坐标系：箭头轴 + 轴名 + 单位。"""
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate("", xy=(1.0, 0), xycoords="axes fraction", xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="k"))
    ax.annotate("", xy=(0, 1.0), xycoords="axes fraction", xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="k"))
    ax.set_xlabel(f"{xlabel}" + (f" / {xunit}" if xunit else ""))
    ax.set_ylabel(f"{ylabel}" + (f" / {yunit}" if yunit else ""))


def arrow(ax, x0, y0, x1, y1, color=C_FORCE, label=None, lw=2.2, ls="-", label_off=(0, 0),
          fontsize=11, ha="center", va="center", zorder=6, head=0.08, style="-|>"):
    """从 (x0,y0) 指向 (x1,y1) 的箭头，可带标签（放在箭头中点旁）。"""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=18), zorder=zorder)
    if label:
        mx, my = (x0 + x1) / 2 + label_off[0], (y0 + y1) / 2 + label_off[1]
        ax.text(mx, my, label, color=color, fontsize=fontsize, ha=ha, va=va, zorder=zorder + 1,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))


def block(ax, x, y, w, h, color=C_OBJ, alpha=0.18, label=None, hatch=None, lw=1.8, fs=12):
    """物块/物体矩形（(x,y) 为左下角）。"""
    from matplotlib.patches import Rectangle
    r = Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor=color, lw=lw, hatch=hatch, zorder=3)
    ax.add_patch(r)
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, zorder=4)


def ground(ax, x0, x1, y=0, hatch="///", lw=1.5, color="#444"):
    """水平地面阴影线。"""
    ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=1)
    for xx in np.linspace(x0, x1, 18):
        ax.plot([xx, xx - 0.06 * (x1 - x0) / 18 * 3], [y, y - 0.08 * max(1, (x1 - x0) * 0.15)], color=color, lw=0.9, zorder=1)


def incl_plane(ax, x0, y0, length, angle_deg, lw=1.8, color=C_OBJ, label=None):
    """画一个倾角为 angle_deg 的斜面（底边在 y=y0 上，从 x0 起向右延伸 length）。"""
    th = np.radians(angle_deg)
    x1 = x0 + length * np.cos(th)
    y1 = y0 + length * np.sin(th)
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw)
    ax.plot([x0, x0 + length * np.cos(th)], [y0, y1 - (y1 - y0)], color=color, lw=lw)
    ax.plot([x0, x1], [y0, y0], color=color, lw=lw)
    # hatch below
    for k in np.linspace(0, 1, 14):
        ax.plot([x0 + k * length * np.cos(th), x0 + k * length * np.cos(th) - 0.12], [y0, y0 - 0.10], color=color, lw=0.7, alpha=0.6)
    ax.plot([x0, x0 + 0.9 * np.cos(th) * 1.2], [y0, y0 + 0.9 * np.sin(th) * 1.2], color="gray", lw=0.8, ls=":")
    ax.text(x0 + 0.12, y0 + 0.06, f"{angle_deg:g}°", fontsize=10, color="#333")
    return (x0, y0), (x1, y1)


def spring(ax, x0, y0, x1, y1, coils=8, amp=0.15, color=C_OBJ, lw=1.6):
    """画弹簧（锯齿）从 (x0,y0) 到 (x1,y1)。"""
    d = np.array([x1 - x0, y1 - y0]); L = np.linalg.norm(d); u = d / L
    nvec = np.array([-u[1], u[0]])
    n = coils * 2
    ts = np.linspace(0, 1, n + 2)
    pts = []
    for i, t in enumerate(ts):
        p = np.array([x0, y0]) + d * t
        if 0 < i < n:
            p = p + nvec * amp * (1 if i % 2 else -1)
        pts.append(p)
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw)
