import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
import figstyle as fs
import overlap_audit

overlap_audit.install()
fs.setup(box=True)
plt.rcParams["font.family"] = "Arial"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig1_model.png")
INK = "#1f2329"
SOFT = "#5f6670"
CARD = "#f3f5f8"
LINE = "#c9ced6"
EDGE = "#b7bdc6"
SLATE = "#34425a"
GREEN = "#2e9e5b"
COIN = "#f4bf45"
COIN_EDGE = "#c48d17"
COL = {"A": fs.STRAT_COL["ACD"], "O": fs.STRAT_COL["ADD"], "N": "#4a4946", "G": "#c3c7cd"}
W, H = 21.0, 10.2
CARD_X = [0.25, 7.25, 14.25]
CARD_W = 6.55
CARD_Y0, CARD_Y1 = 1.05, 9.95


def rbox(ax, x, y, w, h, fc, ec="none", r=0.3, lw=0.8, z=2, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, alpha=alpha))


def card(ax, i, title, subtitle):
    x0 = CARD_X[i]
    rbox(ax, x0 + 0.07, CARD_Y0 - 0.09, CARD_W, CARD_Y1 - CARD_Y0, "#000000", r=0.4, z=0, alpha=0.07)
    rbox(ax, x0, CARD_Y0, CARD_W, CARD_Y1 - CARD_Y0, CARD, r=0.4, z=1)
    ax.add_patch(Circle((x0 + 0.62, 9.32), 0.3, fc=SLATE, ec="none", zorder=3))
    ax.text(x0 + 0.62, 9.31, "ABC"[i], ha="center", va="center", fontsize=9.5, color="white", weight="bold",
            zorder=4)
    ax.text(x0 + 1.1, 9.32, title, ha="left", va="center", fontsize=10, color=INK, weight="bold")
    return x0


def node(ax, x, y, code, r=0.24, z=5, ring=False):
    ax.add_patch(Circle((x, y), r, fc=COL[code], ec="white", lw=0.9, zorder=z))
    if ring:
        ax.add_patch(Circle((x, y), r + 0.12, fc="none", ec=SLATE, lw=1.3, zorder=z))


def plus(cx, cy, w, R):
    return [(cx - w, cy + R), (cx + w, cy + R), (cx + w, cy + w), (cx + R, cy + w), (cx + R, cy - w),
            (cx + w, cy - w), (cx + w, cy - R), (cx - w, cy - R), (cx - w, cy - w), (cx - R, cy - w),
            (cx - R, cy + w), (cx - w, cy + w)]


def person(ax, x, y, s, color):
    tw, th = 0.9 * s, 0.6 * s
    torso = FancyBboxPatch((x - tw / 2, y - th * 0.8), tw, th * 1.8, boxstyle=f"round,pad=0,rounding_size={tw * 0.48}",
                           fc=color, ec="none", zorder=4)
    ax.add_patch(torso)
    torso.set_clip_path(Rectangle((x - tw, y), 2 * tw, th, transform=ax.transData))
    ax.add_patch(Circle((x, y + th + 0.08 * s + 0.25 * s), 0.25 * s, fc=color, ec="none", zorder=4))
    return y + th + 0.58 * s


def coin(ax, x, y, r=0.17):
    ax.add_patch(Circle((x, y), r, fc=COIN, ec=COIN_EDGE, lw=0.6, zorder=6))
    ax.add_patch(Circle((x, y), r * 0.64, fc="none", ec=COIN_EDGE, lw=0.45, zorder=7))


def building(ax, x, y, s=1.0):
    c = SLATE
    ax.add_patch(Polygon([(x - 0.72 * s, y + 0.5 * s), (x + 0.72 * s, y + 0.5 * s), (x, y + 0.92 * s)],
                         closed=True, fc=c, ec="none", zorder=4))
    ax.add_patch(Rectangle((x - 0.62 * s, y + 0.4 * s), 1.24 * s, 0.08 * s, fc=c, ec="none", zorder=4))
    for k in range(4):
        cx = x - 0.45 * s + k * 0.3 * s
        ax.add_patch(Rectangle((cx - 0.06 * s, y + 0.1 * s), 0.12 * s, 0.28 * s, fc=c, ec="none", zorder=4))
    ax.add_patch(Rectangle((x - 0.68 * s, y), 1.36 * s, 0.08 * s, fc=c, ec="none", zorder=4))


fig = plt.figure(figsize=(fs.WIDE_W, H / 3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")

x0 = card(ax, 0, "Square lattice", "")
grid = ["NNOAA",
        "NOAAA",
        "OAAAG",
        "NNAGG",
        "NONGA"]
sp = 0.95
gx0, gy0 = x0 + CARD_W / 2 - 2 * sp, 3.35
pos = {(i, j): (gx0 + j * sp, gy0 + (4 - i) * sp) for i in range(5) for j in range(5)}
for i in range(5):
    y = pos[(i, 0)][1]
    ax.plot([gx0 - 0.5, gx0 + 4 * sp + 0.5], [y, y], color=EDGE, lw=0.8, zorder=2, solid_capstyle="round")
    x = pos[(0, i)][0]
    ax.plot([x, x], [gy0 - 0.5, gy0 + 4 * sp + 0.5], color=EDGE, lw=0.8, zorder=2, solid_capstyle="round")
fx, fy = pos[(2, 2)]
ax.add_patch(Polygon(plus(fx, fy, 0.4, sp + 0.4), closed=True, fc="#dbe8f8", ec=fs.BLUE, lw=1.0,
                     joinstyle="round", zorder=3))
nx_, ny_ = pos[(2, 3)]
ax.add_patch(Polygon(plus(nx_, ny_, 0.47, sp + 0.47), closed=True, fc="none", ec=SLATE, lw=1.0,
                     ls=(0, (3, 2)), joinstyle="round", zorder=4))
for (i, j), (x, y) in pos.items():
    node(ax, x, y, grid[i][j], ring=(i, j) == (2, 2))
kx = x0 + 0.75
ax.add_patch(Polygon(plus(kx, 2.3, 0.07, 0.2), closed=True, fc="#dbe8f8", ec=fs.BLUE, lw=0.8, zorder=3))
ax.text(kx + 0.35, 2.3, "own group", ha="left", va="center", fontsize=8.5, color=INK)
ax.add_patch(Polygon(plus(kx, 1.7, 0.07, 0.2), closed=True, fc="none", ec=SLATE, lw=0.8, ls=(0, (2, 1.4)),
                     zorder=3))
ax.text(kx + 0.35, 1.7, "neighbour's group", ha="left", va="center", fontsize=8.5, color=INK)

x0 = card(ax, 1, "Scale-free network", "")
cx, cy = x0 + CARD_W / 2 - 0.15, 5.15
hub = np.array([cx - 0.85, cy + 0.15])
low = np.array([cx + 1.7, cy - 0.25])
ang = np.radians([40, 85, 130, 175, 220, 265, 310])
ring_pts = [hub + 1.3 * np.array([np.cos(a), np.sin(a)]) for a in ang]
shared = low + np.array([-1.0, 0.12])
low_pts = [low + 1.0 * np.array([np.cos(a), np.sin(a)]) for a in np.radians([65, 5, -55])]
ax.add_patch(Circle(tuple(hub), 1.82, fc="#dbe8f8", ec=fs.BLUE, lw=1.0, zorder=1.6))
ax.add_patch(Circle(tuple(low), 1.3, fc="none", ec=SLATE, lw=1.0, ls=(0, (3, 2)), zorder=2.6))
extra = [(ring_pts[1], ring_pts[2]), (ring_pts[5], ring_pts[6]), (ring_pts[0], low_pts[0]), (ring_pts[6], shared)]
for p in ring_pts + [shared]:
    ax.plot([hub[0], p[0]], [hub[1], p[1]], color="#8f98a5", lw=1.0, zorder=2)
for p in low_pts + [shared]:
    ax.plot([low[0], p[0]], [low[1], p[1]], color="#8f98a5", lw=1.0, zorder=2)
for p, q in extra:
    ax.plot([p[0], q[0]], [p[1], q[1]], color=EDGE, lw=0.8, zorder=2)
for p, code in zip(ring_pts, "AAOANAO"):
    node(ax, p[0], p[1], code, r=0.19)
node(ax, shared[0], shared[1], "A", r=0.19)
for p, code in zip(low_pts, "OGN"):
    node(ax, p[0], p[1], code, r=0.19)
node(ax, hub[0], hub[1], "A", r=0.42)
node(ax, low[0], low[1], "N", r=0.27)
kx = x0 + 0.75
ax.add_patch(Circle((kx, 2.3), 0.19, fc="#dbe8f8", ec=fs.BLUE, lw=0.8, zorder=3))
ax.text(kx + 0.35, 2.3, "hub's group", ha="left", va="center", fontsize=8.5, color=INK)
ax.add_patch(Circle((kx, 1.7), 0.19, fc="none", ec=SLATE, lw=0.8, ls=(0, (2, 1.4)), zorder=3))
ax.text(kx + 0.35, 1.7, "smaller group", ha="left", va="center", fontsize=8.5, color=INK)

x0 = card(ax, 2, "Incentives and imitation", "")
building(ax, x0 + 0.75, 7.55, 0.55)
ax.text(x0 + 1.3, 7.8, "budget", ha="left", va="center", fontsize=8.5, color=INK)
bx, by, bw, bh = x0 + 0.45, 6.15, CARD_W - 0.9, 0.5
split = 0.4
rbox(ax, bx, by, bw * split, bh, "#cfe9db", GREEN, r=0.12, lw=0.8, z=3)
rbox(ax, bx + bw * split, by, bw * (1 - split), bh, "#d5dbe6", SLATE, r=0.12, lw=0.8, z=3)
ax.add_patch(Circle((bx + bw * split, by + bh / 2), 0.2, fc="white", ec=SLATE, lw=1.1, zorder=5))
ax.add_patch(FancyArrowPatch((bx + bw * split - 0.7, by + bh + 0.28), (bx + bw * split + 0.7, by + bh + 0.28),
                             arrowstyle="<|-|>", mutation_scale=7, color=SLATE, lw=0.9, zorder=5))
ax.text(bx + bw * split + 0.85, by + bh + 0.28, "varied", ha="left", va="center", fontsize=8,
        color=SLATE)
ax.text(bx + bw * split / 2, by - 0.45, "participation", ha="center", va="center", fontsize=8.5, color=GREEN,
        weight="bold", linespacing=1.15)
ax.text(bx + bw * split + bw * (1 - split) / 2, by - 0.45, "compliance", ha="center",
        va="center", fontsize=8.5, color=SLATE, weight="bold", linespacing=1.15)
ax.plot([x0 + 0.45, x0 + CARD_W - 0.45], [5.15, 5.15], color=LINE, lw=0.8)
px1, px2, py = x0 + 1.75, x0 + 4.8, 2.75
person(ax, px1, py, 0.95, COL["A"])
top = person(ax, px2, py, 0.95, COL["O"])
for k in range(3):
    coin(ax, px1 - 0.2 + 0.2 * k, py + 1.55 + (0.12 if k == 1 else 0.0))
coin(ax, px2, py + 1.55)
ax.add_patch(FancyArrowPatch((px1 + 0.55, py + 0.75), (px2 - 0.55, py + 0.75), arrowstyle="-|>", mutation_scale=10,
                             color=SLATE, lw=1.2, connectionstyle="arc3,rad=-0.25", zorder=5))
ax.text((px1 + px2) / 2, py + 1.55, "copies", ha="center", va="center", fontsize=8.5, color=SLATE,
        weight="bold")
ax.text(px1, py - 0.3, "earns more", ha="center", va="top", fontsize=8.5, color=SOFT, linespacing=1.15)
ax.text(px2, py - 0.3, "earns less", ha="center", va="top", fontsize=8.5, color=SOFT, linespacing=1.15)

legend = [("A", "Committed cooperator"), ("O", "Violator"), ("N", "Defector"), ("G", "Other strategies")]
r = fig.canvas.get_renderer()
lx = 3.6
for code, name in legend:
    node(ax, lx, 0.47, code, r=0.17)
    t = ax.text(lx + 0.32, 0.47, name, ha="left", va="center", fontsize=8.5, color=INK)
    lx = t.get_window_extent(r).transformed(ax.transData.inverted()).x1 + 0.9

fig.savefig(OUT, dpi=300)
fs.to_rgb(OUT)
print(OUT)
