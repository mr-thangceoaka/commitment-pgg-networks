import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

COL_W, WIDE_W = 3.4, 7.0

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BAND = "#f3e3c3"
ORD5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
SEQ = ["#f7f9fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
       "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seqblue", SEQ)

STRAT_COL = {"ACD": BLUE, "ADD": ORANGE, "NDD": "#3b3a37"}
OTHER_COL = "#d6d4ce"
NAMES = ["NDD", "NDC", "NCD", "NCC", "ADD", "ADC", "ACD", "ACC"]


BOX = False
CYCLE_BG = "#f6edda"
LOST_BG = "#e9e9e9"


_ORIG = {}


def _scaled(fn, s):
    def wrap(*a, **kw):
        if "figsize" in kw and kw["figsize"] is not None:
            w, h = kw["figsize"]
            kw["figsize"] = (w * s, h * s)
        return fn(*a, **kw)
    return wrap


def setup(box=False, scale=1.0):
    global BOX
    BOX = box
    if scale != 1.0:
        _ORIG.setdefault("subplots", plt.subplots)
        _ORIG.setdefault("figure", plt.figure)
        plt.subplots = _scaled(_ORIG["subplots"], scale)
        plt.figure = _scaled(_ORIG["figure"], scale)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8.5, "axes.titlesize": 8.5, "axes.titleweight": "normal",
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "lines.markersize": 4,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "figure.dpi": 100, "savefig.dpi": 300,
        "mathtext.fontset": "dejavusans",
    })
    if box:
        plt.rcParams.update({
            "axes.spines.top": True, "axes.spines.right": True,
            "xtick.direction": "in", "ytick.direction": "in",
            "xtick.top": True, "ytick.right": True,
            "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
            "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
            "xtick.major.size": 3.5, "ytick.major.size": 3.5,
            "lines.linewidth": 1.2, "lines.markersize": 3.5,
        })
    if scale != 1.0:
        global SNUG
        SNUG = True
        plt.rcParams.update({
            "font.family": "Arial", "font.weight": "bold", "axes.labelweight": "bold",
            "mathtext.fontset": "custom", "mathtext.rm": "Arial:bold",
            "mathtext.it": "Arial:italic:bold", "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
            "figure.labelweight": "bold", "figure.labelsize": 8.5, "axes.titleweight": "bold",
            "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
            "xtick.major.size": 3.5, "ytick.major.size": 3.5,
            "lines.linewidth": 1.8, "lines.markersize": 3.5,
        })


def ygrid(ax):
    if BOX:
        return
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def title(ax, text):
    import re
    m = re.match(r"\((\w)\)\s*(.*)", text)
    letter, rest = (m.group(1).upper(), m.group(2)) if m else ("", text)
    ax.text(-0.02, 1.07, letter, transform=ax.transAxes, fontsize=11, weight="bold", ha="right", va="bottom")
    ax.text(0.02, 1.07, rest, transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")


FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def to_rgb(path):
    from PIL import Image
    im = Image.open(path)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.convert("RGBA").split()[3])
        bg.save(path, optimize=True)


SNUG = False


def snug_y(fig, pad=0.02):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y0 = min(ax.get_tightbbox(r).y0 for ax in fig.axes if ax.get_visible())
    return fig.transFigure.inverted().transform((0, y0))[1] - pad


def legend_below(fig, handles, labels, ncol, x=0.5, **kw):
    y = snug_y(fig) if SNUG else 0.0
    opts = dict(loc="upper center", ncol=ncol, bbox_to_anchor=(x, y), frameon=False, handlelength=1.8,
                columnspacing=1.8)
    opts.update(kw)
    return fig.legend(handles, labels, **opts)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    to_rgb(path)
    plt.close(fig)
    print("saved", name)


def strategy_image(cfg, L):
    from matplotlib.colors import to_rgb
    img = np.empty((L * L, 3))
    img[:] = to_rgb(OTHER_COL)
    for s, c in ((6, STRAT_COL["ACD"]), (4, STRAT_COL["ADD"]), (0, STRAT_COL["NDD"])):
        img[np.asarray(cfg) == s] = to_rgb(c)
    return img.reshape(L, L, 3)


def text_on(value, vmax=1.0):
    return "white" if value / vmax > 0.55 else INK
