import matplotlib.figure
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

PAD = 1.0


def _tick_labels(fig):
    every, drawn = set(), []
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tick.label1, tick.label2):
                    every.add(id(lab))
                    if lab.get_visible() and lab.get_text().strip() and lo - 1e-12 <= tick.get_loc() <= hi + 1e-12:
                        drawn.append(lab)
    return every, drawn


def _texts(fig):
    every, drawn = _tick_labels(fig)
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in every:
            continue
        out.append(t)
    return out, drawn


def _shrink(bb):
    return bb.expanded(1, 1).padded(-PAD)


def audit(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    problems = []
    texts, ticks = _texts(fig)
    boxes = [(t, _shrink(Text.get_window_extent(t, r))) for t in texts]
    tick_boxes = [(t, _shrink(t.get_window_extent(r))) for t in ticks]
    legends = [(lg, _shrink(lg.get_window_extent(r))) for ax in fig.axes if (lg := ax.get_legend())]

    def label(t):
        return repr(t.get_text()[:40])

    allb = boxes + tick_boxes
    for k, (t1, b1) in enumerate(allb):
        for t2, b2 in allb[k + 1:]:
            if b1.overlaps(b2):
                problems.append(f"text {label(t1)} overlaps text {label(t2)}")
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        axbox = ax.get_window_extent(r)
        artists = [a for a in ax.get_children() if isinstance(a, (Line2D, Rectangle, LineCollection)) and a.get_visible()]
        own_ticks = [(t, b) for t, b in tick_boxes if t.axes is ax]
        for t, b in boxes + legends + own_ticks:
            in_legend = any(t is lg for lg, _ in legends)
            if not in_legend and t.axes is not ax and t.figure is fig and t.axes is not None:
                continue
            for a in artists:
                if a is ax.patch or (isinstance(a, Rectangle) and a.get_width() == 0):
                    continue
                bb = b
                if a.get_clip_on():
                    if not axbox.overlaps(b):
                        continue
                    from matplotlib.transforms import Bbox
                    bb = Bbox.intersection(axbox, b)
                    if bb is None or bb.width <= 0 or bb.height <= 0:
                        continue
                if isinstance(a, Line2D):
                    if a.get_linestyle() in ("None", "") and a.get_marker() in ("None", None, ""):
                        continue
                    path = a.get_transform().transform_path(a.get_path())
                    if len(path.vertices) == 1 or a.get_linestyle() in ("None", ""):
                        hit = a.get_window_extent(r).overlaps(bb)
                    else:
                        hit = path.intersects_bbox(bb, filled=False) or (
                            a.get_marker() not in ("None", None, "") and a.get_window_extent(r).overlaps(bb)
                            and any(bb.contains(*v) for v in path.vertices))
                elif isinstance(a, Rectangle):
                    hit = a.get_window_extent(r).overlaps(bb)
                else:
                    hit = any(p.intersects_bbox(bb, filled=False) for p in
                              (a.get_transform().transform_path(pp) for pp in a.get_paths()))
                if hit:
                    what = "legend" if in_legend else f"text {label(t)}"
                    problems.append(f"{what} hits {type(a).__name__} in axes '{ax.get_title()[:25]}'")
                    break
    for t, b in boxes:
        for ax in fig.axes:
            if ax is t.axes:
                continue
            region = ax.get_tightbbox(r) if ax.get_label() == "<colorbar>" else ax.get_window_extent(r)
            if _shrink(region).overlaps(b) and t.axes is not None:
                problems.append(f"text {label(t)} runs into another axes '{ax.get_title()[:25]}'")
    seen = []
    for p_ in problems:
        if p_ not in seen:
            seen.append(p_)
    print(f"[audit] {name}: {'OK' if not seen else str(len(seen)) + ' problem(s)'}")
    for p_ in seen:
        print("    -", p_)
    return seen


_orig_savefig = matplotlib.figure.Figure.savefig
_audited = set()


def _savefig(self, fname, *args, **kwargs):
    key = id(self)
    if key not in _audited:
        _audited.add(key)
        audit(self, str(fname).replace("\\", "/").split("/")[-1])
    return _orig_savefig(self, fname, *args, **kwargs)


def install():
    matplotlib.figure.Figure.savefig = _savefig
