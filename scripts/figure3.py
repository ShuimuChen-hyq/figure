"""Figure 3. Plot initial-answer and arbitration accuracy from post-publication runs."""

import io
import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from pypdf import PdfReader, PdfWriter, Transformation, PageObject
from pypdf.generic import NameObject
from inputs import ema

STYLE = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "path.simplify": False,
    "font.size": 10,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
}
width, height = 852.271875, 347.904125
blue, green, red = "#4c72b0", "#55a868", "#b83232"
source_blue = "#2a5699"


def page(w, h):
    return plt.figure(figsize=(w / 72, h / 72), facecolor="white")


def raw_pdf(fig):
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="pdf",
        metadata={
            "Creator": "Matplotlib",
            "Title": "Training accuracy in two post-publication runs",
        },
    )
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf).pages[0]


def panels(starts, ends, runs_data):
    fig = page(width, height)
    for j, (x0, color) in enumerate([(52.090625, green), (469.67625, red)]):
        ax = fig.add_axes([x0 / width, 39.496875 / height, 375.395625 / width, 268.6885 / height])
        lo, hi = starts[j], ends[j]
        rows = runs_data[j][max(1, lo) - 1 : hi]
        frac = (rows[:, 0] - lo) / (hi - lo)
        np.testing.assert_allclose(frac, [(i - lo) / (hi - lo) for i in range(max(1, lo), hi + 1)])
        ymin = 0.45 if j else 0.40
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(ymin, 0.70)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(ymin, 0.7, 7 - j))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(color="#b0b0b0", alpha=0.6, linestyle=":", lw=0.8)
        ax.set_xlabel(f"Training Fraction (steps {lo}–{hi})")
        if j == 0:
            ax.set_ylabel("Accuracy")
        for k, c in enumerate([source_blue if j else blue, color]):
            ax.plot(frac, rows[:, 1 + k], color=c, lw=0.92, alpha=0.17, zorder=2)
        for k, c in enumerate([source_blue if j else blue, color]):
            ax.plot(
                frac,
                rows[:, 3 + k],
                color=c,
                lw=2.5,
                ls=["--", "-"][k],
                zorder=4 - k,
                label=(
                    [r"$y_1$ (KL-Constrained Intuition)", r"$y_3$ (Arbitration)"]
                    if j
                    else [r"$y_1$ (Intuition)", r"$y_3$ (arbitration)"]
                )[k],
            )
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, handlelength=2)
        ax.set_title(
            [
                "(a) Single-phase Training\nAll-stage Accuracy Rewards",
                "(b) Stage I Training\nAccuracy Reward at Stage 3 Only",
            ][j],
            fontsize=13.6,
            fontweight="bold",
            linespacing=1.08,
            pad=6,
        )
        assert np.allclose(ax.get_ylim(), [ymin, 0.70])
        clipped = (rows[:, 3:] < ymin) | (rows[:, 3:] > 0.70)
        assert np.array_equal(
            rows[clipped.any(axis=1), 0], [s for s in (1, 2) if j == 1 and lo <= s <= hi]
        )
    fig.canvas.draw()
    for a in fig.axes:
        for t in (a.title, a.xaxis.label, a.yaxis.label):
            if t.get_text():
                bb = t.get_window_extent(fig.canvas.get_renderer())
                assert bb.y1 <= fig.bbox.height + 0.3 and bb.x0 > -0.4 and bb.y0 > -0.4, (
                    t.get_text(),
                    bb,
                    fig.bbox,
                )
    return raw_pdf(fig)


def draw(original, data_a, data_b, path):
    """Render the historical artwork above the two measured training intervals."""
    # The left axis starts at zero. No measurement is added at step zero.
    starts, ends = (0, 1), (150, 96)
    runs_data = [np.column_stack([v, ema(v[:, 1:], 0.98)]) for v in (data_a, data_b)]
    a, b = starts
    hi, hi_b = ends
    margin = 19
    w = width + 2 * margin
    extra = height + 49
    h = height + 114 + extra
    bg = page(w, h)
    ink = "#182e44"
    muted = "#485e74"

    def label(x, y, s, size, weight="normal", align="left", color=ink):
        return bg.text(
            x / w,
            y / h,
            s,
            fontsize=size,
            family="DejaVu Sans",
            weight=weight,
            ha=align,
            va="center",
            color=color,
        )

    def rule(y):
        bg.add_artist(
            mpl.lines.Line2D(
                [margin / w, 1 - margin / w],
                [y / h, y / h],
                transform=bg.transFigure,
                color="#b1c4d4",
                lw=0.65,
            )
        )

    def heading(y, left, right):
        label(margin, y, left, 15, "bold")
        label(w - margin, y, right, 10.8, "normal", "right", muted)
        rule(y - 14.5)

    heading(
        h - 20, "Published Figure 3", "Reflect-R1    /    ECCV 2026, p. 7    /    Synthetic curves"
    )
    heading(
        h - extra - 20,
        "Post-publication experiments",
        f"(a) Steps {max(1, a)}–{hi} of 207 logged     /     (b) Steps {b}–{hi_b} of 743 logged",
    )
    rule(56)
    label(
        margin,
        40,
        "Each range maps to 0–1. No step 0 was logged. "
        + "Faint lines show raw accuracy. Bold lines show normalized EMA (0.98) from step 1.",
        10.2,
        color=muted,
    )
    note = "In (b), the first two smoothed y₁ values fall below 0.45. "
    label(
        margin,
        21,
        "Some raw batch means fall outside the axes. "
        + note
        + "SwanLab    (a) 7fackukt    (b) kuz5nmkw.",
        10.2,
        color=muted,
    )
    bg.canvas.draw()
    boxes = [t.get_window_extent(bg.canvas.get_renderer()) for t in bg.texts]
    for i, bb in enumerate(boxes):
        assert (
            bb.x0 > 0 and bb.x1 < bg.bbox.width and not any(bb.overlaps(prev) for prev in boxes[:i])
        )
    out = raw_pdf(bg)
    # Keep the reference PDF paths and the original embedded fonts intact.
    old = PageObject.create_blank_page(width=width, height=height)
    old[NameObject("/Resources")] = original["/Resources"]
    old[NameObject("/Contents")] = original
    out.merge_transformed_page(old, Transformation().translate(margin, 69 + extra))
    out.merge_transformed_page(
        panels(starts, ends, runs_data), Transformation().translate(margin, 69)
    )
    pdf = PdfWriter()
    p = pdf.add_page(out)
    p.compress_content_streams()
    pdf.add_metadata(
        {
            "/Title": "Reflect-R1 | Figure 3 | Post-publication experiments | A %d–%d, B %d–%d"
            % (a, hi, b, hi_b)
        }
    )
    pdf.write(path)
