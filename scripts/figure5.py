"""Figure 5. Compare the published plot with the logged Stage II run."""

from io import BytesIO
import re
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, DecodedStreamObject, DictionaryObject
from inputs import ema

# Coordinates, palette, fonts and line weights are taken from the figure's native PDF space.
colors = ["#C6534B", "#5A9A62", "#4E73D8"]
stages = ["Intuition", "Verification", "Reflection"]
STYLE = {
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.linewidth": 1.1,
    "axes.edgecolor": "#303030",
    "axes.axisbelow": True,
    "path.simplify": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
}
fig_width, fig_height = 881.04125, 347.904125
W, H = 928.0, 864.0
L = (W - fig_width) / 2
y_top = H - 48 - fig_height
y_bot = 68.0
ink = "#152639"
light = "#43556A"


def font_label(fig, x, y, s, size, fg=ink, weight="normal", ha="left"):
    fig.text(
        x / W,
        y / H,
        s,
        fontsize=size,
        color=fg,
        weight=weight,
        ha=ha,
        va="center",
        fontfamily="DejaVu Sans",
    )


def rule(fig, y):
    fig.add_artist(
        Line2D(
            [32 / W, (W - 32) / W],
            [y / H, y / H],
            transform=fig.transFigure,
            color="#BFCCD6",
            lw=0.75,
        )
    )


def plot_pair(fig, x, y, series):
    for j in [0, 1]:
        left = L + [58.45, 495.13][j]
        bottom = y_bot + 39.496875
        ax = fig.add_axes([left / W, bottom / H, 378.71125 / W, 266.6885 / H])
        ax.set_xlim(0, 520)
        ax.set_xticks(np.arange(0, 501, 100))
        ax.grid(True, lw=0.9, ls=":", color="#b0b0b0", alpha=0.5)
        ax.tick_params(which="major", labelsize=10, width=0.8, length=3.5, pad=3.5)
        if not j:
            ax.set_ylim(0.28, 0.58)
            ax.set_yticks([0.3, 0.375, 0.45, 0.525])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        else:
            ax.set_ylim(-0.05, 0.60)
            ax.set_yticks([0, 0.2, 0.4])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_ylabel(["Accuracy", "Reward Score"][j], fontsize=12, labelpad=4)
        ax.set_xlabel("SwanLab Step", fontsize=12, labelpad=4)
        t = [
            "(a) Stage-wise Accuracy Trends\n(Training Dynamics)",
            "(b) Stage-wise Accuracy Rewards\n(Reward Dynamics)",
        ][j]
        ax.set_title(t, fontsize=14, fontweight="bold", pad=8, linespacing=1.04)
        for c in range(3):
            ax.plot(
                x[:521],
                y[:521, j * 3 + c],
                color=colors[c],
                lw=0.9,
                alpha=0.20,
                solid_capstyle="projecting",
                solid_joinstyle="round",
            )
        for c in range(3):
            vals = series[:521, j * 3 + c]
            ax.plot(
                x[:521],
                vals,
                c=colors[c],
                lw=2.5,
                solid_capstyle="projecting",
                solid_joinstyle="round",
                label="$y_{" + str(c + 1) + "}$ (" + stages[c] + ")",
            )
            ax.plot(
                520,
                vals[-1],
                "o",
                color=colors[c],
                markersize=np.sqrt(22),
                markeredgewidth=1,
                zorder=4,
            )
        leg = ax.legend(
            loc="upper left",
            fontsize=8.2,
            framealpha=0.95,
            borderaxespad=0.35,
            borderpad=0.4,
            handlelength=1.8,
            labelspacing=0.25,
            handletextpad=0.45,
        )
        leg.get_frame().set_edgecolor("#cccccc")


def background(x, y, series):
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    font_label(fig, 32, H - 25, "Reflect-R1   /   Published Figure 5", 16, weight="bold")
    font_label(
        fig,
        W - 32,
        H - 25,
        "ECCV 2026     ·     Page 13     ·     Original PDF artwork",
        10.7,
        light,
        ha="right",
    )
    rule(fig, H - 40)
    font_label(fig, 32, 442, "SwanLab   /   Run 9sboe0", 16, weight="bold")

    font_label(
        fig,
        W - 32,
        442,
        "Dashboard smoothing     ·     Time Weighted EMA 0.99",
        10.7,
        light,
        ha="right",
    )
    rule(fig, 427)
    plot_pair(fig, x, y, series)
    rule(fig, 58)
    font_label(
        fig,
        32,
        45,
        "Lower row uses SwanLab dashboard smoothing (TWEMA 0.99, public run e4ztcqsehzhn31uscil83, source 9sboe0). Shown here are steps 0–520 of 707.",
        10.15,
        light,
    )
    font_label(
        fig,
        32,
        29,
        "Axes match published Figure 5 for direct visual comparison and clip some raw spikes.",
        10.15,
        light,
    )
    font_label(
        fig,
        32,
        13,
        "Gray labels quote the published figure. The log alone cannot establish the cause of the dip, and verification reward also declines at times.",
        10.15,
        light,
    )
    stream = BytesIO()
    fig.savefig(stream, format="pdf", facecolor="white")
    plt.close(fig)
    stream.seek(0)
    return PdfReader(stream).pages[0]


def callouts(original, screen):
    # Copy the two published labels verbatim for comparison. Keep their baselines
    # and rotate the vectors from the original bases to the measured points.
    contents = original.get_data().decode("latin1")
    chunks = []
    arrow_data = [
        ((229.133868, 101.6403045), (247.1982, 137.718141), 255, 1),
        ((722.7332805, 117.638521), (777.35522, 93.248182), 377, 4),
    ]
    for i, m in enumerate(
        re.finditer(r"/A5 gs 1 J 0.5019607843 g 1 j 1 w 0.5019607843 G 0.5019607843 g\s+", contents)
    ):
        base, tip, step, metric = arrow_data[i]
        anchor = complex(*base)
        target = complex(
            [58.45, 495.13][i] + 378.71125 * step / 520,
            39.496875 + (screen[step, metric] - [0.28, -0.05][i]) * 266.6885 / [0.30, 0.65][i],
        )
        z = (target - anchor) / (complex(*tip) - anchor)

        def rot(pt):
            p = anchor + (complex(float(pt.group(1)), float(pt.group(2))) - anchor) * z
            return f"{p.real:.8f} {p.imag:.8f}"

        arrowend = contents.index("\nh\n\nB", m.end())
        txtend = contents.index("0 g 0 G 0 g", arrowend)
        poly = re.sub(r"([\d.]+) ([\d.]+)", rot, contents[m.end() : arrowend])
        assert f"{target.real:.8f} {target.imag:.8f}" in poly
        lettering = contents[arrowend:txtend]
        assert " re " not in lettering and lettering.count("BT") == 2
        chunks.append("q\n" + m.group() + poly + lettering + "\nQ\n")
    assert len(chunks) == 2
    return "".join(chunks).encode("latin1")


def draw(original, data, path):
    # Dashboard step 0 corresponds to global training step 1.
    x = data[:, 0] - 1
    y = data[:, 1:]
    screen = ema(y, np.sqrt(0.99))
    bg = background(x, y, screen)
    wr = PdfWriter()
    page = wr.add_page(bg)
    published = original.clone(wr)
    ref = published.indirect_reference
    ob = DecodedStreamObject()
    for key in ["/Type", "/Subtype", "/FormType", "/BBox", "/Resources"]:
        ob[NameObject(key)] = published[key]
    ob.set_data(callouts(original, screen))
    res = page["/Resources"]
    if "/XObject" not in res:
        res[NameObject("/XObject")] = DictionaryObject()
    res["/XObject"][NameObject("/PublishedFig5")] = ref
    res["/XObject"][NameObject("/MeasuredNotes")] = wr._add_object(ob.flate_encode())
    draw = DecodedStreamObject()
    draw.set_data(
        b"q\n"
        + page.get_contents().get_data()
        + f"\nQ\nq 1 0 0 1 {L:.8f} {y_top:.8f} cm /PublishedFig5 Do Q\nq 1 0 0 1 {L:.8f} {y_bot:.8f} cm /MeasuredNotes Do Q\n".encode()
    )
    page[NameObject("/Contents")] = wr._add_object(draw.flate_encode())
    wr.add_metadata(
        {
            "/Title": "Reflect-R1 | Figure 5 comparison",
            "/Subject": "SwanLab run 9sboe0, screen steps 0 through 520. Gray callouts repeat the published wording.",
        }
    )
    wr.write(path)
