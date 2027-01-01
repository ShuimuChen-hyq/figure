"""Regenerate the two Reflect-R1 comparisons, with optional offline and pixel checks."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
import numpy as np
import pypdfium2 as pdfium
from PIL import Image

mpl.use("Agg")

import figure3
import figure5
from inputs import RUNS, get_metrics, paper_panels

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper",
        type=Path,
        help="Local ECCV 2026 PDF, otherwise retrieved from the conference site",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "build", help="Output directory (default: build/)"
    )
    parser.add_argument("--offline", action="store_true", help="Use cached CSVs and PDF only")
    parser.add_argument(
        "--verify", action="store_true", help="Compare rendered pixels with both repository PNGs"
    )
    args = parser.parse_args()
    output = args.out.resolve()
    if output == ROOT:
        parser.error("Choose an output directory other than the repository root.")
    cache = output / "inputs"
    cache.mkdir(parents=True, exist_ok=True)
    pdf_file = args.paper or cache / "paper.pdf"
    if args.paper and not pdf_file.is_file():
        parser.error(f"Cannot find --paper {pdf_file}")
    print("Checking artwork in", pdf_file)
    panels = paper_panels(pdf_file, args.offline)
    logs = {}
    for run in RUNS:
        logs[run] = get_metrics(run, cache, args.offline)
        print(f"{run}: {len(logs[run])} verified steps")
    different = False
    for num, module, source in [
        (3, figure3, [logs["7fackukt"], logs["kuz5nmkw"]]),
        (5, figure5, [logs["e4ztcqsehzhn31uscil83"]]),
    ]:
        dest = output / f"Figure{num}_comparison.pdf"
        with mpl.rc_context(module.STYLE):
            module.draw(panels[num], *source, dest)
        png = dest.with_suffix(".png")
        doc = pdfium.PdfDocument(dest)
        try:
            page = doc[0]
            zoom = 2780 / page.get_width() if num == 3 else 2.5
            page.render(scale=zoom).to_pil().save(png)
        finally:
            doc.close()
        print(f"Wrote {dest} and {png}")
        if args.verify:
            with Image.open(ROOT / png.name) as expected, Image.open(png) as actual:
                if actual.size != expected.size:
                    raise ValueError(f"{png.name}: size {actual.size}, expected {expected.size}")
                delta = np.any(
                    np.asarray(expected.convert("RGBA")) != np.asarray(actual.convert("RGBA")),
                    axis=2,
                )
                print(f"{png.name}: {delta.sum()} different pixels")
                different |= bool(delta.any())
    if different:
        sys.exit("Rendering mismatch. Check the installed dependencies and fonts.")


if __name__ == "__main__":
    main()
