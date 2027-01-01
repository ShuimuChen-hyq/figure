"""Public SwanLab scalars and published PDF panels used by the comparison plots."""

import csv
import hashlib
import json
from datetime import datetime
from urllib.request import Request, urlopen

import numpy as np
from pypdf import PdfReader

API = "https://api.swanlab.cn/api"
PAPER = "https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/5029.pdf"
STEP = "train/global_step"
ACC = [f"train/rewards_{s}/ACC_FOR_WANDB/mean" for s in (1, 2, 3)]
REWARD = [f"train/rewards_{s}/reflect_reward/mean" for s in (1, 2, 3)]

# Each digest covers the full array of (global step, metric values) in the
# given column order, serialized as row-major little-endian float64.
RUNS = {
    "7fackukt": (
        3,
        207,
        [STEP, ACC[0], ACC[2]],
        "e6a3fe4d756b0146c5d103caec817cf7101c72027b971a9556785dde8450c600",
    ),
    "kuz5nmkw": (
        3,
        743,
        [STEP, ACC[0], ACC[2]],
        "ca0e12e58b6556da8d5fe1b2675bc5468e76f1be81431ec3cc91abec5f20d939",
    ),
    "e4ztcqsehzhn31uscil83": (
        5,
        707,
        [STEP, *ACC, *REWARD],
        "270336023fdeb4d7a97e8aa804475b4f5383ce48daf97ff038ab665c3c7efa13",
    ),
}
ARTWORK = {
    3: (6, "0b9eb4a4b4b8e847ba3c621b2f2956397153e52921b91d35dd4890f43e0d8595"),
    5: (12, "01a6727a38bc4123d6d4032ac6cdeb085b208bbf70d78eef8cb0ace0c62a242b"),
}


def request(url, body=None):
    headers = {"User-Agent": "Reflect-R1-figure-replot/1.0"}
    if body is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    with urlopen(Request(url, data=body, headers=headers), timeout=90) as response:
        return response.read()


def download_steps(run):
    """Read the public chart data. No authentication or local SwanLab profile."""
    number, _, columns, _ = RUNS[run]
    project = f"{API}/project/hqy/Reflect-R1-Figure{number}"
    project_id = json.loads(request(project))["cuid"]
    info = json.loads(request(f"{project}/runs/{run}"))
    created = datetime.fromisoformat(info["createdAt"].replace("Z", "+00:00"))
    ref = dict(
        experimentId=info["cuid"],
        createdAt=int(created.timestamp()),
        rootProId=info["rootProId"],
        rootExpId=info["rootExpId"],
    )
    # This POST is a read-only query. Request more rows than any run contains.
    payload = dict(
        projectId=project_id,
        columns=[dict(ref, key=k) for k in columns],
        num=1500,
        xType="step",
        range=[0, 0],
    )
    data = json.loads(request(API + "/house/metrics/scalar", payload))
    traces = {t["key"]: t["metrics"] for t in data}
    index = [r["index"] for r in traces[STEP]]
    if len(set(index)) != len(index):
        raise ValueError(f"{run}: duplicate chart indices")
    rows = []
    for name in columns:
        if [r["index"] for r in traces[name]] != index:
            raise ValueError(f"{run}: unaligned series {name}")
        rows.append([r["data"] for r in traces[name]])
    return np.array(rows, dtype=float).T


def get_metrics(run, cache, offline=False):
    _, size, columns, digest = RUNS[run]
    file = cache / f"{run}.csv"
    if file.exists():
        with file.open(encoding="utf-8", newline="") as f:
            lines = csv.reader(f)
            if next(lines, None) != columns:
                raise ValueError(f"Unexpected header in {file}")
            array = np.array(list(lines), dtype=float)
    elif offline:
        raise FileNotFoundError(f"Missing offline input: {file}")
    else:
        array = download_steps(run)
    if array.shape != (size, len(columns)) or not np.array_equal(
        array[:, 0], np.arange(1, size + 1)
    ):
        raise ValueError(f"{run}: expected all {size} consecutive steps")
    if hashlib.sha256(array.astype("<f8", copy=False).tobytes()).hexdigest() != digest:
        raise ValueError(f"{run}: data differ from the series used for this comparison")
    if not file.exists():
        with file.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for row in array:
                writer.writerow([int(row[0]), *row[1:]])
    return array


def paper_panels(path, offline):
    """Locate the original Form XObjects by decoded content, not by raster crops."""
    from io import BytesIO

    body = None
    if path.exists():
        reader = PdfReader(path)
    elif offline:
        raise FileNotFoundError(f"Missing paper: {path}")
    else:
        body = request(PAPER)
        reader = PdfReader(BytesIO(body))
    panels = {}
    for fig, (index, digest) in ARTWORK.items():
        for ref in reader.pages[index]["/Resources"]["/XObject"].values():
            obj = ref.get_object()
            if obj["/Subtype"] == "/Form" and hashlib.sha256(obj.get_data()).hexdigest() == digest:
                panels[fig] = obj
                break
        if fig not in panels:
            raise ValueError(f"Figure {fig} not found. Use the ECCV paper linked in the README.")
    if body is not None:
        with path.open("xb") as f:
            f.write(body)
    return panels


def ema(values, decay):
    """Normalized EMA from the first observation, separately for each column."""
    numerator = np.zeros(values.shape[1])
    weight = 0.0
    out = np.empty_like(values, dtype=float)
    for j, row in enumerate(values):
        numerator = decay * numerator + row
        weight = decay * weight + 1
        out[j] = numerator / weight
    return out
