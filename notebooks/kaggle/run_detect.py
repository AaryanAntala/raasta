"""Kaggle script: the GPU part of the pipeline for one corridor run (tasks B5, C8).

Inputs (private Kaggle datasets): the project code (`raasta-code`) and the bundle written by
`raasta gpu bundle` (frame list with download links and hashes, Model A and B weights). It downloads the frames
from Mapillary's public image links, checks every hash, blurs faces and plates if an EgoBlur Gen2 model is
attached (not yet: the founder must request the weights), runs Model A at 640 and 1280 px on the whole frame and on native-resolution tiles of the road band, Model B at
960 px, and Classifier C on every sign box when its weights are in the bundle,
and writes small result files to /kaggle/working/out. Frames are deleted at the end. Ends when done.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)


def find(pattern: str, up: int = 0) -> Path:
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(
            f"nothing matching {pattern} under /kaggle/input; is the dataset attached?"
        )
    return hit.parents[up - 1] if up else hit


CODE = find("raasta/__init__.py", 3)
sys.path.insert(0, str(CODE / "src") if (CODE / "src").exists() else str(CODE))

import httpx  # noqa: E402

from raasta.core.config import load_config  # noqa: E402
from raasta.models.batch_job import run_job  # noqa: E402

BUNDLE = find("bundle_manifest.json", 1)
OUT = Path("/kaggle/working/out")
client = httpx.Client(timeout=60, follow_redirects=True)


def get(url: str) -> bytes:
    r = client.get(url)
    r.raise_for_status()
    return r.content


try:
    has_c = "C" in json.loads((BUNDLE / "bundle_manifest.json").read_text())["weights"]
    m = run_job(
        BUNDLE,
        load_config(CODE / "configs"),
        OUT,
        get=get,
        detector_sizes={"A": [640, 1280], "B": [960]},
        band_roles=("A",),
        classify=has_c,
    )
    print(
        "job",
        {
            k: m[k]
            for k in ("n_frames", "n_downloaded", "n_detections", "privacy_engine", "seconds")
        },
        flush=True,
    )
finally:
    shutil.rmtree(OUT / "frames", ignore_errors=True)
    shutil.rmtree(OUT / "blurred", ignore_errors=True)
