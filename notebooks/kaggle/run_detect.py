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


HF = Path("/kaggle/working/hf")
HF_BASE = "https://huggingface.co/datasets/addu1209/indian-road-dataset/resolve/main/data/"


def prefetch_hftar(frames) -> None:  # type: ignore[no-untyped-def]
    """Frames given as ``hftar:<shard file>/<member>`` (keyframes in a Hugging Face WebDataset): stream each shard
    once and keep only the members the bundle lists."""
    import tarfile

    wanted: dict[str, set[str]] = {}
    for u in frames["url"]:
        if u.startswith("hftar:"):
            shard, member = u[len("hftar:") :].split("/", 1)
            wanted.setdefault(shard, set()).add(member)
    HF.mkdir(parents=True, exist_ok=True)
    for shard, members in sorted(wanted.items()):
        for _attempt in range(4):
            try:
                with client.stream("GET", HF_BASE + shard) as r:
                    r.raise_for_status()
                    with tarfile.open(fileobj=_Stream(r), mode="r|") as tf:
                        for m in tf:
                            name = Path(m.name).name
                            if name in members:
                                (HF / name).write_bytes(tf.extractfile(m).read())  # type: ignore[union-attr]
                break
            except Exception as exc:
                print("retry", shard, repr(exc), flush=True)
        print("shard", shard, flush=True)


class _Stream:
    def __init__(self, r) -> None:  # type: ignore[no-untyped-def]
        self.it, self.buf = r.iter_bytes(1 << 20), b""

    def read(self, n: int = -1) -> bytes:
        while n < 0 or len(self.buf) < n:
            try:
                self.buf += next(self.it)
            except StopIteration:
                break
        out, self.buf = (self.buf, b"") if n < 0 else (self.buf[:n], self.buf[n:])
        return out


def get(url: str) -> bytes:
    if url.startswith("hftar:"):
        return (HF / url.split("/", 1)[1]).read_bytes()
    r = client.get(url)
    r.raise_for_status()
    return r.content


try:
    bm = json.loads((BUNDLE / "bundle_manifest.json").read_text())
    has_c = "C" in bm["weights"]
    import pandas as pd

    prefetch_hftar(pd.read_parquet(BUNDLE / "frames.parquet"))
    m = run_job(
        BUNDLE,
        load_config(CODE / "configs"),
        OUT,
        get=get,
        detector_sizes=None,  # every configured detector (A, B and the supplements) at its own size
        band_roles=(),  # band tiles were rejected (ADR-016 addendum 2: they pick up vehicle tyres)
        classify=has_c,
        privacy_from_coco=bm.get("privacy_from_coco"),
        privacy_engine="coco_person_vehicle"
        if bm.get("privacy_from_coco")
        else "mapillary_source_only",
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
    shutil.rmtree(HF, ignore_errors=True)
