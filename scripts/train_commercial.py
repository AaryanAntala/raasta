"""Train, register and judge the commercial models in one queue (commercial rebuild plan).

Every model is trained on the local GPU, one after another; after each one the ONNX export is written into
configs/models.yaml (``raasta train register``: files, sha256, validation best-F1 thresholds). A failed step is
logged and the queue moves on to the next model; the summary at the end lists every step's outcome. Comparisons with
the retired YOLOv8 models are separate (``raasta eval contest``).

    uv run python scripts/train_commercial.py            # every step
    uv run python scripts/train_commercial.py --only signs barrier

Model A's training is run separately (``raasta train rfdetr``, Contest 1); ``model_a`` here finalises its best
checkpoint (``--finalize-from``) and registers it. Logs: ``data/weights/_queue/<step>.log``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

DS = "data/datasets"
CV = f"{DS}/commercial_v1"
W = "data/weights"


def rfdetr(
    data: str,
    out: str,
    run: str,
    variant: str,
    res: int,
    epochs: int,
    batch: int,
    accum: int,
    patience: int,
    role: str,
    extra_sets: tuple[str, ...] = (),
) -> list[str]:
    cmd = [
        "train",
        "rfdetr",
        "--data",
        data,
        "--out",
        out,
        "--run",
        run,
        "--variant",
        variant,
        "--resolution",
        str(res),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch),
        "--grad-accum",
        str(accum),
        "--patience",
        str(patience),
        "--workers",
        "2",
        "--thresholds-of",
        role,
    ]
    for e in extra_sets:
        cmd += ["--eval-set", e]
    return cmd


def register(role: str, out: str, run: str) -> list[str]:
    return ["train", "register", "--role", role, "--out", out, "--run", run]


A_OUT, A_RUN = f"{W}/model_a_rfdetr_s", "model_a_rfdetr_s_v1"
STEPS: dict[str, list[list[str]]] = {
    "model_a": [
        [
            *rfdetr(f"{DS}/model_a_v3/all/model_a", A_OUT, A_RUN, "small", 640, 40, 4, 4, 10, "A"),
            "--finalize-from",
            f"{A_OUT}/runs/{A_RUN}/checkpoint_best_total.pth",
        ],
        register("A", A_OUT, A_RUN),
    ],
    "markings": [
        [
            *rfdetr(
                f"{CV}/markings",
                f"{W}/markings",
                "markings_rfdetr_s_v1",
                "small",
                640,
                25,
                4,
                4,
                8,
                "markings",
            ),
            "--finalize-from",
            f"{W}/markings/runs/markings_rfdetr_s_v1/checkpoint_best_ema.pth",
        ],
        register("markings", f"{W}/markings", "markings_rfdetr_s_v1"),
    ],
    "signs": [
        rfdetr(
            f"{CV}/mly_signs", f"{W}/signs", "signs_rfdetr_m_v1", "medium", 1024, 6, 1, 16, 3, "B"
        ),
        register("B", f"{W}/signs", "signs_rfdetr_m_v1"),
    ],
    "barrier": [
        rfdetr(
            f"{CV}/mly_barrier",
            f"{W}/barrier",
            "barrier_rfdetr_s_v1",
            "small",
            640,
            8,
            4,
            4,
            3,
            "barrier",
        ),
        register("barrier", f"{W}/barrier", "barrier_rfdetr_s_v1"),
    ],
    "delineator": [
        rfdetr(
            f"{CV}/delineator",
            f"{W}/delineator",
            "delineator_rfdetr_s_v1",
            "small",
            1024,
            10,
            1,
            16,
            3,
            "delineator",
        ),
        register("delineator", f"{W}/delineator", "delineator_rfdetr_s_v1"),
    ],
    "sign_types": [
        [
            "train",
            "classifier",
            "--root",
            f"{CV}/sign_types_mly",
            "--root",
            f"{CV}/sign_types_synthetic",
            "--out",
            f"{W}/classifier_c",
            "--run",
            "classifier_c_dinov2_v1",
            "--epochs",
            "40",
        ],
        register("C", f"{W}/classifier_c", "classifier_c_dinov2_v1"),
    ],
}


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (the request ends with the process; closing the lid still
    sleeps). A sleeping laptop pauses training for hours."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)  # type: ignore[attr-defined]


def main() -> None:
    keep_awake()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS))
    a = ap.parse_args()
    exe = str(Path(sys.executable).with_name("raasta.exe" if sys.platform == "win32" else "raasta"))
    logs = Path(W) / "_queue"
    logs.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}
    for name in a.only:
        for k, cmd in enumerate(STEPS[name]):
            step = f"{name}.{k}.{cmd[0]}-{cmd[1]}"
            t0 = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] {step}: {' '.join(cmd)}", flush=True)
            with (logs / f"{step}.log").open("w", encoding="utf-8") as log:
                code = subprocess.run([exe, *cmd], stdout=log, stderr=subprocess.STDOUT).returncode
            summary[step] = {"exit": code, "minutes": round((time.time() - t0) / 60, 1)}
            print(f"[{time.strftime('%H:%M:%S')}] {step}: exit {code}", flush=True)
            if code != 0:  # the later steps of this model need this one; go on with the next model
                break
        (logs / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
