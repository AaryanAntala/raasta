"""The routes of works verification, bridge monitoring and tunnel lighting on a visitor's own inputs."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from raasta.api.app import create_app
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.stages import build_registry

C = "synthetic"
REPO = Path(__file__).resolve().parents[2]
LAMPS = REPO / "data" / "weights" / "lamps" / "lamps_rfdetr_s.onnx"
TUNNEL_PHOTO = (
    REPO / "demo" / "tunnel_lighting" / "inputs" / "test_set" / "images" / "750568253755362.jpg"
)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def data_dir(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("data")
    RunManager(d, build_registry(), cfg, C).execute()
    return d


@pytest.fixture
def client(data_dir: Path, cfg: Config, tmp_path: Path) -> TestClient:
    return TestClient(create_app(data_dir, cfg, [C], metrics_dir=tmp_path / "m"))


# -- works verification ------------------------------------------------------------------------
def test_verify_a_road_against_itself_finds_nothing_done(client: TestClient) -> None:
    r = client.post("/verify", data={"before": C, "after": C, "works": "all"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (
        body["summary"]["by_verdict"]["done"] == 0
        and len(body["works"]) == body["summary"]["works"] > 0
    )
    # each work is placed on the map, along the road drawn under it
    assert len(body["line"]) >= 2 and all("lon" in w and "lat" in w for w in body["works"])
    lons = [p[0] for p in body["line"]]
    assert all(min(lons) - 0.01 <= w["lon"] <= max(lons) + 0.01 for w in body["works"])


def test_verify_a_claims_file(client: TestClient) -> None:
    claims = "work_id,treatment_code,qty,ch_from_m,side\nc1,SIGN_INSTALL,1,200,L\n"
    r = client.post("/verify", data={"before": C, "after": C, "works": "claims"},
                    files={"claims": ("bill.csv", claims.encode(), "text/csv")})  # fmt: skip
    assert r.status_code == 200, r.text
    assert [w["work_id"] for w in r.json()["works"]] == ["c1"]


def test_verify_says_what_is_wrong(client: TestClient) -> None:
    assert client.post("/verify", data={"before": "nope", "after": C}).status_code == 404
    r = client.post("/verify", data={"before": C, "after": C, "works": "claims"},
                    files={"claims": ("bill.csv", b"work_id,qty\nc1,1\n", "text/csv")})  # fmt: skip
    assert r.status_code == 400 and "treatment_code" in r.json()["detail"]
    r = client.post(
        "/verify", data={"before": C, "after": C, "works": "plan", "plan_id": "plan_nope"}
    )
    assert r.status_code == 400 and "stored plans" in r.json()["detail"]


# -- bridge monitoring -------------------------------------------------------------------------
def sensor_csv(drop: float) -> bytes:
    rng = np.random.default_rng(1)
    load = rng.uniform(50, 150, 90)
    x = load[:, None] * np.linspace(0.7, 1.2, 6)[None, :] * (1 + rng.normal(0, 0.02, (90, 6)))
    x[60:, 3] *= drop
    df = pd.DataFrame(x, columns=[f"S{i + 1}" for i in range(6)])
    df.insert(0, "time", pd.date_range("2026-01-01", periods=90, freq="D").astype(str))
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


def test_monitor_an_uploaded_table(client: TestClient) -> None:
    r = client.post("/monitor/analyse", data={"healthy_events": 40},
                    files={"table": ("readings.csv", sensor_csv(0.85), "text/csv")})  # fmt: skip
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["alarms"] and body["alarms"][0]["sensors"] == ["S4"] and len(body["events"]) == 90
    scores = body["sensor_scores"]
    assert len(scores["values"]) == 90 and "S4" in scores["sensors"]


def test_monitor_healthy_period_by_rows_or_dates(client: TestClient) -> None:
    table = ("readings.csv", sensor_csv(0.85), "text/csv")
    r = client.post("/monitor/analyse", data={"healthy_rows": "0:39"}, files={"table": table})
    assert r.status_code == 200, r.text
    assert r.json()["healthy_events"] == 40 and r.json()["alarms"][0]["sensors"] == ["S4"]
    r = client.post("/monitor/analyse", data={"healthy_from": "2026-01-01", "healthy_to": "2026-02-09"},
                    files={"table": table})  # fmt: skip
    assert r.status_code == 200, r.text
    assert r.json()["healthy_events"] == 40


def test_monitor_rejects_what_it_cannot_use(client: TestClient) -> None:
    r = client.post("/monitor/analyse", files={"table": ("x.txt", b"a", "text/plain")})
    assert r.status_code == 400
    r = client.post(
        "/monitor/analyse", files={"table": ("x.csv", b"time,S1\n1,2\n2,3\n3,4\n", "text/csv")}
    )
    assert r.status_code == 400 and "two numeric sensor" in r.json()["detail"]


# -- tunnel lighting ---------------------------------------------------------------------------
def test_tunnel_without_the_model_says_so(client: TestClient) -> None:
    assert client.get("/tunnel/config").json()["available"] is False
    r = client.post("/tunnel/photo", files={"photo": ("t.jpg", b"x", "image/jpeg")})
    assert r.status_code == 503
    assert client.get("/tunnel/jobs", params={"ids": "nope,../x"}).json() == []
    assert client.get("/tunnel/jobs/nope").status_code == 404


@pytest.mark.skipif(
    not (LAMPS.is_file() and TUNNEL_PHOTO.is_file()), reason="the tunnel lamp model is not here"
)
def test_tunnel_photo_with_the_model(data_dir: Path, cfg: Config, tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    (data_dir / "weights" / "lamps").mkdir(parents=True, exist_ok=True)
    shutil.copy(LAMPS, data_dir / "weights" / "lamps" / LAMPS.name)
    try:
        client = TestClient(create_app(data_dir, cfg, [C], metrics_dir=tmp_path / "m"))
        r = client.post(
            "/tunnel/photo", files={"photo": ("t.jpg", TUNNEL_PHOTO.read_bytes(), "image/jpeg")}
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["lit_lamps"] >= 10 and body["row_found"] and body["missing_lamps"] == 0
        assert body["image_jpg_base64"] and len(body["layers"]["lit"]) == body["lit_lamps"]
        assert body["layers"]["rows"] and len(body["layers"]["missing"]) == body["missing_lamps"]
        bad = client.post(
            "/tunnel/photo", files={"photo": ("t.jpg", b"not an image", "image/jpeg")}
        )
        assert bad.status_code == 422
    finally:
        shutil.rmtree(data_dir / "weights" / "lamps", ignore_errors=True)
