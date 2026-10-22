"""The bridge-crack demo: the endpoint refuses cleanly without the model, and the band rule is monotone."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from raasta.api.app import create_app
from raasta.core.config import default_config_dir, load_config
from raasta.models.bridge_crack import band

WEIGHTS = Path(__file__).resolve().parents[2] / "data" / "weights" / "bridge_crack.onnx"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path, load_config(default_config_dir()), []))


def test_without_the_model_the_demo_says_so(client: TestClient) -> None:
    assert client.get("/bridge/config").json()["available"] is False
    r = client.post("/bridge/analyse", files={"photo": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 503


def test_rejects_other_file_types(client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "bridge_crack.onnx").write_bytes(b"x")
    r = client.post("/bridge/analyse", files={"photo": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 400


def test_band_rises_with_the_crack_share() -> None:
    labels = [band(s) for s in (0.0, 0.5, 2.0, 10.0)]
    assert labels == ["no visible cracking", "light", "moderate", "heavy"]


@pytest.mark.skipif(not WEIGHTS.exists(), reason="the bridge-crack weights are not installed")
def test_marks_cracks_on_a_photo(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from raasta.models.bridge_crack import analyse

    img = np.full((200, 300, 3), 150, np.uint8)
    cv2.line(img, (20, 20), (280, 180), (30, 30, 30), 3)
    cv2.imwrite(str(tmp_path / "in.jpg"), img)
    out = analyse(tmp_path / "in.jpg", tmp_path / "out.png", WEIGHTS)
    assert (
        (tmp_path / "out.png").is_file()
        and out["width"] == 300
        and 0 <= out["crack_share_pct"] <= 100
    )
