"""Tests for the inspection API."""

from __future__ import annotations

import io
import json
import logging
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mvtec_defect.serving import images
from mvtec_defect.serving.app import create_app
from mvtec_defect.serving.settings import Settings

KEY = "a-test-key-with-enough-characters"


def png(gray: int, size: tuple[int, int] = (300, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (gray, gray, gray)).save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client: TestClient, data: bytes, path: str = "bottle", **options):
    return client.post(
        f"/v1/inspect/{path}", files={"file": ("x.png", data)}, **options
    )


@pytest.fixture
def client(models_dir: Path) -> Iterator[TestClient]:
    with TestClient(create_app(Settings(models_dir=models_dir, drift_window=20))) as c:
        yield c


def metric(client: TestClient, line_start: str) -> float:
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(line_start):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{line_start} not found")


@pytest.mark.parametrize(("gray", "defective"), [(20, False), (230, True)])
def test_inspect_returns_the_decision(
    client: TestClient, gray: int, defective: bool
) -> None:
    response = upload(client, png(gray))

    assert response.status_code == 200
    body = response.json()
    assert body["is_defective"] is defective
    assert body["score"] == pytest.approx(gray / 255, abs=0.001)
    assert body["category"] == "bottle"
    assert len(body["model_version"]) == 12


def test_grayscale_images_are_accepted(client: TestClient) -> None:
    buffer = io.BytesIO()
    Image.new("L", (100, 100), 30).save(buffer, format="PNG")

    assert upload(client, buffer.getvalue()).status_code == 200


def test_heatmap_has_the_size_of_the_upload_and_marks_the_defect(
    client: TestClient,
) -> None:
    picture = np.zeros((200, 300, 3), np.uint8)
    picture[:, 150:] = 255
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")

    response = upload(client, buffer.getvalue(), "bottle/heatmap")

    assert response.headers["content-type"] == "image/png"
    result = np.asarray(Image.open(io.BytesIO(response.content)))
    assert result.shape == (200, 300, 3)
    assert tuple(result[100, 20]) == (0, 0, 0)
    red, green, _ = result[100, 280]
    assert red > 2 * green


@pytest.mark.parametrize(
    ("data", "path", "status"),
    [
        (b"not an image", "bottle", 422),
        (b"", "bottle", 422),
        (png(20)[:60], "bottle", 422),
        (png(20), "banana", 404),
    ],
)
def test_bad_requests_get_a_clear_status(
    client: TestClient, data: bytes, path: str, status: int
) -> None:
    assert upload(client, data, path).status_code == status


def test_gif_is_rejected_although_pillow_can_read_it(client: TestClient) -> None:
    buffer = io.BytesIO()
    Image.new("L", (10, 10)).save(buffer, format="GIF")

    assert upload(client, buffer.getvalue()).status_code == 422


def test_images_with_too_many_pixels_are_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(images, "MAX_PIXELS", 100)

    assert upload(client, png(20)).status_code == 422


def test_upload_limits(models_dir: Path) -> None:
    settings = Settings(models_dir=models_dir, max_upload_bytes=1000)
    with TestClient(create_app(settings)) as client:
        assert upload(client, b"x" * 1001).status_code == 413  # checked by the endpoint
        assert upload(client, b"x" * 200_000).status_code == 413  # before reading it
        chunked = client.post("/v1/inspect/bottle", content=iter([b"x"]))
        assert chunked.status_code == 411


def test_api_key(models_dir: Path) -> None:
    with TestClient(create_app(Settings(models_dir=models_dir, api_key=KEY))) as client:
        assert upload(client, png(20)).status_code == 401
        assert (
            upload(client, png(20), headers={"X-API-Key": "wrong"}).status_code == 401
        )
        assert upload(client, png(20), headers={"X-API-Key": KEY}).status_code == 200
        assert client.get("/v1/models").status_code == 401
        assert client.get("/health/ready").status_code == 200


def test_busy_service_answers_503(models_dir: Path) -> None:
    settings = Settings(
        models_dir=models_dir, max_parallel_requests=1, queue_timeout_seconds=0
    )
    with TestClient(create_app(settings)) as client:
        model = client.app.state.inspector.models["bottle"]
        started, finish = threading.Event(), threading.Event()
        original = model.predict

        def slow(image):
            started.set()
            finish.wait(10)
            return original(image)

        model.predict = slow
        first: list[int] = []
        thread = threading.Thread(
            target=lambda: first.append(upload(client, png(20)).status_code)
        )
        thread.start()
        assert started.wait(10)
        second = upload(client, png(20))
        finish.set()
        thread.join(10)

        assert second.status_code == 503
        assert second.headers["retry-after"] == "1"
        assert first == [200]
        assert upload(client, png(20)).status_code == 200  # the slot is free again


def test_metrics_count_results_and_errors(client: TestClient) -> None:
    upload(client, png(20))
    upload(client, png(230))
    upload(client, b"broken")

    prefix = 'defect_predictions_total{category="bottle",result='
    assert metric(client, prefix + '"good"') == 1
    assert metric(client, prefix + '"defective"') == 1
    assert metric(client, 'defect_rejected_requests_total{reason="invalid_image"}') == 1


def test_drift_appears_after_enough_unusual_images(client: TestClient) -> None:
    name = 'defect_drift_score{category="bottle",statistic="brightness"}'
    for _ in range(19):
        upload(client, png(120))
    assert name not in client.get("/metrics").text

    upload(client, png(120))
    assert metric(client, name) > 1


def test_each_prediction_is_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="mvtec_defect.serving"):
        body = upload(client, png(20)).json()

    entry = json.loads(caplog.records[-1].message)
    assert entry["request_id"] == body["request_id"]
    assert entry["result"] == "good"


def test_models_endpoint(client: TestClient) -> None:
    body = client.get("/v1/models").json()

    assert [model["category"] for model in body] == ["bottle", "screw"]
