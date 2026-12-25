"""Contract and error-handling tests for the FastAPI tracking service."""

from __future__ import annotations

import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from service import app as app_module
from service.jobs import JobManager
from service.validation import ValidationError


@pytest.fixture()
def client():
    """Provide a TestClient with a mocked detector and clean worker lifecycle."""
    jm = JobManager(detector=object())
    app_module._detector = object()
    app_module._jobs = jm
    try:
        # Call without entering lifespan so no ONNX model is loaded during contract tests.
        yield TestClient(app_module.app)
    finally:
        jm.shutdown()
        app_module._detector = None
        app_module._jobs = None


def test_health_returns_version_and_ready(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert "tracker_version" in body
    assert body["model_loaded"] is True


def test_track_rejects_wrong_file_type(client: TestClient) -> None:
    res = client.post(
        "/track",
        files={"file": ("notes.txt", io.BytesIO(b"not a video"), "text/plain")},
    )
    assert res.status_code == 400
    assert res.json()["error"] == "unsupported_file_type"


def test_track_rejects_empty_mp4(client: TestClient) -> None:
    res = client.post(
        "/track",
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
    )
    assert res.status_code == 400
    assert res.json()["error"] == "empty_file"


def test_unknown_job_id_returns_404(client: TestClient) -> None:
    res = client.get("/track/does-not-exist")
    assert res.status_code == 404
    assert res.json()["error"] == "job_not_found"


def test_track_rejects_corrupt_video_via_ffprobe(client: TestClient) -> None:
    with patch.object(
        app_module,
        "probe_video",
        side_effect=ValidationError("corrupt_video", "Uploaded file is corrupt."),
    ):
        res = client.post(
            "/track",
            files={"file": ("bad.mp4", io.BytesIO(b"garbage bytes"), "video/mp4")},
        )
    assert res.status_code == 400
    assert res.json()["error"] == "corrupt_video"
