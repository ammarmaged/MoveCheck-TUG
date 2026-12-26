"""
tests/test_web_app.py
=====================
Smoke and API tests for the MoveCheck-TUG single-page web app (app.py).
"""

import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

import app as web_app


client = TestClient(web_app.app)


def test_index_and_health():
    res = client.get("/")
    assert res.status_code == 200
    assert "MoveCheck-TUG" in res.text
    assert "showDirectoryPicker" in res.text

    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert "model_present" in payload


def test_rejects_unsupported_file_extension():
    res = client.post(
        "/analyze",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]


def test_rejects_empty_upload():
    res = client.post(
        "/analyze",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_analyze_valid_and_download_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr(web_app, "JOBS_ROOT", tmp_path)

    fake_result = MagicMock()
    fake_result.tracking_valid = True
    fake_result.as_dict.return_value = {
        "video_name": "sample.mp4",
        "tracking_valid": True,
        "tracking_status": "VALID",
        "viewpoint_mode": "lateral",
        "viewpoint_omega": 0.72,
        "total_duration_sec": 11.2,
        "cadence_steps_per_min": 107.3,
    }

    def fake_process_video(video_path, output_dir, **kwargs):
        trial_dir = Path(output_dir) / Path(video_path).stem
        trial_dir.mkdir(parents=True, exist_ok=True)
        (trial_dir / "sample_annotated.mp4").write_bytes(b"fake-mp4-data")
        (trial_dir / "sample_report.html").write_text("<html><body>Report</body></html>", encoding="utf-8")
        (trial_dir / "sample_metrics.csv").write_text("total_duration_sec\n11.2\n", encoding="utf-8")
        (trial_dir / "sample_metrics.json").write_text('{"total_duration_sec": 11.2}', encoding="utf-8")
        return fake_result

    fake_pipeline = MagicMock()
    fake_pipeline.process_video.side_effect = fake_process_video
    monkeypatch.setattr(web_app, "_get_pipeline", lambda: fake_pipeline)
    monkeypatch.setattr(web_app, "_transcode_h264", lambda p: False)

    res = client.post(
        "/analyze",
        files={"file": ("sample.mp4", b"dummy-video-bytes", "video/mp4")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["tracking_valid"] is True
    assert data["folder_name"] == "sample"
    assert len(data["files"]) == 4

    # Individual file retrieval (inline HTML report)
    rep = client.get(data["report_url"])
    assert rep.status_code == 200
    assert "Report" in rep.text

    # ZIP archive download
    zres = client.get(data["zip_url"])
    assert zres.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zres.content)) as zf:
        names = set(zf.namelist())
        assert "sample/sample_annotated.mp4" in names
        assert "sample/sample_report.html" in names
        assert "sample/sample_metrics.csv" in names
        assert "sample/sample_metrics.json" in names
