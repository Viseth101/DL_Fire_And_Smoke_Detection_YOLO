"""Live sources must survive a stalled connection; video files must still end normally."""

import threading
import time

import cv2
import numpy as np
import pytest

import deploy_detector
from src.detector import LatestFrameCapture, redact_source

RUN_TIMEOUT = 15.0
FILE_FRAMES = 5


class ReachedLaterConnection(Exception):
    """Raised by the fake detector to stop the run once reconnection is proven."""


class FakeCapture:
    """Stand-in for cv2.VideoCapture; every frame is tagged with its connection number."""

    def __init__(self, connection, mode):
        self.connection = connection
        self.mode = mode  # "stall_after_3", "live" or "file"
        self.reads = 0
        self.opened = True

    def read(self):
        self.reads += 1
        if self.mode == "stall_after_3" and self.reads > 3:
            return False, None
        if self.mode == "file" and self.reads > FILE_FRAMES:
            return False, None
        if self.mode != "file":
            time.sleep(0.02)  # pace like a camera so the main loop sees frames before a stall
        return True, np.full((48, 64, 3), self.connection, dtype=np.uint8)

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return FILE_FRAMES if self.mode == "file" else 0
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48}.get(prop, 0)

    def set(self, prop, value):
        return True

    def release(self):
        self.opened = False


class FakeWriter:
    def __init__(self, *args, **kwargs):
        pass

    def write(self, frame):
        pass

    def release(self):
        pass


class FakeDetector:
    device_label = "fake"
    on_gpu = False

    def __init__(self, stop_on_connection=None):
        self.stop_on_connection = stop_on_connection
        self.seen_connections = []

    def predict(self, frame):
        connection = int(frame[0, 0, 0])
        self.seen_connections.append(connection)
        if self.stop_on_connection is not None and connection >= self.stop_on_connection:
            raise ReachedLaterConnection
        return []


@pytest.fixture
def fake_cv2(monkeypatch, tmp_path):
    """Patch capture/writer and output dirs; returns the list of opened connections."""
    connections = []

    def make_capture(source, *args, **kwargs):
        number = len(connections) + 1
        if str(source).startswith("rtsp://"):
            mode = "stall_after_3" if number == 1 else "live"
        else:
            mode = "file"
        capture = FakeCapture(number, mode)
        connections.append(capture)
        return capture

    monkeypatch.setattr(LatestFrameCapture, "STALL_SECONDS", 0.2)
    monkeypatch.setattr(LatestFrameCapture, "RETRY_DELAYS", (0.05,))
    monkeypatch.setattr(cv2, "VideoCapture", make_capture)
    monkeypatch.setattr(cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(deploy_detector, "OUTPUT_VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(deploy_detector, "SAMPLE_VIDEOS_DIR", tmp_path / "samples")
    return connections


def run_with_timeout(**kwargs):
    """Run run_deployment in a daemon thread so a hang fails the test instead of blocking it."""
    outcome = {}

    def target():
        try:
            deploy_detector.run_deployment(no_gui=True, enable_alerts=False, **kwargs)
            outcome["result"] = "returned"
        except ReachedLaterConnection:
            outcome["result"] = "reached_later_connection"
        except BaseException as exc:  # surface SystemExit and friends to the test
            outcome["result"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(RUN_TIMEOUT)
    assert not thread.is_alive(), f"run_deployment did not finish within {RUN_TIMEOUT}s"
    return outcome.get("result")


def test_live_stream_reconnects_after_stall(fake_cv2, capsys):
    detector = FakeDetector(stop_on_connection=2)

    result = run_with_timeout(source="rtsp://admin:s3cret@camera.local/stream", detector=detector)

    assert result == "reached_later_connection", (
        f"run ended with {result!r} after {len(fake_cv2)} connection(s); "
        f"detector saw frames from connections {sorted(set(detector.seen_connections))}"
    )
    assert max(detector.seen_connections) >= 2
    out = capsys.readouterr().out
    assert "Camera lost" in out and "Camera retry 1" in out and "Camera back" in out
    assert "s3cret" not in out


def test_release_stops_thread_during_retry_wait(fake_cv2, monkeypatch):
    monkeypatch.setattr(LatestFrameCapture, "RETRY_DELAYS", (30,))
    capture = LatestFrameCapture("rtsp://camera.local/stream")

    deadline = time.monotonic() + 5
    while fake_cv2[0].opened and time.monotonic() < deadline:
        time.sleep(0.01)  # wait until the stall is detected and the 30s retry wait begins
    assert not fake_cv2[0].opened, "capture thread never started a reconnect"
    assert capture.isOpened(), "a live source must stay open while reconnecting"

    started = time.monotonic()
    capture.release()

    assert time.monotonic() - started < 1.0
    assert not capture._thread.is_alive()
    assert not capture.isOpened()
    assert len(fake_cv2) == 1


@pytest.mark.parametrize(
    "source, expected",
    [
        ("rtsp://admin:s3cret@10.0.0.5:554/stream", "rtsp://***@10.0.0.5:554/stream"),
        ("http://user:p@ss@cam.local/video", "http://***@cam.local/video"),
        ("rtsp://cam.local/stream", "rtsp://cam.local/stream"),
        (0, "0"),
    ],
)
def test_redact_source_hides_credentials(source, expected):
    assert redact_source(source) == expected


def test_video_file_ends_normally_with_one_connection(fake_cv2, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    detector = FakeDetector()

    result = run_with_timeout(source=str(video), detector=detector)

    assert result == "returned"
    assert len(fake_cv2) == 1
    assert detector.seen_connections == [1] * FILE_FRAMES
