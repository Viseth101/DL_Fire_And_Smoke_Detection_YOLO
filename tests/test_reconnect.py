"""Live sources must survive a stalled connection; video files must still end normally."""

import signal
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import deploy_detector
from src.detector import LatestFrameCapture, redact_source

RUN_TIMEOUT = 15.0
FILE_FRAMES = 5
PAUSE_SECONDS = 0.3  # shorter than read()'s 0.5s wait, so no frame is reported missing


class ReachedLaterConnection(Exception):
    """Raised by the fake detector to stop the run once reconnection is proven."""


class FakeCapture:
    """Stand-in for cv2.VideoCapture; every frame is tagged with its connection number."""

    def __init__(self, connection, mode, open_args):
        self.connection = connection
        self.mode = mode  # "stall_after_3", "live", "file", "pause_once" or "block_after_1"
        self.open_args = open_args
        self.reads = 0
        self.opened = True
        self.reading = False
        self.released_during_read = False
        self.pause_until = None
        self.unblock = threading.Event()

    def read(self):
        self.reading = True
        try:
            return self._read()
        finally:
            self.reading = False

    def _read(self):
        self.reads += 1
        tag = self.connection
        if self.mode == "block_after_1" and self.reads > 1:
            self.unblock.wait(5)
            return False, None
        if self.mode == "stall_after_3" and self.reads > 3:
            return False, None
        if self.mode == "crash_after_3" and self.reads > 3:
            raise RuntimeError("backend exploded")
        if self.mode == "file" and self.reads > FILE_FRAMES:
            return False, None
        if self.mode == "pause_once" and self.reads > 3:
            if self.pause_until is None:
                self.pause_until = time.monotonic() + PAUSE_SECONDS
            if time.monotonic() < self.pause_until:
                return False, None
            tag = 2  # frames after the pause, same connection
        if self.mode != "file":
            time.sleep(0.02)  # pace like a camera so the main loop sees frames before a stall
        return True, np.full((48, 64, 3), tag, dtype=np.uint8)

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return FILE_FRAMES if self.mode == "file" else 0
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48}.get(prop, 0)

    def set(self, prop, value):
        return True

    def release(self):
        self.released_during_read = self.released_during_read or self.reading
        self.opened = False


class FakeWriter:
    instances = []  # replaced per test by the fake_cv2 fixture

    def __init__(self, *args, **kwargs):
        self.released = False
        FakeWriter.instances.append(self)

    def write(self, frame):
        pass

    def release(self):
        self.released = True


class FakeWindow:
    """Stand-in for LiveVideoWindow that presses Q once `quit_after` frames were shown."""

    def __init__(self, quit_after):
        self.quit_after = quit_after
        self.available = True
        self.max_speed = False
        self.speed = 1.0
        self.quit_requested = False
        self.shown = 0
        self.closed = False
        self.root = SimpleNamespace(update=lambda: None)

    def show(self, frame, hud=None):
        self.shown += 1
        self.quit_requested = self.shown >= self.quit_after
        return not self.quit_requested

    def wait(self, seconds):
        pass

    def close(self):
        self.closed = True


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


class SmokeBeforeDropoutDetector(FakeDetector):
    """Smoke on every pre-dropout frame (tag 1) and on the first later frame; stops on the third."""

    def predict(self, frame):
        tag = int(frame[0, 0, 0])
        self.seen_connections.append(tag)
        later = sum(1 for seen in self.seen_connections if seen >= 2)
        if later >= 3:
            raise ReachedLaterConnection
        if tag == 1 or later == 1:
            return [(0, 0.9, 30, 30, 40, 40)]  # box away from the tagged corner pixel
        return []


class InterruptingDetector(FakeDetector):
    """Simulates Ctrl+C (or SIGTERM turned into KeyboardInterrupt) on the second frame."""

    def predict(self, frame):
        super().predict(frame)
        if len(self.seen_connections) >= 2:
            raise KeyboardInterrupt
        return []


@pytest.fixture
def fake_cv2(monkeypatch, tmp_path):
    """Patch capture/writer and output dirs; returns the list of opened connections."""
    connections = []

    def make_capture(source, *args, **kwargs):
        number = len(connections) + 1
        text = str(source)
        if isinstance(source, int):
            mode = "live"
        elif text.endswith("/pause"):
            mode = "pause_once"
        elif text.endswith("/block"):
            mode = "block_after_1"
        elif text.endswith("/crash"):
            mode = "crash_after_3"
        elif text.startswith("rtsp://"):
            mode = "stall_after_3" if number == 1 else "live"
        else:
            mode = "file"
        capture = FakeCapture(number, mode, args)
        connections.append(capture)
        return capture

    monkeypatch.setattr(LatestFrameCapture, "STALL_SECONDS", 0.2)
    monkeypatch.setattr(LatestFrameCapture, "RETRY_DELAYS", (0.05,))
    monkeypatch.setattr(cv2, "VideoCapture", make_capture)
    monkeypatch.setattr(cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(FakeWriter, "instances", [])
    monkeypatch.setattr(deploy_detector, "OUTPUT_VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(deploy_detector, "SAMPLE_VIDEOS_DIR", tmp_path / "samples")
    return connections


@pytest.fixture
def alert_tags(monkeypatch):
    """Record the frame tag of every alert instead of writing snapshots or sending anything."""
    tags = []

    def record(self, hazard_types, frame, max_conf):
        tags.append(int(frame[0, 0, 0]))
        return True

    monkeypatch.setattr(deploy_detector.AlertDispatcher, "trigger_alert", record)
    return tags


def run_with_timeout(**kwargs):
    """Run run_deployment in a daemon thread so a hang fails the test instead of blocking it."""
    outcome = {}

    kwargs.setdefault("no_gui", True)

    def target():
        try:
            deploy_detector.run_deployment(enable_alerts=False, **kwargs)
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


def wait_for(condition, message, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, message
        time.sleep(0.01)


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


def test_video_file_ends_normally_with_one_connection(fake_cv2, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    detector = FakeDetector()

    result = run_with_timeout(source=str(video), detector=detector)

    assert result == "returned"
    assert len(fake_cv2) == 1
    assert detector.seen_connections == [1] * FILE_FRAMES
    assert len(FakeWriter.instances) == 1, "headless video files still record without --save"
    assert FakeWriter.instances[0].released


def test_live_capture_thread_crash_exits_non_zero(fake_cv2):
    result = run_with_timeout(source="rtsp://admin:s3cret@camera.local/crash", detector=FakeDetector())

    assert isinstance(result, SystemExit), f"expected SystemExit, run ended with {result!r}"
    assert result.code not in (0, None)
    assert "stopped unexpectedly" in str(result.code) and "backend exploded" in str(result.code)
    assert "s3cret" not in str(result.code)
    assert not fake_cv2[0].opened, "crashed capture thread must still release the camera"


@pytest.mark.parametrize("save_output, writers", [(False, 0), (True, 1)])
def test_headless_live_source_records_only_with_save(fake_cv2, save_output, writers):
    result = run_with_timeout(
        source=0, detector=FakeDetector(stop_on_connection=1), save_output=save_output
    )

    assert result == "reached_later_connection"
    assert len(FakeWriter.instances) == writers


@pytest.fixture
def fake_window(monkeypatch):
    """Replace the Tk window; set `.quit_after` before the run to press Q after N frames."""
    state = SimpleNamespace(windows=[], quit_after=10_000)

    def make_window(*args, **kwargs):
        state.windows.append(FakeWindow(state.quit_after))
        return state.windows[-1]

    monkeypatch.setattr(deploy_detector, "LiveVideoWindow", make_window)
    return state


def test_interrupt_releases_camera_writer_and_window(fake_cv2, fake_window):
    result = run_with_timeout(
        source=0, detector=InterruptingDetector(), save_output=True, no_gui=False
    )

    assert isinstance(result, KeyboardInterrupt), f"run ended with {result!r}"
    assert not fake_cv2[0].opened
    assert FakeWriter.instances[0].released
    assert fake_window.windows[0].closed


def test_quit_key_exits_cleanly_and_releases_everything(fake_cv2, fake_window):
    fake_window.quit_after = 2

    result = run_with_timeout(source=0, detector=FakeDetector(), save_output=True, no_gui=False)

    assert result == "returned"
    assert not fake_cv2[0].opened
    assert FakeWriter.instances[0].released
    assert fake_window.windows[0].closed


def test_sigterm_handler_takes_the_ctrl_c_path():
    with pytest.raises(KeyboardInterrupt):
        deploy_detector._raise_keyboard_interrupt(signal.SIGTERM, None)


def test_release_stops_thread_during_retry_wait(fake_cv2, monkeypatch):
    monkeypatch.setattr(LatestFrameCapture, "RETRY_DELAYS", (30,))
    capture = LatestFrameCapture("rtsp://camera.local/stream")

    wait_for(lambda: not fake_cv2[0].opened, "capture thread never started a reconnect")
    assert capture.isOpened(), "a live source must stay open while reconnecting"

    started = time.monotonic()
    capture.release()

    assert time.monotonic() - started < 1.0
    assert not capture._thread.is_alive()
    assert not capture.isOpened()
    assert len(fake_cv2) == 1


def test_url_streams_use_ffmpeg_with_timeouts_others_unchanged(fake_cv2, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    for source in (0, "rtsp://camera.local/stream", str(video)):
        LatestFrameCapture(source).release()
    webcam, stream, file = fake_cv2

    assert webcam.open_args == ()
    assert file.open_args == ()
    # FFmpeg only: CAP_ANY would fall through to other backends after an FFmpeg timeout.
    backend, params = stream.open_args
    assert backend == cv2.CAP_FFMPEG
    assert cv2.CAP_PROP_OPEN_TIMEOUT_MSEC in params
    assert cv2.CAP_PROP_READ_TIMEOUT_MSEC in params


def test_release_leaves_a_blocked_read_to_the_capture_thread(fake_cv2):
    capture = LatestFrameCapture("rtsp://camera.local/block")
    camera = fake_cv2[0]
    wait_for(lambda: camera.reading, "capture thread never blocked in read()")

    capture.release()  # read() is still blocked here
    assert not camera.released_during_read, "camera released while the capture thread was reading"

    camera.unblock.set()
    capture._thread.join(2)
    assert not capture._thread.is_alive()
    assert not camera.opened, "capture thread must release the camera once read() returns"
    assert not camera.released_during_read


def test_temporal_buffer_is_cleared_after_reconnect(fake_cv2, alert_tags):
    detector = SmokeBeforeDropoutDetector()

    result = run_with_timeout(
        source="rtsp://camera.local/stream", detector=detector, buffer_size=5, required_hits=2
    )

    assert result == "reached_later_connection"
    assert 1 in detector.seen_connections, "no pre-dropout frame reached the detector"
    # One smoke hit on the new connection is below required_hits=2 once old hits are gone.
    assert [tag for tag in alert_tags if tag >= 2] == []


def test_temporal_buffer_survives_short_pause(fake_cv2, alert_tags, monkeypatch):
    monkeypatch.setattr(LatestFrameCapture, "STALL_SECONDS", 2.0)
    detector = SmokeBeforeDropoutDetector()

    result = run_with_timeout(
        source="rtsp://camera.local/pause", detector=detector, buffer_size=5, required_hits=2
    )

    assert result == "reached_later_connection"
    assert len(fake_cv2) == 1, "a short pause must not reconnect"
    assert [tag for tag in alert_tags if tag >= 2], "hits from before a short pause must still count"


def test_camera_lost_flag_is_set_until_a_new_frame_arrives(fake_cv2):
    capture = LatestFrameCapture("rtsp://camera.local/stream")
    try:
        wait_for(lambda: capture.camera_lost, "camera_lost never became true")
        wait_for(lambda: not capture.camera_lost, "camera_lost never cleared")
        ok, frame = capture.read()
        assert ok and int(frame[0, 0, 0]) == 2
        assert capture.reconnects == 1
    finally:
        capture.release()


@pytest.mark.parametrize(
    "hazards, camera_lost, expected",
    [
        ([], True, "STATUS: CAMERA LOST - RECONNECTING"),
        (["FIRE"], True, "STATUS: CAMERA LOST - RECONNECTING"),
        (["SMOKE", "FIRE"], False, "STATUS: HAZARD CONFIRMED (SMOKE + FIRE)"),
        ([], False, "STATUS: MONITORING (CLEAR)"),
    ],
)
def test_status_line(hazards, camera_lost, expected):
    text, color = deploy_detector.status_line(hazards, camera_lost=camera_lost)
    assert text == expected
    assert len(color) == 3


@pytest.mark.parametrize(
    "source, expected",
    [
        ("rtsp://admin:s3cret@10.0.0.5:554/stream", "rtsp://***@10.0.0.5:554/stream"),
        ("http://user:p@ss@cam.local/video", "http://***@cam.local/video"),
        ("rtsp://cam.local/stream", "rtsp://cam.local/stream"),
        ("http://cam.local/video?user=admin&pwd=1234", "http://cam.local/video?***"),
        ("rtsp://admin:s3cret@10.0.0.5/stream?token=abc", "rtsp://***@10.0.0.5/stream?***"),
        (0, "0"),
    ],
)
def test_redact_source_hides_credentials(source, expected):
    assert redact_source(source) == expected
