from types import SimpleNamespace

import numpy as np
import pytest

from src import notifier
from src.notifier import AlertDispatcher

COOLDOWN = 60
FRAME = np.zeros((8, 8, 3), dtype=np.uint8)


def _network_forbidden(*args, **kwargs):
    raise AssertionError("tests must never call Telegram or AWS")


@pytest.fixture
def clock(monkeypatch, tmp_path):
    """Fake clock for the notifier, with snapshots redirected and network blocked."""
    fake = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(notifier, "time", SimpleNamespace(time=lambda: fake.now))
    monkeypatch.setattr(notifier, "ALERTS_DIR", tmp_path)
    monkeypatch.setattr(AlertDispatcher, "_send_payload", lambda *args, **kwargs: None)
    monkeypatch.setattr(notifier.requests, "post", _network_forbidden)
    monkeypatch.setattr(notifier.boto3.session, "Session", _network_forbidden)
    return fake


def test_first_alert_is_sent(clock, tmp_path):
    dispatcher = AlertDispatcher(cooldown_seconds=COOLDOWN)
    assert dispatcher.trigger_alert(["FIRE"], FRAME, 0.9) is True
    assert list(tmp_path.glob("alert_*.jpg"))


def test_second_alert_inside_cooldown_is_blocked(clock):
    dispatcher = AlertDispatcher(cooldown_seconds=COOLDOWN)
    assert dispatcher.trigger_alert(["FIRE"], FRAME, 0.9) is True
    clock.now += COOLDOWN - 1
    assert dispatcher.trigger_alert(["SMOKE"], FRAME, 0.8) is False
    assert dispatcher.cooldown_remaining() == pytest.approx(1.0)


def test_alert_after_cooldown_is_sent(clock):
    dispatcher = AlertDispatcher(cooldown_seconds=COOLDOWN)
    assert dispatcher.trigger_alert(["FIRE"], FRAME, 0.9) is True
    clock.now += COOLDOWN
    assert dispatcher.trigger_alert(["SMOKE"], FRAME, 0.8) is True
