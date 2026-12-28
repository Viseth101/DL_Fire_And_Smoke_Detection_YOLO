import pytest

from src.detector import TemporalBuffer


def feed(buffer, frames):
    """Feed (smoke, fire) pairs and return the result after the last frame."""
    result = None
    for smoke, fire in frames:
        result = buffer.update(smoke, fire)
    return result


def test_three_of_five_hits_does_not_alert():
    buffer = TemporalBuffer(buffer_size=5, required_hits=4)
    frames = [(True, True), (True, True), (False, False), (True, True), (False, False)]
    for smoke, fire in frames:
        assert buffer.update(smoke, fire) == (False, False)


def test_four_of_five_hits_alerts():
    buffer = TemporalBuffer(buffer_size=5, required_hits=4)
    frames = [(True, True), (False, False), (True, True), (True, True), (True, True)]
    assert feed(buffer, frames) == (True, True)


def test_smoke_and_fire_are_counted_separately():
    buffer = TemporalBuffer(buffer_size=5, required_hits=4)
    # Smoke in 4 of 5 frames, fire in only 3 of 5.
    frames = [(True, True), (True, False), (True, True), (True, True), (False, False)]
    assert feed(buffer, frames) == (True, False)

    buffer = TemporalBuffer(buffer_size=5, required_hits=4)
    swapped = [(fire, smoke) for smoke, fire in frames]
    assert feed(buffer, swapped) == (False, True)


def test_old_frames_are_forgotten():
    buffer = TemporalBuffer(buffer_size=5, required_hits=4)
    assert feed(buffer, [(True, True)] * 4) == (True, True)
    # Window is now [hit, hit, hit, hit, miss]: still 4 hits.
    assert buffer.update(False, False) == (True, True)
    # The oldest hit drops out: [hit, hit, hit, miss, miss].
    assert buffer.update(False, False) == (False, False)


@pytest.mark.parametrize(
    "buffer_size, required_hits",
    [(0, 1), (-1, 1), (5, 0), (5, 6)],
)
def test_invalid_settings_raise_value_error(buffer_size, required_hits):
    with pytest.raises(ValueError):
        TemporalBuffer(buffer_size=buffer_size, required_hits=required_hits)
