import numpy as np

from adas.config import DecisionConfig
from adas.decision import DecisionEngine
from adas.signs import SIGNS
from helpers import det, probs

CROP = np.zeros((40, 40, 3), np.uint8)


def feed(engine, track, sign, confidence, n, start=0.0, side=40, group=None):
    out = []
    for i in range(n):
        t = start + i / 15
        event = engine.observe(track, start, probs(sign, confidence), det(side=side, group=group), CROP, t, i)
        if event:
            out.append(event)
    return out


def test_every_class_has_a_message_and_valid_group():
    assert sorted(SIGNS) == list(range(43))
    assert all(s.message and s.group in {"prohibitory", "danger", "mandatory", "other"} for s in SIGNS.values())


def test_speed_limit_alert_uses_driver_wording_and_sets_limit():
    engine = DecisionEngine(DecisionConfig())
    events = feed(engine, 1, 1, 0.99, 3)
    assert len(events) == 1
    assert events[0].message == "Speed limit 30 km/h from now on"
    assert events[0].speech == "Speed limit 30 from now on."
    assert engine.current_limit == 30


def test_bend_alert_is_spoken():
    engine = DecisionEngine(DecisionConfig())
    event = feed(engine, 1, 19, 0.95, 3)[0]
    assert event.speech == "Dangerous bend to the left ahead."


def test_one_or_two_frames_never_alert():
    assert feed(DecisionEngine(DecisionConfig()), 1, 14, 0.99, 2) == []


def test_low_confidence_goes_to_review_not_to_driver():
    engine = DecisionEngine(DecisionConfig())
    assert feed(engine, 1, 14, 0.5, 8) == []
    event = engine.track_ended(1, 9)
    assert event.kind == "review" and event.speech == ""


def test_speed_limit_needs_more_confidence_than_a_hazard():
    assert feed(DecisionEngine(DecisionConfig()), 1, 1, 0.85, 8) == []
    assert feed(DecisionEngine(DecisionConfig()), 1, 19, 0.85, 8) != []


def test_tiny_speed_sign_waits_for_more_pixels():
    engine = DecisionEngine(DecisionConfig())
    assert feed(engine, 1, 1, 0.99, 8, side=20) == []
    assert len(feed(engine, 1, 1, 0.99, 3, start=1, side=30)) == 1


def test_detector_family_must_agree_with_classifier():
    assert feed(DecisionEngine(DecisionConfig()), 1, 1, 0.99, 8, group="danger") == []
    assert feed(DecisionEngine(DecisionConfig()), 1, 1, 0.99, 8, group="prohibitory") != []


def test_same_sign_on_both_sides_of_the_road_is_one_spoken_alert():
    engine = DecisionEngine(DecisionConfig())
    first = feed(engine, 1, 19, 0.99, 3)[0]
    second = feed(engine, 2, 19, 0.99, 3, start=0.3)[0]
    assert first.kind == "alert" and second.kind == "repeat" and second.speech == ""


def test_unchanged_limit_is_not_repeated_but_a_new_one_is():
    engine = DecisionEngine(DecisionConfig())
    feed(engine, 1, 1, 0.99, 3)
    assert feed(engine, 2, 1, 0.99, 3, start=60)[0].kind == "repeat"
    assert feed(engine, 3, 2, 0.99, 3, start=90)[0].kind == "alert"
    assert engine.current_limit == 50


def test_early_misread_is_corrected_when_the_sign_gets_closer():
    engine = DecisionEngine(DecisionConfig())
    feed(engine, 1, 5, 0.99, 3, side=24)       # Far away: read as 80.
    assert engine.current_limit == 80
    events = feed(engine, 1, 1, 0.999, 15, start=0.5, side=80)
    assert [e.kind for e in events] == ["correction"]
    assert engine.current_limit == 30
    assert events[0].speech == "Correction. Speed limit 30 from now on."


def test_end_of_limit_clears_the_limit():
    engine = DecisionEngine(DecisionConfig())
    feed(engine, 1, 1, 0.99, 3)
    feed(engine, 2, 32, 0.99, 3, start=30)
    assert engine.current_limit is None


def test_last_seen_is_filled_when_the_track_ends():
    engine = DecisionEngine(DecisionConfig())
    event = feed(engine, 1, 19, 0.99, 3)[0]
    feed(engine, 1, 19, 0.99, 30, start=1)
    engine.track_ended(1, 40)
    assert event.last_seen > event.time
