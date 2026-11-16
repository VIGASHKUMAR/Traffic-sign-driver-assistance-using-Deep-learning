from types import SimpleNamespace

from adas.config import TrackerConfig
from adas.pipeline import visible_tracks
from adas.tracker import Tracker
from helpers import det


def test_sign_that_grows_and_moves_keeps_one_track():
    tracker = Tracker(TrackerConfig())
    for i in range(20):
        t = i / 15
        live, _ = tracker.update([det(side=20 + 4 * i, x=300 + 9 * i, y=200 - 3 * i)], t)
    assert len(live) == 1 and live[0].id == 1 and live[0].hits == 20


def test_short_dropout_is_bridged():
    tracker = Tracker(TrackerConfig())
    for i in range(5):
        tracker.update([det(x=100 + 5 * i)], i / 15)
    tracker.update([], 5 / 15)
    tracker.update([], 6 / 15)
    live, _ = tracker.update([det(x=135)], 7 / 15)
    assert [t.id for t in live] == [1]


def test_two_signs_stay_separate_and_lost_track_ends():
    tracker = Tracker(TrackerConfig())
    tracker.update([det(x=100), det(x=500)], 0)
    live, _ = tracker.update([det(x=102), det(x=503)], 0.07)
    assert sorted(t.id for t in live) == [1, 2]
    live, ended = tracker.update([det(x=104)], 0.7)
    assert [t.id for t in ended] == [2] and [t.id for t in live] == [1]


def test_brief_tracks_are_hidden_but_confirmed_signs_are_not():
    brief = SimpleNamespace(id=1, hits=1)
    steady = SimpleNamespace(id=2, hits=3)
    confirmed = SimpleNamespace(id=3, hits=2)
    unclassified = SimpleNamespace(id=4, hits=9)
    labels = {1: ("Checking sign", None, False), 2: ("Checking sign", None, False), 3: ("Stop 99%", "other", True)}
    shown = visible_tracks([brief, steady, confirmed, unclassified], labels, 3)
    assert [t.id for t in shown] == [2, 3]


def test_stacked_signs_of_different_families_do_not_swap_tracks():
    tracker = Tracker(TrackerConfig())
    for i in range(4):
        tracker.update([det(side=50, x=100, y=100, group="other"), det(side=50, x=100, y=160, group="mandatory")], i / 15)
    # The camera jumps, so the lower sign lands exactly where the upper sign was predicted.
    live, _ = tracker.update([det(side=50, x=100, y=100, group="mandatory"), det(side=50, x=100, y=40, group="other")], 4 / 15)
    assert {t.id: t.family for t in live} == {1: "other", 2: "mandatory"}
    assert [t.hits for t in live] == [5, 5]


def test_one_family_flicker_does_not_break_a_track():
    tracker = Tracker(TrackerConfig())
    for i in range(4):
        tracker.update([det(x=100 + 3 * i, group="prohibitory")], i / 15)
    live, _ = tracker.update([det(x=112, group="danger")], 4 / 15)
    assert [t.id for t in live] == [1] and live[0].family == "prohibitory"
