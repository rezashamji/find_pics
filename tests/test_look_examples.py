"""Parity with ios FindPicsCore LookExamplesTests: same boxes, same vectors, same answers."""

from findpics.look_examples import (MARGIN_ONE_EACH, assign_by_examples, body_visible, example_separation)


def test_body_visible_same_cases_as_swift():
    assert body_visible((1500, 800, 1800, 1100), 4000, 3000)
    assert not body_visible((1000, 300, 2500, 1800), 4000, 3000)      # close-up
    assert not body_visible((1000, 500, 1060, 560), 4000, 3000)       # tiny face
    assert not body_visible((1500, 2500, 1800, 2800), 4000, 3000)     # no torso below
    assert body_visible((0, 100, 60, 160), 1000, 310)
    assert not body_visible((0, 100, 60, 160), 1000, 309)
    assert not body_visible((0, 0, 0, 0), 10, 10)


def test_assign_same_cases_as_swift():
    A = [[1, 0.1, 0], [1, -0.1, 0.05], [0.9, 0, 0]]
    B = [[0, 1, 0.1], [0.05, 1, -0.1], [0, 0.9, 0]]
    v = {"a": [1, 0.05, 0], "b": [0, 1, 0], "mid": [1, 1, 0], "a2": [0.8, 0.3, 0]}
    side, score, ok, margin = assign_by_examples(v, A, B)
    assert ok and side["a"] == 0 and side["a2"] == 0 and side["b"] == 1 and side["mid"] is None
    assert score["a"] > 0 > score["b"]
    # unseparable
    side, _, ok, _ = assign_by_examples({"x": [1, 0, 0]}, [[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0]])
    assert not ok and side["x"] is None
    # one example each: fixed margin
    side, _, ok, m = assign_by_examples({"a": [1, .05], "b": [.05, 1], "m": [1, 1]}, [[1, 0]], [[0, 1]])
    assert m == MARGIN_ONE_EACH and side == {"a": 0, "b": 1, "m": None}
    assert example_separation([[1, 0]], [[0, 1]]) is None
