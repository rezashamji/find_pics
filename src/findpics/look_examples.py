"""Look pair from EXAMPLE PHOTOS ("me heavier" vs "me fit"): twin of ios FindPicsCore/LookExamples.swift (12-18).

Only photos whose body is in the frame count (inferred from the face box: the app stores no person box), and each is
assigned to the side whose example crops its own person-crop embedding is closer to. Same constants and arithmetic as the
Swift file; tests/test_look_examples.py pins both with the same numbers. Photo date is never used.
"""
import math

BODY_MIN_FACE_FRAC = 0.03
BODY_MAX_FACE_FRAC = 0.22
BODY_MIN_BELOW_FACES = 2.5
MARGIN_FLOOR = 0.01
MARGIN_ONE_EACH = 0.02
MARGIN_SHARE = 0.35


def body_visible(face, image_w: float, image_h: float) -> bool:
    """face = (x1, y1, x2, y2) in image pixels."""
    x1, y1, x2, y2 = face
    fh, fw = y2 - y1, x2 - x1
    if fh <= 0 or fw <= 0 or image_w <= 0 or image_h <= 0:
        return False
    frac = fh / image_h
    if frac < BODY_MIN_FACE_FRAC or frac > BODY_MAX_FACE_FRAC:
        return False
    return (image_h - y2) / fh >= BODY_MIN_BELOW_FACES


def _unit(v):
    n = math.sqrt(sum(float(x) * float(x) for x in v))
    return [float(x) / n for x in v] if n > 0 else [float(x) for x in v]


def _mean_cos(v, S):
    return 0.0 if len(S) == 0 else sum(sum(a * b for a, b in zip(v, s)) for s in S) / len(S)


def example_separation(A, B):
    """Mean leave-one-out score of each example (own side minus other side), averaged over the sides; None if a side has < 2."""
    if len(A) < 2 or len(B) < 2:
        return None
    A = [_unit(a) for a in A]
    B = [_unit(b) for b in B]

    def loo(own, other):
        t = 0.0
        for i in range(len(own)):
            rest = own[:i] + own[i + 1:]
            t += _mean_cos(own[i], rest) - _mean_cos(own[i], other)
        return t / len(own)

    return (loo(A, B) + loo(B, A)) / 2


def assign_by_examples(vectors: dict, examples_a, examples_b):
    """-> (side {id: 0|1|None}, score {id: float}, separable, margin)."""
    A = [_unit(a) for a in examples_a]
    B = [_unit(b) for b in examples_b]
    if not A or not B:
        return {}, {}, False, 0.0
    margin = MARGIN_ONE_EACH
    sep = example_separation(A, B)
    if sep is not None:
        if sep <= 0:
            return {k: None for k in vectors}, {}, False, 0.0
        margin = max(MARGIN_FLOOR, MARGIN_SHARE * sep)
    side, score = {}, {}
    for k, v in vectors.items():
        u = _unit(v)
        s = _mean_cos(u, A) - _mean_cos(u, B)
        score[k] = s
        side[k] = 0 if s > margin else (1 if s < -margin else None)
    return side, score, True, margin
