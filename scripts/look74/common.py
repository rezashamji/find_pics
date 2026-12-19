"""RESULTS 74 shared bits: the app's person crop + red box (twin of engine.person_crop_boxed / FindPicsCore personCrop), the
subject / body-visible filter (docs/STATUS.md look-pair rule), the judge's image encoding, the questions."""
import io
from PIL import Image, ImageDraw

QUESTIONS = {
    "tired": dict(train=["Does the person in the red box look tired?", "Does the person in the red box look exhausted or sleepy?",
                         "Does the person in the red box look worn out?"],
                  heldout="Does the person in the red box look like they need sleep?"),
    "heavy": dict(train=["Does the person in the red box look heavier or out of shape?",
                         "Does the person in the red box have a heavy or overweight build?",
                         "Does the person in the red box look heavier?"],
                  heldout="Is the person in the red box carrying extra weight?"),
    "fit": dict(train=["Does the person in the red box look fit and lean?", "Does the person in the red box look athletic and in good shape?",
                       "Does the person in the red box look fit?"],
                heldout="Is the person in the red box in good physical shape?"),
}
LOOKS = list(QUESTIONS)


def crop_boxed(im, face):
    """face = (x1,y1,x2,y2) in im pixels -> person crop with the red box (engine.person_crop_boxed + vlm.draw_box)."""
    x1, y1, x2, y2 = face
    w, h = x2 - x1, y2 - y1
    cx, cy = max(0, x1 - 1.6 * w), max(0, y1 - 0.6 * h)
    crop = im.crop(tuple(int(v) for v in (cx, cy, min(im.width, x2 + 1.6 * w), min(im.height, y2 + 4.5 * h)))).copy()
    bx1, by1, bx2, by2 = x1 - cx, y1 - cy, x2 - cx, y2 - cy
    bw, bh = bx2 - bx1, by2 - by1
    box = (max(0, bx1 - 0.6 * bw), max(0, by1 - 0.5 * bh), min(crop.width, bx2 + 0.6 * bw), min(crop.height, by2 + 1.2 * bh))
    ImageDraw.Draw(crop).rectangle(box, outline=(255, 0, 0), width=max(3, int(0.006 * max(crop.size))))
    return crop


def judge_image(im, max_side=896):
    """== vlm._data_url: thumbnail to max_side, JPEG q88 (what the judge sees)."""
    im = im.copy(); im.thumbnail((max_side, max_side))
    b = io.BytesIO(); im.convert("RGB").save(b, format="JPEG", quality=88)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def subject_ok(fh_frac, below_faces, ratio_to_second):
    """the app's body-visible rule + subject rule: face height 3-22% of frame, >= 2.5 face heights below the chin,
    largest face >= 1.5x any other."""
    return 0.03 <= fh_frac <= 0.22 and below_faces >= 2.5 and ratio_to_second >= 1.5


def split_of(photo_id):
    import hashlib
    return "held" if int(hashlib.md5(str(photo_id).encode()).hexdigest(), 16) % 5 == 0 else "train"
