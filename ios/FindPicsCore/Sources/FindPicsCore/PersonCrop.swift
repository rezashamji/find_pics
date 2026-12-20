// The judge sees ONE person: crop around the matched face (head + torso) with a red box on that face, so "the person
// in the red box" is unambiguous in group photos. Port of engine.person_crop / person_crop_boxed + vlm.draw_box math.
import Foundation

public struct Rect: Equatable, Sendable { public var x1, y1, x2, y2: Double
    public init(_ x1: Double, _ y1: Double, _ x2: Double, _ y2: Double) { self.x1 = x1; self.y1 = y1; self.x2 = x2; self.y2 = y2 } }

/// Face box (in image pixels) -> (crop rect in the image, red box rect inside the crop). Image size w x h.
public func personCrop(face f: Rect, imageW w: Double, imageH h: Double) -> (crop: Rect, box: Rect) {
    let fw = f.x2 - f.x1, fh = f.y2 - f.y1
    // engine.person_crop: int() truncation of the crop corners, like PIL crop(tuple(int(v) ...))
    let crop = Rect(Double(Int(max(0, f.x1 - 1.6 * fw))), Double(Int(max(0, f.y1 - 0.6 * fh))),
                    Double(Int(min(w, f.x2 + 1.6 * fw))), Double(Int(min(h, f.y2 + 4.5 * fh))))
    let cx = max(0, f.x1 - 1.6 * fw), cy = max(0, f.y1 - 0.6 * fh)            // person_crop_boxed uses the float corner
    let bx1 = f.x1 - cx, by1 = f.y1 - cy, bx2 = f.x2 - cx, by2 = f.y2 - cy
    // vlm.draw_box widens the face box to head/shoulders, clipped to the crop
    let cw = crop.x2 - crop.x1, ch = crop.y2 - crop.y1, bw = bx2 - bx1, bh = by2 - by1
    let box = Rect(max(0, bx1 - 0.6 * bw), max(0, by1 - 0.5 * bh), min(cw, bx2 + 0.6 * bw), min(ch, by2 + 1.2 * bh))
    return (crop, box)
}

/// Line width of the red box (vlm.draw_box: max(3, int(0.006 * longest side))).
public func boxLineWidth(cropW: Double, cropH: Double) -> Int { max(3, Int(0.006 * max(cropW, cropH))) }

/// BODY crop for body looks (heavier / fitter / slimmer ...): 12-19, checking the trained judge's top "heavier" picks, the
/// head-and-shoulders box and a crop that stops near the waist meant the judge rated a FACE, not a body. This crop runs
/// from above the head to ~8 face heights below the chin (or the photo's edge), 2.2 face widths each side, and the red
/// box covers the whole body inside it. Same coordinate conventions as personCrop.
public func personBodyCrop(face f: Rect, imageW w: Double, imageH h: Double) -> (crop: Rect, box: Rect) {
    let fw = f.x2 - f.x1, fh = f.y2 - f.y1
    let crop = Rect(Double(Int(max(0, f.x1 - 2.2 * fw))), Double(Int(max(0, f.y1 - 0.6 * fh))),
                    Double(Int(min(w, f.x2 + 2.2 * fw))), Double(Int(min(h, f.y2 + 8.0 * fh))))
    let cx = max(0, f.x1 - 2.2 * fw), cy = max(0, f.y1 - 0.6 * fh)
    let cw = crop.x2 - crop.x1, ch = crop.y2 - crop.y1
    let box = Rect(max(0, f.x1 - cx - 1.4 * fw), max(0, f.y1 - cy - 0.3 * fh), min(cw, f.x2 - cx + 1.4 * fw), min(ch, f.y2 - cy + 7.5 * fh))
    return (crop, box)
}

/// A comparison of the BODY ("heavier", "fitter", "slimmer", "skinnier", "leaner", "fatter", "chubbier", "muscular", build/
/// physique words) uses personBodyCrop; every other look keeps the head-and-shoulders personCrop.
public func isBodyLook(_ q: String?) -> Bool {
    guard let q else { return false }
    return q.range(of: #"(?i)\b(heavier|fitter|fit|slimmer|thinner|skinnier|leaner|fatter|chubbier|chubby|overweight|muscular|toned|athletic|in shape|out of shape|build|physique|body|figure)\b"#,
                   options: .regularExpression) != nil
}
