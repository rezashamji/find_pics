// VIDEOS IN THE PERSON-LOOK PATHS (12-19). A face found in a video belongs to one sampled FRAME: its box is in that
// frame's pixels (StoredFace.imageW/imageH are the frame's own size, never the poster's), and `frameT` says which frame.
// Every look path (judge crop, example sort, label card, saved training crop, album export) must read THAT frame and
// map the box with the frame's size. The pure parts of that live here so they can be tested without a phone.
import Foundation

/// Key of one face's crop vector: photo id, box, and (videos) the frame. Two frames of one video from a static camera can
/// have the same integer box, so the frame time is part of the key; a photo's key is what it always was.
public func cropVectorKey(id: String, box: [Double], frameT: Double?) -> String {
    var k = id + "|" + box.map { String(Int($0)) }.joined(separator: ",")
    if let t = frameT { k += "|t" + String(Int((t * 1000).rounded())) }
    return k
}

/// "Same picture" key for the subject test: a photo's faces share one key, a video's faces share one per FRAME (the
/// person must be the largest face in the frame they were seen in, not across the whole video).
public func faceFrameKey(item: String, frameT: Double?) -> String {
    guard let t = frameT else { return item }
    return item + "@" + String(Int((t * 1000).rounded()))
}

/// Where the judge's red box falls inside the WHOLE frame, as fractions (x, y, width, height) of that frame, for a face
/// box given in a frame of faceW x faceH and a frame image of imageW x imageH pixels (the two may differ: the card
/// reads the frame at 1280 px, the face was found on another size). Same geometry as the judge's crop (personCrop).
public func lookLabelBoxFraction(box: [Double], faceW: Double, faceH: Double,
                                 imageW: Double, imageH: Double) -> (x: Double, y: Double, w: Double, h: Double) {
    guard box.count == 4, faceW > 0, faceH > 0, imageW > 0, imageH > 0 else { return (0, 0, 0, 0) }
    let sx = imageW / faceW, sy = imageH / faceH
    let fr = Rect(box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
    let (crop, b) = personCrop(face: fr, imageW: imageW, imageH: imageH)
    return ((crop.x1 + b.x1) / imageW, (crop.y1 + b.y1) / imageH, (b.x2 - b.x1) / imageW, (b.y2 - b.y1) / imageH)
}

/// "0:42" / "1:05:09": the matched moment of a video, for a result's caption.
public func frameTimeLabel(_ t: Double) -> String {
    let s = max(0, Int(t.rounded()))
    return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, (s % 3600) / 60, s % 60) : String(format: "%d:%02d", s / 60, s % 60)
}
