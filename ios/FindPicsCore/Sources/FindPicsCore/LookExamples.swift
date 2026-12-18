// "Me looking heavier vs me looking fit" from EXAMPLE PHOTOS (12-18). A 4B judge sees one red-box crop and cannot compare a
// person with themselves, and many crops are faces with no body in them. So a look pair can be taught by a few photos per
// side: only photos where the body is in the frame count, and each is assigned to the side whose examples its PERSON CROP
// looks more like (the app's own image embedder on the crop; no judge call). Pure logic, tested here; the app reads the
// photos and makes the vectors. Twin: src/findpics/look_examples.py (same constants, parity test).
import Foundation

/// Body-visible rule. The app stores a FACE box per photo, not a person box, so the body is inferred from the face box
/// and the frame (a proxy, documented in docs/STATUS.md). personCrop() takes the head plus 4.5 face heights below the
/// face; a photo counts when
///   - the face is not tiny: face height >= bodyMinFaceFrac of the frame height (below that the crop is a few pixels);
///   - the face is not a close-up: face height <= bodyMaxFaceFrac of the frame height (above it little else is in frame);
///   - the frame holds the torso: the frame below the chin is at least bodyMinBelowFaces face heights (head to mid-chest
///     is ~2.5; shoulders-only crops are ~1).
public let bodyMinFaceFrac = 0.03
public let bodyMaxFaceFrac = 0.22
public let bodyMinBelowFaces = 2.5

/// True when the photo shows the body of the person whose face box is `face` (image pixels, frame imageW x imageH).
public func bodyVisible(face f: Rect, imageW w: Double, imageH h: Double) -> Bool {
    let fh = f.y2 - f.y1, fw = f.x2 - f.x1
    guard fh > 0, fw > 0, w > 0, h > 0 else { return false }
    let frac = fh / h
    if frac < bodyMinFaceFrac || frac > bodyMaxFaceFrac { return false }
    return (h - f.y2) / fh >= bodyMinBelowFaces
}

/// Example photos picked for one look pair of one person, stored by the app.
public struct LookExamples: Codable, Equatable, Sendable {
    public var person: String
    public var nameA: String, nameB: String      // the two albums' names, e.g. "Me looking heavier" / "Me looking fit"
    public var idsA: [String], idsB: [String]    // photo ids
    public init(person: String, nameA: String, nameB: String, idsA: [String] = [], idsB: [String] = []) {
        self.person = person; self.nameA = nameA; self.nameB = nameB; self.idsA = idsA; self.idsB = idsB
    }
    /// Same key whichever album comes first.
    public var key: String { lookExamplesKey(person: person, nameA: nameA, nameB: nameB) }
    public var ready: Bool { !idsA.isEmpty && !idsB.isEmpty }
    /// The examples as (first album's, second album's) for a search whose albums are `first` and `second`.
    public func oriented(first: String, second: String) -> (a: [String], b: [String])? {
        if normText(first) == normText(nameA), normText(second) == normText(nameB) { return (idsA, idsB) }
        if normText(first) == normText(nameB), normText(second) == normText(nameA) { return (idsB, idsA) }
        return nil
    }
}

public func lookExamplesKey(person: String, nameA: String, nameB: String) -> String {
    ([normText(person)] + [normText(nameA), normText(nameB)].sorted()).joined(separator: "|")
}

func exUnit(_ v: [Float]) -> [Float] {
    var s: Float = 0
    for x in v { s += x * x }
    let n = s.squareRoot()
    return n > 0 ? v.map { $0 / n } : v
}
func exDot(_ a: [Float], _ b: [Float]) -> Double {
    var s: Float = 0
    for i in 0..<min(a.count, b.count) { s += a[i] * b[i] }
    return Double(s)
}
func exMeanCos(_ v: [Float], _ set: [[Float]]) -> Double {
    set.isEmpty ? 0 : set.reduce(0.0) { $0 + exDot(v, $1) } / Double(set.count)
}

public let exampleMarginFloor = 0.01       // never assign on a difference smaller than this
public let exampleMarginOneEach = 0.02     // fixed margin when a side has a single example (no leave-one-out possible)
public let exampleMarginShare = 0.35       // margin = this share of how far apart the examples themselves sit

/// Where the two example sets sit relative to each other: leave-one-out score of each example (mean cosine to its own
/// side without itself, minus mean cosine to the other side), averaged per side; separation = (mean_A - mean_B) / 2.
/// nil when a side has fewer than 2 examples (no leave-one-out).
public func exampleSeparation(_ A: [[Float]], _ B: [[Float]]) -> Double? {
    guard A.count >= 2, B.count >= 2 else { return nil }
    let a = A.map(exUnit), b = B.map(exUnit)
    func loo(_ own: [[Float]], _ other: [[Float]]) -> Double {
        var t = 0.0
        for i in own.indices {
            var rest = own; rest.remove(at: i)
            t += exMeanCos(own[i], rest) - exMeanCos(own[i], other)
        }
        return t / Double(own.count)
    }
    return (loo(a, b) + loo(b, a)) / 2
}

/// Which side each photo is closer to: id -> 0 (first examples) / 1 (second) / nil (neither clearly), and the score
/// (mean cosine to A minus mean cosine to B). `vectors`: person-crop embedding per eligible photo. All nil, with
/// `separable` false, when the examples sit no farther apart than they do inside a side (they would not tell the looks
/// apart). Photo date is NOT used: a date is not a look, and a rule tuned to one person's dates would fit nobody else.
public func assignByExamples(vectors: [String: [Float]], examplesA: [[Float]], examplesB: [[Float]])
    -> (side: [String: Int?], score: [String: Double], separable: Bool, margin: Double) {
    let A = examplesA.map(exUnit), B = examplesB.map(exUnit)
    guard !A.isEmpty, !B.isEmpty else { return ([:], [:], false, 0) }
    var margin = exampleMarginOneEach
    if let sep = exampleSeparation(A, B) {
        if sep <= 0 { return (vectors.mapValues { _ in nil }, [:], false, 0) }
        margin = max(exampleMarginFloor, exampleMarginShare * sep)
    }
    var side = [String: Int?](), score = [String: Double]()
    for (id, v0) in vectors {
        let v = unit(v0)
        let s = exMeanCos(v, A) - exMeanCos(v, B)
        score[id] = s
        side.updateValue(s > margin ? 0 : (s < -margin ? 1 : nil), forKey: id)
    }
    return (side, score, true, margin)
}
