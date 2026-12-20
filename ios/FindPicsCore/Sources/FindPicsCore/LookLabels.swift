// LABELLING a look pair ("me looking heavier" / "me looking fit") by hand (12-19). The image embedder cannot tell body
// weight (three negative results in JOURNAL 12-18/12-19), so the person labels their own photos one at a time and
// those labels teach the photo judge. Pure logic here (the label store, which photo comes next, the counts, the file
// name of the saved crop); the app reads the photos and draws the cards. Nothing here touches the Photos library.
import Foundation

/// The four answers on a card.
public enum LookLabelChoice: String, Codable, Sendable, CaseIterable {
    case a, b           // the pair's first / second album (nameA / nameB of the label)
    case neither        // "Neither / can't tell"
    case notMe          // "Not me": the face was matched to the wrong person
}

/// One labelled photo. `box` / `imageW` / `imageH` are the face the red box was drawn around (the person the app matched).
public struct LookLabel: Codable, Equatable, Sendable {
    public var id: String                    // photo id (PhotoKit local identifier)
    public var box: [Double]                 // face box in the analysed frame
    public var imageW: Double, imageH: Double
    public var faceIndex: Int?               // which of the photo's faces, when the caller knows it
    public var frameT: Double?               // videos: the second of the frame the face (and the saved crop) is in; nil: a photo
    public var label: LookLabelChoice
    public var time: Double                  // seconds since 1970 when the label was given
    public var person: String
    public var nameA: String, nameB: String  // the pair's album names: what `.a` / `.b` mean
    public init(id: String, box: [Double], imageW: Double, imageH: Double, faceIndex: Int? = nil, frameT: Double? = nil,
                label: LookLabelChoice, time: Double, person: String, nameA: String, nameB: String) {
        self.id = id; self.box = box; self.imageW = imageW; self.imageH = imageH; self.faceIndex = faceIndex; self.frameT = frameT
        self.label = label; self.time = time; self.person = person; self.nameA = nameA; self.nameB = nameB
    }
    public var pairKey: String { lookExamplesKey(person: person, nameA: nameA, nameB: nameB) }
}

public struct LookLabelCounts: Equatable, Sendable {
    public var a = 0, b = 0, neither = 0, notMe = 0
    public var total: Int { a + b + neither + notMe }
    public init(a: Int = 0, b: Int = 0, neither: Int = 0, notMe: Int = 0) { self.a = a; self.b = b; self.neither = neither; self.notMe = notMe }
}

/// The labels of one phone, as a value (the app keeps it in Application Support/look_labels.json).
public struct LookLabelStore: Codable, Equatable, Sendable {
    public private(set) var labels: [LookLabel] = []
    public init(labels: [LookLabel] = []) { self.labels = labels }

    /// Labels of one pair (either album order).
    public func labels(person: String, nameA: String, nameB: String) -> [LookLabel] {
        let k = lookExamplesKey(person: person, nameA: nameA, nameB: nameB)
        return labels.filter { $0.pairKey == k }
    }

    /// Photo ids already labelled for the pair: they are not shown again.
    public func labelled(person: String, nameA: String, nameB: String) -> Set<String> {
        Set(labels(person: person, nameA: nameA, nameB: nameB).map(\.id))
    }

    /// Counts for the pair, in the CALLER's album order (a label saved with the albums the other way round is swapped).
    public func counts(person: String, nameA: String, nameB: String) -> LookLabelCounts {
        var c = LookLabelCounts()
        for l in labels(person: person, nameA: nameA, nameB: nameB) {
            switch l.label {
            case .neither: c.neither += 1
            case .notMe: c.notMe += 1
            case .a, .b:
                let first = (l.label == .a) == (normText(l.nameA) == normText(nameA))
                if first { c.a += 1 } else { c.b += 1 }
            }
        }
        return c
    }

    /// Add a label; a photo labelled again for the same pair replaces its earlier label (it moves to the end).
    public mutating func add(_ l: LookLabel) {
        labels.removeAll { $0.id == l.id && $0.pairKey == l.pairKey }
        labels.append(l)
    }

    /// Take back the most recent label of the pair; returns it (the app deletes its saved crop and shows that photo again).
    @discardableResult
    public mutating func undo(person: String, nameA: String, nameB: String) -> LookLabel? {
        let k = lookExamplesKey(person: person, nameA: nameA, nameB: nameB)
        guard let i = labels.lastIndex(where: { $0.pairKey == k }) else { return nil }
        return labels.remove(at: i)
    }

    /// Does any other label still use this photo (another pair)? Then its saved crop must stay.
    public func uses(_ id: String) -> Bool { labels.contains { $0.id == id } }

    public static func decode(_ d: Data) -> LookLabelStore? { try? JSONDecoder().decode(LookLabelStore.self, from: d) }
    public func encoded() -> Data? {
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys]
        return try? e.encode(self)
    }
}

/// The photos to show, in order: the walk (spread over time by lookWalkOrder) without what is already labelled or
/// already refused this session (skipped because it would not load).
public func lookLabelQueue(walk: [String], labelled: Set<String>, refused: Set<String> = []) -> [String] {
    walk.filter { !labelled.contains($0) && !refused.contains($0) }
}

/// "23 labelled, aim for 100": the progress line.
public let lookLabelGoal = 100
public func lookLabelProgressLine(done: Int, goal: Int = lookLabelGoal) -> String {
    done >= goal ? "\(done) labelled, enough to learn from; more is better" : "\(done) labelled, aim for \(goal)"
}

/// File name (without extension) of a photo's saved crop: PhotoKit ids hold "/" and other characters a file name
/// cannot ("1234ABCD-...-.../L0/001"). Letters, digits, "-" and "_" stay; "/" becomes "__"; anything else "_xx" (hex).
public func lookLabelFileStem(_ id: String) -> String {
    var out = ""
    for u in id.unicodeScalars {
        if (u.value >= 48 && u.value <= 57) || (u.value >= 65 && u.value <= 90) || (u.value >= 97 && u.value <= 122) || u == "-" || u == "_" {
            out.unicodeScalars.append(u)
        } else if u == "/" { out += "__" }
        else { out += "_" + String(u.value, radix: 16) + "_" }
    }
    return out.isEmpty ? "photo" : out
}
