// Face-matching consent (App Store build, 12-19). Pure logic, no UIKit: the app asks once, in plain words, before any
// face is detected or embedded; "Off" erases what the app itself derived from faces; the app works without faces.
//
// What is NOT here and never will be: anything that touches the Photos library. Erasing deletes only files and index
// rows the app created (face vectors, saved people, per-person crop vectors, look examples).
import Foundation

public enum FaceConsentState: String, Codable, Equatable, Sendable {
    case notAsked   // first launch: the consent screen shows; no face work runs
    case granted    // the user tapped "Turn on face matching"
    case declined   // "Not now" or later switched off; no face work runs
}

/// The saved decision. `version` lets a changed explanation ask again (bump `FaceConsent.currentVersion`).
public struct FaceConsentRecord: Codable, Equatable, Sendable {
    public var state: FaceConsentState
    public var version: Int
    public var decidedAt: Date?
    public init(state: FaceConsentState = .notAsked, version: Int = FaceConsent.currentVersion, decidedAt: Date? = nil) {
        self.state = state; self.version = version; self.decidedAt = decidedAt
    }
}

public enum FaceConsent {
    /// Bump when the screen's wording changes materially; an older grant then counts as "not asked".
    public static let currentVersion = 1

    /// The one question every face code path asks first. Anything but a current grant means: no detection, no
    /// embedding, no face reads, no person search.
    public static func allowsFaceWork(_ r: FaceConsentRecord) -> Bool { effective(r) == .granted }

    /// The state that counts: a grant made under an older explanation is treated as not asked.
    public static func effective(_ r: FaceConsentRecord) -> FaceConsentState {
        if r.state == .granted && r.version != currentVersion { return .notAsked }
        return r.state
    }

    /// The consent screen is shown only when nothing has been decided under the current wording.
    public static func shouldAsk(_ r: FaceConsentRecord) -> Bool { effective(r) == .notAsked }

    public static func granting(now: Date = Date()) -> FaceConsentRecord {
        FaceConsentRecord(state: .granted, version: currentVersion, decidedAt: now)
    }
    public static func declining(now: Date = Date()) -> FaceConsentRecord {
        FaceConsentRecord(state: .declined, version: currentVersion, decidedAt: now)
    }

    /// Files in Application Support that hold face-derived data the app made (all deleted when face matching is
    /// switched off). `subjects.json` (pets and things) is not a face and stays.
    public static let faceDataFiles = ["people.json", "cropvectors.json", "lookexamples.json"]

    /// Deletes `faceDataFiles` in `dir`; returns the names actually removed. Never touches anything else.
    @discardableResult
    public static func eraseFaceFiles(in dir: URL, fileManager fm: FileManager = .default) -> [String] {
        var removed = [String]()
        for n in faceDataFiles {
            let u = dir.appendingPathComponent(n)
            if fm.fileExists(atPath: u.path), (try? fm.removeItem(at: u)) != nil { removed.append(n) }
        }
        return removed
    }
}

/// Where the decision lives: one small JSON file (not UserDefaults, so tests can point it anywhere).
public struct FaceConsentStore: Sendable {
    public let file: URL
    public init(file: URL) { self.file = file }

    public func load() -> FaceConsentRecord {
        let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
        guard let d = try? Data(contentsOf: file), let r = try? dec.decode(FaceConsentRecord.self, from: d) else {
            return FaceConsentRecord()          // missing or unreadable: not asked (never assume consent)
        }
        return r
    }
    @discardableResult public func save(_ r: FaceConsentRecord) -> Bool {
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601
        guard let d = try? enc.encode(r) else { return false }
        return (try? d.write(to: file, options: .atomic)) != nil
    }
}
