// Face-matching consent: nothing runs before a grant, an older grant is re-asked, "off" erases the app's own face data
// (index face rows, saved-person files) and nothing else, and an unreadable decision never counts as consent.
import Foundation
@testable import FindPicsCore
import XCTest

final class FaceConsentTests: XCTestCase {
    func testNoFaceWorkWithoutAGrant() {
        XCTAssertFalse(FaceConsent.allowsFaceWork(FaceConsentRecord()))                    // first launch
        XCTAssertTrue(FaceConsent.shouldAsk(FaceConsentRecord()))
        XCTAssertFalse(FaceConsent.allowsFaceWork(FaceConsent.declining()))
        XCTAssertFalse(FaceConsent.shouldAsk(FaceConsent.declining()))                     // "Not now" is not asked again
        XCTAssertTrue(FaceConsent.allowsFaceWork(FaceConsent.granting()))
        XCTAssertFalse(FaceConsent.shouldAsk(FaceConsent.granting()))
    }

    func testOldWordingGrantIsAskedAgain() {
        let old = FaceConsentRecord(state: .granted, version: FaceConsent.currentVersion - 1, decidedAt: Date())
        XCTAssertFalse(FaceConsent.allowsFaceWork(old))
        XCTAssertTrue(FaceConsent.shouldAsk(old))
        // a decline under old wording stays a decline
        let oldNo = FaceConsentRecord(state: .declined, version: FaceConsent.currentVersion - 1, decidedAt: Date())
        XCTAssertFalse(FaceConsent.allowsFaceWork(oldNo))
    }

    func testStoreRoundTripAndBadFileIsNotConsent() throws {
        let dir = storeTestDir("consent")
        let st = FaceConsentStore(file: dir.appendingPathComponent("face_consent.json"))
        XCTAssertEqual(st.load(), FaceConsentRecord())                                      // missing file
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        XCTAssertTrue(st.save(FaceConsent.granting(now: now)))
        XCTAssertEqual(st.load().state, .granted)
        XCTAssertTrue(FaceConsent.allowsFaceWork(st.load()))
        try Data("not json".utf8).write(to: st.file)
        XCTAssertFalse(FaceConsent.allowsFaceWork(st.load()))                               // garbage: no consent
        try Data(#"{"state":"granted","version":1}"#.utf8).write(to: st.file)
        XCTAssertTrue(FaceConsent.allowsFaceWork(st.load()))
    }

    func testEraseFaceFilesDeletesOnlyFaceFiles() throws {
        let dir = storeTestDir("erasefiles")
        for n in FaceConsent.faceDataFiles + ["subjects.json", "pastsearches.json"] { try Data("x".utf8).write(to: dir.appendingPathComponent(n)) }
        let gone = FaceConsent.eraseFaceFiles(in: dir)
        XCTAssertEqual(Set(gone), Set(FaceConsent.faceDataFiles))
        for n in FaceConsent.faceDataFiles { XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appendingPathComponent(n).path)) }
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("subjects.json").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("pastsearches.json").path))
        XCTAssertEqual(FaceConsent.eraseFaceFiles(in: dir), [])                             // second time: nothing to do
    }

    func testEraseAllFacesKeepsPhotosDropsFaces() throws {
        let cfg = IndexStore.Config(imageDim: 8, faceDim: 4)
        var rng = LCG(s: 11)
        func face() -> DetectedFace {
            DetectedFace(box: [1, 2, 30, 40], imageW: 100, imageH: 100, confidence: 0.9, embedding: rng.unit(4), frameT: nil)
        }
        func photo(_ id: String, _ faces: [DetectedFace]?) -> FullIndexEntry {
            FullIndexEntry(id: id, isVideo: false, taken: 1.7e9, localMinutes: 600, lat: nil, lon: nil, vector: rng.unit(8),
                           faces: faces, place: "Paris", camera: "front", isScreenshot: false, lowRes: nil,
                           faceModel: "auraface_flip", imageVersion: 2, faceSide: 448)
        }
        let vid = FullIndexEntry(id: "v", isVideo: true, taken: nil, localMinutes: nil, lat: nil, lon: nil, vector: rng.unit(8),
                                 frames: [FrameUnit(t: 0, vector: rng.unit(8), faces: [face()])], camera: nil,
                                 isScreenshot: nil, lowRes: nil, faceModel: "auraface_flip")
        let dir = storeTestDir("eraseall")
        let a = photo("a", [face(), face()]), b = photo("b", []), c = photo("c", nil)
        do {
            let s = try IndexStore.open(dir: dir, config: cfg)
            for e in [a, b, c, vid] { try s.put(e) }
            try s.commit()
            XCTAssertEqual(s.faceRowCount, 3)
            XCTAssertEqual(try s.eraseAllFaces(), 2)                                        // photo a and video v had faces
            XCTAssertEqual(s.faceRowCount, 0)                                               // the vectors are gone from the file
            XCTAssertEqual(s.liveFaceRows, 0)
        }
        let s = try IndexStore.open(dir: dir, config: cfg)                                  // and after reopening
        XCTAssertEqual(s.records.count, 4)
        for r in s.records.values { XCTAssertTrue(r.faces.isEmpty); XCTAssertFalse(r.facesKnown) }
        XCTAssertEqual(s.records["a"]?.place, "Paris")                                      // photo data kept
        XCTAssertEqual(try s.vector("a"), f16(a.vector))                                    // image vector kept
        XCTAssertEqual(try s.full("v")?.frames?.count, 1)
        let faceFiles = (try FileManager.default.contentsOfDirectory(atPath: dir.path)).filter { $0.hasPrefix("face-") }
        XCTAssertEqual(faceFiles.count, 1)                                                  // old face file unlinked
        // and a later opt-in sees them as "not looked for yet"
        XCTAssertEqual(s.records.values.filter { !$0.facesKnown }.count, 4)
    }
}
