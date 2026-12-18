import XCTest
@testable import FindPicsCore

final class LookExamplesTests: XCTestCase {
    func box(_ x: Double, _ y: Double, _ s: Double) -> Rect { Rect(x, y, x + s, y + s) }

    func testBodyVisible() {
        // 4000x3000 frame, face 300 px: 10% of the height, 2.5+ face heights below the chin -> body in frame
        XCTAssertTrue(bodyVisible(face: box(1500, 800, 300), imageW: 4000, imageH: 3000))
        // close-up: face 1500 px of 3000 -> not body
        XCTAssertFalse(bodyVisible(face: box(1000, 300, 1500), imageW: 4000, imageH: 3000))
        // tiny face (60 px of 3000 = 2%)
        XCTAssertFalse(bodyVisible(face: box(1000, 500, 60), imageW: 4000, imageH: 3000))
        // face at the bottom edge: no torso below
        XCTAssertFalse(bodyVisible(face: box(1500, 2500, 300), imageW: 4000, imageH: 3000))
        // exactly 2.5 face heights below the chin counts
        XCTAssertTrue(bodyVisible(face: Rect(0, 100, 60, 160), imageW: 1000, imageH: 310))
        XCTAssertFalse(bodyVisible(face: Rect(0, 100, 60, 160), imageW: 1000, imageH: 309))
        XCTAssertFalse(bodyVisible(face: Rect(0, 0, 0, 0), imageW: 10, imageH: 10))
    }

    func testKeyIsOrderFreeAndOriented() {
        let e = LookExamples(person: "Me", nameA: "Me looking heavier", nameB: "Me looking fit", idsA: ["a"], idsB: ["b"])
        XCTAssertEqual(e.key, lookExamplesKey(person: "me", nameA: "Me looking fit", nameB: "me looking heavier"))
        XCTAssertEqual(e.oriented(first: "Me looking fit", second: "Me looking heavier")?.a, ["b"])
        XCTAssertEqual(e.oriented(first: "Me looking heavier", second: "Me looking fit")?.a, ["a"])
        XCTAssertNil(e.oriented(first: "Me tired", second: "Me looking fit"))
        XCTAssertTrue(e.ready)
        XCTAssertFalse(LookExamples(person: "me", nameA: "a", nameB: "b", idsA: ["x"]).ready)
        let d = try! JSONDecoder().decode(LookExamples.self, from: JSONEncoder().encode(e))
        XCTAssertEqual(d, e)
    }

    func testAssignsToCloserSideWithMargin() {
        let A: [[Float]] = [[1, 0.1, 0], [1, -0.1, 0.05], [0.9, 0, 0]]
        let B: [[Float]] = [[0, 1, 0.1], [0.05, 1, -0.1], [0, 0.9, 0]]
        let v: [String: [Float]] = ["a": [1, 0.05, 0], "b": [0, 1, 0], "mid": [1, 1, 0], "a2": [0.8, 0.3, 0]]
        let r = assignByExamples(vectors: v, examplesA: A, examplesB: B)
        XCTAssertTrue(r.separable)
        XCTAssertEqual(r.side["a"]!, 0)
        XCTAssertEqual(r.side["a2"]!, 0)
        XCTAssertEqual(r.side["b"]!, 1)
        XCTAssertNil(r.side["mid"]!)                 // equidistant: neither
        XCTAssertTrue(r.score["a"]! > 0 && r.score["b"]! < 0)
        XCTAssertGreaterThan(r.margin, exampleMarginFloor - 1e-12)
    }

    func testUnseparableExamplesAssignNothing() {
        // the two sets are the same cloud: no side may be claimed
        let A: [[Float]] = [[1, 0, 0], [0, 1, 0]], B: [[Float]] = [[1, 0, 0], [0, 1, 0]]
        let r = assignByExamples(vectors: ["x": [1, 0, 0]], examplesA: A, examplesB: B)
        XCTAssertFalse(r.separable)
        XCTAssertNil(r.side["x"]!)
        // empty side
        XCTAssertFalse(assignByExamples(vectors: ["x": [1, 0, 0]], examplesA: [], examplesB: B).separable)
    }

    func testSingleExampleEachUsesFixedMargin() {
        let r = assignByExamples(vectors: ["a": [1, 0.05], "b": [0.05, 1], "m": [1, 1]], examplesA: [[1, 0]], examplesB: [[0, 1]])
        XCTAssertEqual(r.margin, exampleMarginOneEach)
        XCTAssertEqual(r.side["a"]!, 0); XCTAssertEqual(r.side["b"]!, 1); XCTAssertNil(r.side["m"]!)
    }

    func testScaleInvariant() {
        let A: [[Float]] = [[1, 0], [2, 0.1]], B: [[Float]] = [[0, 1], [0.1, 3]]
        let r1 = assignByExamples(vectors: ["x": [1, 0.1]], examplesA: A, examplesB: B)
        let r2 = assignByExamples(vectors: ["x": [10, 1]], examplesA: A, examplesB: B)
        XCTAssertEqual(r1.score["x"]!, r2.score["x"]!, accuracy: 1e-6)
    }
}
