import XCTest
@testable import FindPicsCore

final class LookLabelsTests: XCTestCase {
    func mk(_ id: String, _ c: LookLabelChoice, a: String = "Me heavier", b: String = "Me fit", person: String = "Reza", t: Double = 0) -> LookLabel {
        LookLabel(id: id, box: [1, 2, 3, 4], imageW: 100, imageH: 200, label: c, time: t, person: person, nameA: a, nameB: b)
    }

    func testCountsAndAddReplace() {
        var s = LookLabelStore()
        s.add(mk("p1", .a)); s.add(mk("p2", .b)); s.add(mk("p3", .b)); s.add(mk("p4", .neither)); s.add(mk("p5", .notMe))
        XCTAssertEqual(s.counts(person: "Reza", nameA: "Me heavier", nameB: "Me fit"), LookLabelCounts(a: 1, b: 2, neither: 1, notMe: 1))
        s.add(mk("p1", .b))                                   // relabel replaces
        XCTAssertEqual(s.labels.count, 5)
        XCTAssertEqual(s.counts(person: "Reza", nameA: "Me heavier", nameB: "Me fit").b, 3)
    }

    func testCountsFollowCallersAlbumOrder() {
        var s = LookLabelStore()
        s.add(mk("p1", .a))                                   // a = "Me heavier"
        let c = s.counts(person: "reza", nameA: "me fit", nameB: "Me heavier")
        XCTAssertEqual(c, LookLabelCounts(a: 0, b: 1))
    }

    func testPairsAndPeopleAreSeparate() {
        var s = LookLabelStore()
        s.add(mk("p1", .a)); s.add(mk("p1", .a, a: "Tired", b: "Fresh")); s.add(mk("p2", .a, person: "Zain"))
        XCTAssertEqual(s.labelled(person: "Reza", nameA: "Me fit", nameB: "Me heavier"), ["p1"])
        XCTAssertEqual(s.labels.count, 3)
        XCTAssertTrue(s.uses("p1"))
    }

    func testUndoRemovesLatestOfThePairOnly() {
        var s = LookLabelStore()
        s.add(mk("p1", .a)); s.add(mk("p2", .b)); s.add(mk("x", .a, a: "Tired", b: "Fresh"))
        XCTAssertEqual(s.undo(person: "Reza", nameA: "Me heavier", nameB: "Me fit")?.id, "p2")
        XCTAssertEqual(s.undo(person: "Reza", nameA: "Me heavier", nameB: "Me fit")?.id, "p1")
        XCTAssertNil(s.undo(person: "Reza", nameA: "Me heavier", nameB: "Me fit"))
        XCTAssertEqual(s.labels.map(\.id), ["x"])
    }

    func testQueueSkipsLabelledAndRefusedKeepsOrder() {
        XCTAssertEqual(lookLabelQueue(walk: ["a", "b", "c", "d"], labelled: ["b"], refused: ["d"]), ["a", "c"])
    }

    func testRoundTrip() {
        var s = LookLabelStore(); s.add(mk("p/1", .notMe, t: 5))
        XCTAssertEqual(LookLabelStore.decode(s.encoded()!), s)
        XCTAssertNil(LookLabelStore.decode(Data("nope".utf8)))
    }

    func testProgressLine() {
        XCTAssertEqual(lookLabelProgressLine(done: 23), "23 labelled, aim for 100")
        XCTAssertTrue(lookLabelProgressLine(done: 100).hasPrefix("100 labelled, enough"))
    }

    func testFileStem() {
        XCTAssertEqual(lookLabelFileStem("AB12-CD/L0/001"), "AB12-CD__L0__001")
        XCTAssertEqual(lookLabelFileStem("a b"), "a_20_b")
        XCTAssertFalse(lookLabelFileStem("../../x").contains("/"))
        XCTAssertNotEqual(lookLabelFileStem("a/b"), lookLabelFileStem("a_b"))
        XCTAssertEqual(lookLabelFileStem(""), "photo")
    }
}
