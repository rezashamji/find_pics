import XCTest
@testable import FindPicsCore

final class LookFramesTests: XCTestCase {
    func testCropVectorKeySeparatesFramesOfOneVideo() {
        let b = [100.4, 50.2, 180.9, 160.1]
        XCTAssertNotEqual(cropVectorKey(id: "v", box: b, frameT: 2), cropVectorKey(id: "v", box: b, frameT: 6))
        XCTAssertNotEqual(cropVectorKey(id: "v", box: b, frameT: 2), cropVectorKey(id: "v", box: b, frameT: nil))
        XCTAssertEqual(cropVectorKey(id: "p", box: b, frameT: nil), "p|100,50,180,160")   // photos: the old key, cache stays valid
    }

    func testFaceFrameKey() {
        XCTAssertEqual(faceFrameKey(item: "p", frameT: nil), "p")
        XCTAssertNotEqual(faceFrameKey(item: "v", frameT: 4), faceFrameKey(item: "v", frameT: 8))
        XCTAssertEqual(faceFrameKey(item: "v", frameT: 4), faceFrameKey(item: "v", frameT: 4.0001))
    }

    func testBoxFractionMatchesPersonCropGeometryAndIsSizeIndependent() {
        // face found on a 640x360 frame; the card reads the frame at 1280x720: same fractions either way
        let box = [300.0, 80.0, 340.0, 130.0]
        let small = lookLabelBoxFraction(box: box, faceW: 640, faceH: 360, imageW: 640, imageH: 360)
        let big = lookLabelBoxFraction(box: box, faceW: 640, faceH: 360, imageW: 1280, imageH: 720)
        XCTAssertEqual(small.x, big.x, accuracy: 1e-6); XCTAssertEqual(small.y, big.y, accuracy: 1e-6)
        XCTAssertEqual(small.w, big.w, accuracy: 1e-6); XCTAssertEqual(small.h, big.h, accuracy: 1e-6)
        // and equals the judge's own geometry
        let (crop, b) = personCrop(face: Rect(300, 80, 340, 130), imageW: 640, imageH: 360)
        XCTAssertEqual(small.x, (crop.x1 + b.x1) / 640, accuracy: 1e-9)
        XCTAssertEqual(small.h, (b.y2 - b.y1) / 360, accuracy: 1e-9)
        XCTAssertTrue(small.x >= 0 && small.y >= 0 && small.x + small.w <= 1.0001 && small.y + small.h <= 1.0001)
    }

    func testBoxFractionUsesTheFramesOwnSizeNotThePosterSize() {
        // a portrait poster (720x1280) vs a landscape frame (1280x720): the same pixel box lands differently
        let box = [600.0, 200.0, 680.0, 290.0]
        let frame = lookLabelBoxFraction(box: box, faceW: 1280, faceH: 720, imageW: 1280, imageH: 720)
        let wrong = lookLabelBoxFraction(box: box, faceW: 720, faceH: 1280, imageW: 1280, imageH: 720)
        XCTAssertNotEqual(frame.x, wrong.x, accuracy: 0.01)
    }

    func testBoxFractionDegenerateInput() {
        let z = lookLabelBoxFraction(box: [1, 2], faceW: 10, faceH: 10, imageW: 10, imageH: 10)
        XCTAssertEqual(z.w, 0)
    }

    func testFrameTimeLabel() {
        XCTAssertEqual(frameTimeLabel(0), "0:00"); XCTAssertEqual(frameTimeLabel(42.4), "0:42")
        XCTAssertEqual(frameTimeLabel(65), "1:05"); XCTAssertEqual(frameTimeLabel(3669), "1:01:09")
    }

    func testLabelStoreRoundTripKeepsFrameT() throws {
        var s = LookLabelStore()
        s.add(LookLabel(id: "v1", box: [1, 2, 3, 4], imageW: 1280, imageH: 720, faceIndex: 0, frameT: 8.5, label: .a,
                        time: 1, person: "Reza", nameA: "Heavier", nameB: "Fit"))
        s.add(LookLabel(id: "p1", box: [1, 2, 3, 4], imageW: 100, imageH: 200, label: .b, time: 2, person: "Reza", nameA: "Heavier", nameB: "Fit"))
        let back = try XCTUnwrap(LookLabelStore.decode(try XCTUnwrap(s.encoded())))
        XCTAssertEqual(back, s)
        XCTAssertEqual(back.labels.first { $0.id == "v1" }?.frameT, 8.5)
        XCTAssertNil(back.labels.first { $0.id == "p1" }?.frameT)
    }

    func testOldLabelFileWithoutFrameTStillDecodes() throws {
        let json = #"{"labels":[{"id":"p","box":[1,2,3,4],"imageW":10,"imageH":20,"label":"a","time":1,"person":"R","nameA":"A","nameB":"B"}]}"#
        let s = try XCTUnwrap(LookLabelStore.decode(Data(json.utf8)))
        XCTAssertEqual(s.labels.count, 1); XCTAssertNil(s.labels[0].frameT)
    }
}

final class BodyCropTests: XCTestCase {
    func testBodyCropReachesBelowTheWaistAndBoxCoversBody() {
        let face = Rect(400, 100, 500, 220)                       // 100 x 120 face in a 1000 x 2000 photo
        let (crop, box) = personBodyCrop(face: face, imageW: 1000, imageH: 2000)
        XCTAssertEqual(crop.y2, 220 + 8 * 120)                    // ~8 face heights below the chin
        let (c0, _) = personCrop(face: face, imageW: 1000, imageH: 2000)
        XCTAssertGreaterThan(crop.y2, c0.y2)
        XCTAssertGreaterThan(box.y2 - box.y1, 6 * 120.0)          // the box is a body, not a head
        XCTAssertTrue(isBodyLook("Is the person in the red box looking heavier?"))
        XCTAssertFalse(isBodyLook("Does the person in the red box look tired?"))
    }
}
