import XCTest
@testable import FindPicsCore

final class DeviceRuleTests: XCTestCase {
    private func gib(_ x: Double) -> UInt64 { UInt64(x * 1_073_741_824) }
    func testEightGigPhonesPassSixGigPhonesDoNot() {
        XCTAssertTrue(DeviceRule.isSupported(physicalMemoryBytes: gib(7.4)))     // 8 GB iPhone (15 Pro, 16, 16e, 17)
        XCTAssertTrue(DeviceRule.isSupported(physicalMemoryBytes: gib(7.9)))
        XCTAssertTrue(DeviceRule.isSupported(physicalMemoryBytes: gib(11.5)))    // 12 GB phones
        XCTAssertFalse(DeviceRule.isSupported(physicalMemoryBytes: gib(5.5)))    // 6 GB iPhone (15, 14 Pro)
        XCTAssertFalse(DeviceRule.isSupported(physicalMemoryBytes: gib(3.7)))    // 4 GB iPhone
        XCTAssertFalse(DeviceRule.isSupported(physicalMemoryBytes: 0))
    }
    func testRefusalTextOnlyWhenRefusing() {
        XCTAssertNil(DeviceRule.refusal(physicalMemoryBytes: gib(7.5)))
        let t = DeviceRule.refusal(physicalMemoryBytes: gib(5.5))
        XCTAssertNotNil(t)
        XCTAssertTrue(t!.contains("iPhone 15 Pro or newer"))
        XCTAssertTrue(t!.contains("6 GB"))
    }
}
