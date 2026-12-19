// Which phones find pics runs on (App Store build, 12-19).
//
// The App Store can filter by OS and a few chip capabilities, not by memory, so the 8 GB requirement is enforced here:
// the app shows a plain refusal instead of loading ~3 GB of models and being killed mid-search. iPhone 15 Pro and
// every later Pro / base model with 8 GB report about 7.4-7.9 GiB of physical memory; 6 GB phones report ~5.5 GiB. The
// line is drawn at 7 GiB, between the two groups, so no 8 GB phone is turned away by rounding.
import Foundation

public enum DeviceRule {
    public static let minPhysicalMemoryBytes: UInt64 = 7 << 30
    public static let requirementText = "iPhone 15 Pro or newer (8 GB of memory)"

    public static func isSupported(physicalMemoryBytes: UInt64) -> Bool { physicalMemoryBytes >= minPhysicalMemoryBytes }

    /// The refusal, in the user's words; nil when the phone is fine.
    public static func refusal(physicalMemoryBytes: UInt64) -> String? {
        guard !isSupported(physicalMemoryBytes: physicalMemoryBytes) else { return nil }
        let gb = Double(physicalMemoryBytes) / 1_073_741_824
        return String(format: "find pics needs %@. This iPhone has about %.0f GB, which is not enough to run the on-phone AI without it being closed by iOS. Nothing was downloaded and none of your photos were read.",
                      requirementText, gb.rounded())
    }
}
