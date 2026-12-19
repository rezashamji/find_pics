// The on-phone index: one image vector per photo (videos: first ONE from the cover frame, later one per sampled frame:
// FindPicsCore/LazyVideo.swift), stored in the app's own container
// (Application Support), never anywhere else. Kept current: AppModel runs `update` at launch, when the library changes
// while the app is open (PHPhotoLibraryChangeObserver), and in the charger/idle background task. What to read and
// what may download from iCloud is decided by FindPicsCore (indexWork, iCloudDownloadAllowed).
import CoreImage
import CoreLocation
@preconcurrency import FindPicsCore
import Foundation
import os
import UIKit

/// One indexed photo / video: metadata only (dates, place, camera, flags, versions, face boxes). Its image vectors and
/// face fingerprints stay in the store's memory-mapped files (FindPicsCore.IndexStore, FindPicsCore.IndexRecord).
typealias IndexEntry = IndexRecord

/// Indexing progress for the screen: `downloading` = the iCloud pass; `faces` = the face upgrade (done = photos with
/// checked faces, total = photos with faces).
struct IndexProgress: Sendable { var done: Int; var total: Int; var downloading: Bool; var faces = false }

/// The frames pass (FindPicsCore/LazyVideo.swift), whole job: indexed videos past their cover frame (sweep 1 done,
/// stage >= 1) and sampled every 4 s (stage 2), of all indexed videos. Counted from the index, so it never goes down
/// across launches.
/// `unreadable`: videos the frames pass gave up on this launch (framesSkipped). Without it the banner cannot tell
/// "sweep 1 is still working" from "sweep 1 will never reach the total" (10-11: it said 39,578 of 39,579 for hours).
struct VideoFramesProgress: Sendable, Equatable {
    var sweep1Done: Int; var sweep2Done: Int; var videos: Int; var unreadable: Int = 0
    /// Clips long enough for sweep 2 at all (FindPicsCore.sweep2MinSeconds; M52): sweep 2's denominator.
    var longVideos: Int = 0
}

/// What one frames-pass read decodes (FindPicsCore/LazyVideo.swift). `full`: every 4 s (a video the first pass could
/// not read from its cover, or frames an older image preparation / face model made). `sweep1`: the middle and end
/// frames beside the cover vector, which stays as the t = 0 unit; when the cover had faces, t = 0 is decoded too, for
/// its FACES only (from the <= 1280 px movie, so they count as checked like every frame's; the cover's own faces came
/// from a 448 px still). `sweep2`: every 4 s, decoding only the times sweep 1's frames do not already answer.
enum FramesPlan: Sendable {
    case full
    case sweep1(cover: [Float], coverHasFaces: Bool)
    case sweep2(kept: [FrameUnit])
}

/// Re-embedding faces after a face-model change: `total` photos / videos with old-model faces when the pass began,
/// `done` re-embedded, `waiting` not readable now (e.g. in iCloud without Wi-Fi: retried on the charger).
/// `pass` numbers the passes (late progress reports of an older pass are ignored); `finished` = it ran to the end.
struct FaceReindexProgress: Sendable, Equatable {
    var done: Int; var total: Int; var waiting: Int; var running: Bool; var pass: Int; var finished = false
}

actor PhotoIndex {
    /// The binary store (FindPicsCore.IndexStore): metadata in RAM, vectors mapped from disk, saves append-only.
    private var store: IndexStore?
    /// False while face matching is off (FaceConsent): nothing that reads faces may write them, even a pass that was
    /// already in flight when the user switched it off.
    private var facesAllowed = true
    func setFacesAllowed(_ on: Bool) { facesAllowed = on }
    /// Face matching switched off: every stored face box and fingerprint goes (FindPicsCore IndexStore.eraseAllFaces).
    @discardableResult func eraseFaces() -> Int {
        guard load(), let s = store else { return 0 }
        do { return try s.eraseAllFaces() } catch { storeNote = "could not erase faces: \(error)"; return 0 }
    }
    /// Every indexed photo / video (metadata; no vectors). Empty until load().
    var entries: [String: IndexEntry] { store?.records ?? [:] }
    /// Assets not (fully) read yet and why (FindPicsCore.ReadOutcome); kept across launches so failed downloads wait
    /// for the charger task instead of stalling every launch.
    var notRead: [String: ReadOutcome] { store?.notRead ?? [:] }
    private var facePass = 0
    /// Face upgrade: photos that could not be read at faceReadSide this launch (retried by the charger task).
    private var upgradeSkipped = Set<String>()
    /// Frames pass: videos that could not be decoded this launch (retried by the charger task); they keep their cover frame.
    private var framesSkipped = Set<String>()
    /// This library's calibrated selfie cut; .nan = too few tagged photos to calibrate (M50).
    private var selfieCut: Float?
    /// M56: a cut forced for one measurement (the looser one), so the shipped selfie path - face filter and all -
    /// can be run at it and the two answers diffed. Nil = use the calibrated cut.
    private var selfieCutForced: Float?
    func forceSelfieCut(_ t: Float?) { selfieCutForced = t }
    private lazy var geocoder: Geocoder? = try? Geocoder()
    /// Developer line (-localSizes, MAC_INBOX M15): how the store opened, the one-time conversion, the last save error.
    private var storeNote = ""
    private let dir: URL = {
        let d = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()
    /// The old JSON index of builds before 10-07: converted once into the store, then deleted (derived data).
    private var file: URL { dir.appendingPathComponent("index.json") }
    private var notReadFile: URL { dir.appendingPathComponent("not_read.json") }
    private var storeDir: URL { dir.appendingPathComponent("index_store") }
    /// Image vectors: PE-Core-L-14-336 (1024); face fingerprints: AuraFace / buffalo_l (512). Both stored as Float16:
    /// cosine changes <= 3.2e-5 (image, 60k query x photo pairs) and <= 1.1e-4 (faces, 73M pairs), JOURNAL 10-07.
    static let storeConfig = IndexStore.Config(imageDim: 1024, faceDim: 512)

    /// Idempotent: the launch path and the background task may both ask. False when the index cannot be read now (e.g.
    /// the phone has not been unlocked since it restarted): then nothing may be indexed or saved. The first launch of
    /// this build converts the old index.json once (`progress` 0...1). A damaged store is derived data: it is removed
    /// and the library indexed again.
    @discardableResult func load(progress: @Sendable (Double) -> Void = { _ in }) -> Bool {
        if store != nil { return true }
        let t0 = Date()
        func open() throws {
            let (s, rep) = try IndexStore.openMigrating(dir: storeDir, legacyIndex: file, legacyNotRead: notReadFile,
                                                        config: PhotoIndex.storeConfig, progress: progress)
            store = s
            storeNote = String(format: "index store: %d entries opened in %.2f s", s.records.count, s.openStats.seconds)
            if let r = rep {
                storeNote += String(format: "; converted from index.json (%.0f MB) in %.1f s: %d entries, %d duplicates, %d unreadable%@",
                                    Double(r.jsonBytes) / 1e6, r.seconds, r.entries, r.duplicates, r.skipped, r.truncated ? ", file was cut off" : "")
            }
            if s.openStats.logBytesCut > 0 || s.openStats.imageRowsCut > 0 {
                storeNote += "; recovered from an interrupted save (\(s.openStats.imageRowsCut) unsaved photos dropped)"
            }
        }
        do { try open() }
        catch IndexStoreError.corrupt(let why) { storeNote = "index store damaged (\(why)): rebuilt"; return reset(after: t0, open) }
        catch IndexStoreError.incompatible(let why) { storeNote = "index store format changed (\(why)): rebuilt"; return reset(after: t0, open) }
        catch { storeNote = "index store not readable now: \(error)"; return false }
        storeNote += String(format: " (load %.2f s total)", Date().timeIntervalSince(t0))
        return true
    }

    private func reset(after t0: Date, _ open: () throws -> Void) -> Bool {
        let note = storeNote
        try? FileManager.default.removeItem(at: storeDir)
        do { try open() } catch { storeNote = note + "; reopen failed: \(error)"; return false }
        storeNote = note + "; " + storeNote
        return true
    }

    /// Makes the changes so far durable (append-only: new vectors + a journal group; FindPicsCore.IndexStore.commit).
    func save() {
        guard let s = store else { return }
        do { try s.commit() } catch { storeNote = "last save failed: \(error)" }
    }

    /// The developer line for -localSizes.
    func storeLine() -> String {
        guard let s = store else { return storeNote }
        return storeNote + String(format: "; on disk %.0f MB (%d image rows, %d face rows, %d dead)", Double(s.diskBytes) / 1e6,
                                  s.imageRows, s.faceRowCount, s.deadImageRows + s.deadFaceRows)
    }

    func add(_ e: FullIndexEntry) {
        do { try store?.put(e) } catch { storeNote = "could not add \(e.id): \(error)"; record(e.id, .unreadable) }
    }
    private func setNotRead(_ id: String, _ why: ReadOutcome?) { store?.setNotRead(id, why) }
    var count: Int { entries.count }
    var lowResCount: Int { entries.values.filter { $0.lowRes == true }.count }
    /// The "not searchable yet" line (nil when everything was read at full resolution).
    func summary() -> String? { notReadSummary(notRead, lowRes: lowResCount) }

    /// Photos / videos deleted from the library: out of the index (and of the not-read list).
    func remove(_ ids: [String]) {
        guard !ids.isEmpty, load() else { return }
        for id in ids { store?.remove(id); setNotRead(id, nil) }
        save()
    }

    /// Index what `indexWork` says for these assets: new ones from what is on the phone first (fast, the library is
    /// searchable soon; a video from its COVER FRAME only, like a photo: FindPicsCore/LazyVideo.swift), then the iCloud
    /// downloads if `purpose` allows them on the current network (re-checked per
    /// asset: leaving Wi-Fi stops the pass). `retryFailed`: also retry failed downloads (the charger task).
    /// Saves every 200 assets so a stop (or the background task's expiry) loses little.
    /// Then (face-model change) the faces of photos indexed with another face model are re-embedded, from what is on the
    /// phone after the local pass, and with downloads after the iCloud pass (reembedStaleFaces).
    /// Returns the last face re-embedding pass's final state (nil: none ran).
    @discardableResult
    func update(assets: [LibraryAsset], embedder: Embedder, faceEngine: FaceEngine?, purpose: FetchPurpose, retryFailed: Bool,
                progress: @Sendable (IndexProgress) -> Void,
                faceProgress: @Sendable (FaceReindexProgress) -> Void = { _ in }) async -> FaceReindexProgress? {
        guard load() else { return nil }
        var facePassResult: FaceReindexProgress? = nil
        let byId = Dictionary(assets.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        let work = indexWork(library: assets.map(\.id), indexedLowRes: entries.mapValues { $0.lowRes ?? false }, notRead: notRead,
                             downloads: false, retryFailed: retryFailed)
        // entries whose image vectors an older image preparation made: re-read and re-index them after the new ones
        // (they stay searchable with their old vectors meanwhile; one that cannot be read now is retried next time).
        // A video with frames is left to the frames pass (FindPicsCore.rereadInFirstPass).
        let local = work.local + assets.map(\.id).filter { id in
            entries[id].map { ($0.imageVersion ?? 1) != Embedder.imageVersion
                              && rereadInFirstPass(isVideo: $0.isVideo, framesPending: $0.videoFramesPending) } ?? false
        }
        var done = 0
        for id in local {
            if Task.isCancelled { break }
            if let a = byId[id] {
                let item = await PhotoIndex.prepare(a, embedder: embedder, faceEngine: faceEngine, purpose: .localOnly,
                                                    alreadyIndexed: entries[id] != nil, kept: keptFaces(a, faceEngine),
                                                    videoFrames: false)
                commit(a, item, faceEngine: faceEngine)
            }
            done += 1
            if done % 200 == 0 { save() }
            progress(IndexProgress(done: done, total: local.count, downloading: false))
        }
        save()
        if let fe = faceEngine, !Task.isCancelled {
            facePassResult = await reembedStaleFaces(faceEngine: fe, purpose: .localOnly, progress: faceProgress)
        }
        done = 0
        // again after the local pass: it just found which new assets are only in iCloud. Photos first, videos last
        // (FindPicsCore.downloadOrder); downloadParallel assets in flight, each read and embedded OFF the actor
        // (prepare), its entry added on the actor (commit). A save (every 200) no longer holds up the downloads: the
        // reads in flight keep going while the actor appends.
        let download = iCloudDownloadAllowed(purpose, NetworkState.shared.path)
            ? downloadOrder(downloadQueue(assets: assets, retryFailed: retryFailed),
                            videos: Set(assets.lazy.filter(\.isVideo).map(\.id)))
            : []
        if !download.isEmpty { progress(IndexProgress(done: 0, total: download.count, downloading: true)) }
        await withTaskGroup(of: PreparedResult.self) { g in
            var next = 0, inFlight = 0
            while true {
                while inFlight < downloadParallel, next < download.count, !Task.isCancelled,
                      iCloudDownloadAllowed(purpose, NetworkState.shared.path) {
                    let id = download[next]; next += 1
                    guard let a = byId[id] else { done += 1; continue }
                    let already = entries[id] != nil, kept = keptFaces(a, faceEngine)
                    g.addTask {
                        let t0 = Date()
                        let item = await PhotoIndex.prepare(a, embedder: embedder, faceEngine: faceEngine, purpose: purpose,
                                                            alreadyIndexed: already, kept: kept, videoFrames: false)
                        IndexTiming.record(a.isVideo ? "0 download-pass video cover (wall)" : "0 download-pass photo (wall)",
                                           Date().timeIntervalSince(t0))
                        return PreparedResult(asset: a, item: item)
                    }
                    inFlight += 1
                }
                guard let r = await g.next() else { break }
                inFlight -= 1
                commit(r.asset, r.item, faceEngine: faceEngine)
                done += 1
                if done % 200 == 0 { save() }
                progress(IndexProgress(done: done, total: download.count, downloading: true))
            }
        }
        save()
        if let fe = faceEngine, !Task.isCancelled, iCloudDownloadAllowed(purpose, NetworkState.shared.path), staleFaceCount() > 0 {
            facePassResult = await reembedStaleFaces(faceEngine: fe, purpose: purpose, progress: faceProgress) ?? facePassResult
        }
        return facePassResult
    }

    /// Photos / videos whose faces came from another face model than the shipped one.
    func staleFaceCount() -> Int { entries.values.filter { !$0.facesCurrent }.count }

    /// Face-model change: the faces each stale entry already has are re-embedded with `faceEngine` (same boxes; only
    /// photos / videos that had faces are re-read). Image vectors, places, dates are kept. All-or-nothing per entry:
    /// an entry is stamped with the new model only when every frame was re-read, so one entry never holds two models'
    /// vectors; one that cannot be read now stays stale (left out of face matching) and is retried on the next pass.
    @discardableResult
    func reembedStaleFaces(faceEngine fe: FaceEngine, purpose: FetchPurpose,
                           progress: @Sendable (FaceReindexProgress) -> Void) async -> FaceReindexProgress? {
        guard load() else { return nil }
        let stale = entries.values.filter { !$0.facesCurrent }.sorted { ($0.taken ?? 0) > ($1.taken ?? 0) }.map(\.id)  // newest first
        guard !stale.isEmpty else { return nil }
        facePass += 1
        var p = FaceReindexProgress(done: 0, total: stale.count, waiting: 0, running: true, pass: facePass)
        progress(p)
        for id in stale {
            if Task.isCancelled { break }
            guard let e = entries[id] else { continue }
            // (entries[id] checked again after the await: never bring back a photo deleted meanwhile)
            if facesAllowed, let new = await reembedded(e, faceEngine: fe, purpose: purpose), entries[id] != nil,
               (try? store?.replaceFaces(id, photo: new.photo, frames: new.frames, faceModel: fe.profile.id, faceSide: new.faceSide)) != nil {
                p.done += 1
            } else { p.waiting += 1 }
            if (p.done + p.waiting) % 200 == 0 { save() }
            if (p.done + p.waiting) % 20 == 0 { progress(p) }
        }
        save()
        p.running = false; p.finished = !Task.isCancelled
        progress(p)
        return p
    }

    /// The entry's faces re-embedded by `fe` (same boxes), or nil when the photo / a frame cannot be read now.
    private func reembedded(_ e: IndexEntry, faceEngine fe: FaceEngine, purpose: FetchPurpose) async -> NewFaces? {
        guard let old = try? store?.full(e.id) else { return nil }
        var out = NewFaces(photo: old.faces, frames: old.frames?.map(\.faces), faceSide: e.faceSide)
        if let units = old.frames {
            let ts = units.filter { !$0.faces.isEmpty }.map(\.t)
            guard let frames = await VideoFrames.frames(e.id, at: ts, purpose: purpose) else { return nil }
            var newFaces = units.map(\.faces)
            for k in units.indices where !units[k].faces.isEmpty {
                guard let ci = frames[units[k].t], let cg = CIContext().createCGImage(ci, from: ci.extent),
                      let fs = try? fe.reembed(units[k].faces, in: cg) else { return nil }
                newFaces[k] = fs
            }
            out.frames = newFaces
        }
        if let fs = old.faces, !fs.isEmpty {
            let cg: CGImage, side: Double
            switch await PhotoLibrary.read(e.id, side: CGFloat(indexReadSide), purpose: purpose) {
            case .full(let ui): guard let c = ui.cgImage else { return nil }; cg = c; side = indexReadSide
            case .notFull(let standIn, _):
                // indexed from a stand-in: its faces were found on a smaller local copy, which is still fine to re-read
                guard e.lowRes == true, let c = standIn?.cgImage else { return nil }
                cg = c; side = Double(max(c.width, c.height))
            }
            guard let new = try? fe.reembed(fs, in: cg) else { return nil }
            out.photo = new
            out.faceSide = min(e.faceSideEffective, side)   // vectors from a small read: the face upgrade re-reads it
        }
        return out
    }

    // MARK: face upgrade

    /// Photos with faces (not videos) and how many of them have checked faces (read at faceReadSide).
    func faceUpgradeCounts() -> (checked: Int, total: Int) {
        var c = 0, t = 0
        for e in entries.values where !e.isVideo && e.hasPhotoFaces { t += 1; if e.facesFullSize { c += 1 } }
        return (c, t)
    }

    /// Photos whose faces all came from a small read: people searches do not decide on them yet (FindPicsCore.matchPerson).
    /// Also cover-frame-only videos with faces (a 448 px still): decided once the frames pass reads their 1280 px frames.
    func uncheckedFaceItems() -> Set<String> {
        Set(entries.values.lazy.filter { $0.needsFaceUpgrade || ($0.videoFramesPending && $0.hasFaces) }.map(\.id))
    }

    /// FACE UPGRADE (FindPicsCore/FaceUpgrade.swift): photos whose faces were found on a read smaller than faceReadSide
    /// are read again at faceReadSide (downloading when `purpose` allows it on the current network, re-checked before
    /// each new read), their faces detected and embedded again, and the entry's faces replaced in one step (image
    /// vector, place, dates kept). Newest first, faceUpgradeParallel reads in flight, saved every 200. `limit`: at most
    /// that many photos (the foreground works in chunks). A photo that cannot be read now is not tried again this launch
    /// unless `retryFailed` (the charger task). Returns how many photos still need it (not counting skipped ones) and
    /// which were upgraded (saved people whose reference faces are there are re-derived: PeopleStore.refreshAfterUpgrade).
    @discardableResult
    func upgradeFaces(faceEngine fe: FaceEngine, purpose: FetchPurpose, limit: Int? = nil, retryFailed: Bool,
                      progress: @Sendable (IndexProgress) -> Void) async -> FaceUpgradeRun {
        guard load() else { return FaceUpgradeRun(left: 0, upgraded: []) }
        if retryFailed { upgradeSkipped = [] }
        let all = faceUpgradeWork(entries.values.map { (id: $0.id, taken: $0.taken, needsUpgrade: $0.needsFaceUpgrade) },
                                  skip: upgradeSkipped)
        let todo = limit.map { Array(all.prefix($0)) } ?? all
        guard !todo.isEmpty, iCloudDownloadAllowed(purpose, NetworkState.shared.path) else {
            return FaceUpgradeRun(left: all.count, upgraded: [])
        }
        let (checked0, total) = faceUpgradeCounts()
        var upgraded = 0, tried = 0, next = 0, upgradedIds = Set<String>()
        progress(IndexProgress(done: checked0, total: total, downloading: false, faces: true))
        await withTaskGroup(of: UpgradedFaces.self) { g in
            while next < todo.count && next < faceUpgradeParallel {
                let id = todo[next]; next += 1
                g.addTask { await PhotoIndex.readFaces(id, faceEngine: fe, purpose: purpose) }
            }
            while let r = await g.next() {
                tried += 1
                // checked again after the await: deleted meanwhile -> not brought back; already upgraded -> left alone
                if facesAllowed, let fs = r.faces, let e = entries[r.id], e.needsFaceUpgrade,
                   (try? store?.replaceFaces(r.id, photo: fs, frames: nil, faceModel: fe.profile.id, faceSide: faceReadSide)) != nil {
                    upgraded += 1; upgradedIds.insert(r.id)
                } else if r.faces == nil { upgradeSkipped.insert(r.id) }
                if tried % 200 == 0 { save() }
                if tried % 5 == 0 || tried == todo.count {
                    progress(IndexProgress(done: checked0 + upgraded, total: total, downloading: false, faces: true))
                }
                if next < todo.count, !Task.isCancelled, iCloudDownloadAllowed(purpose, NetworkState.shared.path) {
                    let id = todo[next]; next += 1
                    g.addTask { await PhotoIndex.readFaces(id, faceEngine: fe, purpose: purpose) }
                }
            }
        }
        save()
        return FaceUpgradeRun(left: entries.values.filter { $0.needsFaceUpgrade && !upgradeSkipped.contains($0.id) }.count,
                              upgraded: upgradedIds)
    }

    // MARK: frames pass (FindPicsCore/LazyVideo.swift)

    /// Videos indexed from their cover frame only so far (the album notes: FindPicsCore.coverFrameOnlyNote).
    func coverFrameOnlyIds() -> Set<String> { Set(entries.values.lazy.filter(\.videoFramesPending).map(\.id)) }

    /// Indexed videos past sweep 1 and past sweep 2, of all indexed videos (the banner's whole-job counts).
    func videoFramesCounts() -> VideoFramesProgress {
        var p = VideoFramesProgress(sweep1Done: 0, sweep2Done: 0, videos: 0)
        for e in entries.values where e.isVideo {
            p.videos += 1
            let st = e.videoFramesStage ?? 0
            if st >= 1 { p.sweep1Done += 1 }
            if st >= 2 { p.sweep2Done += 1 }
            if (PhotoIndex.clipSeconds(e) ?? 0) >= sweep2MinSeconds { p.longVideos += 1 }
        }
        p.unreadable = framesSkipped.count
        return p
    }

    /// The selfie cut for THIS library: the lowest score whose selfies are >= 95% really front-camera among the
    /// photos whose camera tag we know (M50 step 2). Computed once per launch; nil when there are too few tagged
    /// photos to calibrate on, in which case the detector is not used at all rather than trusted blind.
    func selfieThreshold(_ det: SelfieDetector) -> Float? {
        if let f = selfieCutForced { return f }
        if let t = selfieCut { return t.isFinite ? t : nil }
        var tagged = [String: IndexEntry]()
        for (id, e) in entries where !e.isVideo && e.isScreenshot != true {
            if e.camera == "front" || e.camera == "back" { tagged[id] = e }
        }
        let frontCount = tagged.values.reduce(0) { $0 + ($1.camera == "front" ? 1 : 0) }
        guard tagged.count >= 200, frontCount >= 50 else { selfieCut = .nan; return nil }
        let ids = Array(tagged.keys), front = ids.map { tagged[$0]?.camera == "front" }
        let scored = selfieScores(det, ids: ids)
        let labelled = scored.compactMap { (k, v) -> (score: Float, isFront: Bool)? in
            front.indices.contains(k) ? (score: v, isFront: front[k]) : nil
        }
        // 0.85, SETTLED BY MEASUREMENT, NOT PREFERENCE (M56, 10-12 23:15). Two bands, 25 uniform draws each, from
        // the photos each looser cut would ADD - the marginal ones, never the easy ones, which is the correction
        // the cluster made to my reasoning after I read 25/25 above the cut as "the cut is too strict".
        //   0.95 -> 0.90 band: 25/25 right  (rule: >= 20 keep)    selfies 5,454 -> 11,270
        //   0.90 -> 0.85 band: 22/25 right  (>= 20 keep, >= 23 go looser)  11,270 -> 13,712
        // 22 is not 23, so it stops here. Reza rated by the human definition he stated: "photos i took of myself,
        // mostly flipped camera or sometimes mirror selfies" - NOT every photo he appears in, which is also what
        // the product should return (the detector's own training labels are EXIF front-camera, narrower than this).
        // Of the last 2,442 added, about 1,679-2,379 are real.
        // (previous reasoning, kept because it was the first step of the same procedure:)
        // 0.90, NOT 0.95 (M56, decided by measurement 10-12 23:05): Reza answered 25 uniform draws from the band
        // the 0.90 cut would ADD - the marginal photos, not the easy ones - and every one was a real selfie
        // (25/25, 95% range 86.3-100%). The cluster's rule was >= 20/25 to keep it. It takes his selfies from
        // 5,454 to 11,270, of which about 5,018-5,816 of the 5,816 added are real.
        let t = FindPicsCore.selfieCut(labelled, precision: 0.85)?.cut
        selfieCut = t ?? .nan
        return t
    }

    /// Of `ids`, those the detector scores at or above `threshold`, best first.
    func selfieLikely(_ det: SelfieDetector, ids: [String], threshold: Float) -> [String] {
        let scored = selfieScores(det, ids: ids)
        return scored.filter { $0.value >= threshold }
            .sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
            .compactMap { ids.indices.contains($0.key) ? ids[$0.key] : nil }
    }

    /// Same as `selfieScores`, for callers outside the index (M56's cut sweep).
    func selfieScoresFor(_ det: SelfieDetector, ids: [String]) -> [Int: Float] { selfieScores(det, ids: ids) }

    /// One dot product per photo on its stored image vector: index into `ids` -> selfie logit.
    private func selfieScores(_ det: SelfieDetector, ids: [String]) -> [Int: Float] {
        let (units, unitItem, _) = units(ids: ids)
        var out = [Int: Float]()
        guard units.count > 0 else { return out }
        units.withRows(0, units.count) { buf in
            let dim = units.dim
            for u in 0..<units.count where out[unitItem[u]] == nil {
                out[unitItem[u]] = det.logit(UnsafeBufferPointer(rebasing: buf[(u * dim)..<((u + 1) * dim)]))
            }
        }
        return out
    }

    /// How long a clip is, from its own sampled frame times: sweep 1 lays its last frame at duration - 0.05
    /// (FindPicsCore.videoSampleTimes), so the largest frame time plus that gap is the length to within a frame.
    /// nil for a video with no frames yet (cover only) - it gets sweep 2 once sweep 1 has measured it.
    static func clipSeconds(_ e: IndexEntry) -> Double? {
        guard let ts = e.frameTs, let last = ts.max(), last > 0 else { return nil }
        return last + 0.05
    }

    /// What a frames-pass read of this entry decodes for `sweep` (see FramesPlan), or nil when it is gone. Sweep 2 keeps
    /// sweep 1's frames only when they are current (this image preparation and face model); otherwise it samples in full.
    private func framesPlan(_ id: String, sweep: Int, faceModel: String?) -> FramesPlan? {
        guard let e = entries[id] else { return nil }
        if sweep == 1 {
            guard e.videoFramesStage == 0, let cover = try? store?.vector(id) else { return .full }
            return .sweep1(cover: cover, coverHasFaces: e.hasPhotoFaces)
        }
        if e.videoFramesStage == 1, (e.imageVersion ?? 1) == Embedder.imageVersion, e.faceModel == faceModel,
           let kept = (try? store?.full(id))?.frames {
            return .sweep2(kept: kept)
        }
        return .full
    }

    /// FRAMES PASS, two sweeps (FindPicsCore/LazyVideo.swift): sweep 1 gives EVERY cover-frame-only video its middle
    /// and end frames beside the cover vector (stage 1); only once no cover-only video is left to try does sweep 2
    /// sample every 4 s, keeping sweep 1's frames (stage 2; videos whose frames an older image preparation made are
    /// re-sampled in full there too). Each entry's units are replaced in one store put (IndexStore.replaceWithFrames).
    /// Runs after the cover-frame pass. Newest first within a sweep, downloadParallel videos in flight (reads and
    /// downloads overlap; embedding takes modelGate), saved every 200. `purpose` decides whether a movie only in iCloud
    /// may download (its medium-quality derivative: FindPicsCore.videoDownload). A video that cannot be read now keeps
    /// what it has and is not tried again this launch unless `retryFailed` (the charger task). `limit`: at most that
    /// many videos (the foreground works in chunks). Returns how many are still waiting (not counting skipped ones).
    @discardableResult
    func sampleVideoFrames(embedder: Embedder, faceEngine: FaceEngine?, purpose: FetchPurpose, limit: Int? = nil,
                           retryFailed: Bool, progress: @Sendable (VideoFramesProgress) -> Void) async -> Int {
        guard load() else { return 0 }
        if retryFailed { framesSkipped = [] }
        func work() -> [VideoFramesTask] {
            videoFramesWork(entries.values.filter(\.isVideo).map {
                VideoFramesItem(id: $0.id, taken: $0.taken, stage: $0.videoFramesStage ?? 0,
                                staleImage: ($0.imageVersion ?? 1) != Embedder.imageVersion,
                                duration: PhotoIndex.clipSeconds($0))
            }, skip: framesSkipped)
        }
        let all = work()
        let todo = limit.map { Array(all.prefix($0)) } ?? all
        var counts = videoFramesCounts()
        progress(counts)
        guard !todo.isEmpty else { return 0 }
        let faceModel = faceEngine?.profile.id
        await withTaskGroup(of: SampledFrames.self) { g in
            var next = 0, inFlight = 0, tried = 0
            while true {
                while inFlight < downloadParallel, next < todo.count, !Task.isCancelled {
                    let task = todo[next]; next += 1
                    let stage0 = entries[task.id]?.videoFramesStage
                    let plan = framesPlan(task.id, sweep: task.sweep, faceModel: faceModel)
                    let coverVersion = entries[task.id]?.imageVersion
                    g.addTask {
                        guard let plan else {
                            return SampledFrames(id: task.id, stage0: stage0, units: nil, partial: false, version: nil)
                        }
                        let t0 = Date()
                        let (units, _) = await PhotoIndex.frameUnits(task.id, embedder: embedder, faceEngine: faceEngine,
                                                                     purpose: purpose, plan: plan)
                        IndexTiming.record("0 frames-pass video sweep \(task.sweep) (wall)", Date().timeIntervalSince(t0))
                        // sweep 1 keeps the cover's vector, so the entry keeps the cover's image preparation (a stale
                        // cover is then re-sampled in full by sweep 2)
                        if case .sweep1 = plan {
                            return SampledFrames(id: task.id, stage0: stage0, units: units, partial: true, version: coverVersion)
                        }
                        return SampledFrames(id: task.id, stage0: stage0, units: units, partial: false,
                                             version: Embedder.imageVersion)
                    }
                    inFlight += 1
                }
                guard let r = await g.next() else { break }
                inFlight -= 1; tried += 1
                // checked again after the await: a video deleted meanwhile is not brought back, and one whose stage
                // changed meanwhile (e.g. its cover re-read by the first pass) is left to the next round
                let now = entries[r.id]?.videoFramesStage
                if let u0 = r.units, let st = now, st == r.stage0,
                   (try? store?.replaceWithFrames(r.id, frames: facesAllowed ? u0 : u0.map { FrameUnit(t: $0.t, vector: $0.vector, faces: []) }, faceModel: faceModel, imageVersion: r.version,
                                                  partial: r.partial)) != nil {
                    if st == 0 { counts.sweep1Done += 1 }
                    if st < 2 && !r.partial { counts.sweep2Done += 1 }
                } else { framesSkipped.insert(r.id) }
                if tried % 200 == 0 { save() }
                if tried % 5 == 0 || tried == todo.count { progress(counts) }
            }
        }
        save()
        progress(videoFramesCounts())
        return work().count
    }

    /// Per photo / video with faces: the long side of the read its faces came from (IndexEntry.faceSideEffective).
    func faceSidesByItem() -> [String: Double] {
        var out = [String: Double]()
        for (id, e) in entries where e.hasFaces { out[id] = e.faceSideEffective }
        return out
    }

    /// The current faces of these photos (shipped face model only; videos and stale-model entries left out), for
    /// re-deriving saved people after the face upgrade (FindPicsCore.refsAfterUpgrade).
    func photoFaces(_ ids: Set<String>) -> [String: SourcePhotoFaces] {
        var out = [String: SourcePhotoFaces]()
        for id in ids {
            guard let e = entries[id], !e.isVideo, e.facesCurrent,
                  let fs = try? store?.detectedFaces(e.faces.filter { $0.frame == nil }) else { continue }
            out[id] = SourcePhotoFaces(side: e.faceSideEffective, faces: fs.map {
                FaceCandidate(box: $0.box, imageW: $0.imageW, imageH: $0.imageH, embedding: $0.embedding) })
        }
        return out
    }

    /// One face-upgrade read (off the actor: faceUpgradeParallel of these run at once): the photo at faceReadSide and
    /// its faces, or nil faces when it cannot be read at that size now (never a smaller stand-in).
    private static func readFaces(_ id: String, faceEngine fe: FaceEngine, purpose: FetchPurpose) async -> UpgradedFaces {
        guard case .full(let ui) = await PhotoLibrary.read(id, side: CGFloat(faceReadSide), purpose: purpose),
              let cg = ui.cgImage, let fs = try? fe.faces(in: cg) else { return UpgradedFaces(id: id, faces: nil) }
        return UpgradedFaces(id: id, faces: fs)
    }

    /// The download queue (FindPicsCore.indexWork, downloads allowed), library order.
    func downloadQueue(assets: [LibraryAsset], retryFailed: Bool) -> [String] {
        guard load() else { return [] }
        return indexWork(library: assets.map(\.id), indexedLowRes: entries.mapValues { $0.lowRes ?? false }, notRead: notRead,
                         downloads: true, retryFailed: retryFailed).download
    }

    /// Re-read for a new image preparation only (imageVersion): faces this face model already found on a full-size
    /// read are kept; the 448 px read would only make them worse (FindPicsCore.faceReadSide). nil: detect again.
    private func keptFaces(_ a: LibraryAsset, _ faceEngine: FaceEngine?) -> [DetectedFace]? {
        guard let fe = faceEngine, !a.isVideo, let old = entries[a.id], !old.isVideo, old.facesKnown, old.facesFullSize,
              (old.faceModel ?? legacyFaceModel) == fe.profile.id, (old.imageVersion ?? 1) != Embedder.imageVersion
        else { return nil }
        return try? store?.detectedFaces(old.faces.filter { $0.frame == nil })
    }

    /// Core ML / Vision work of the index passes, one asset at a time (MLModel's synchronous prediction is not
    /// documented as safe to call concurrently on one instance; it also bounds memory to one asset's frames). Reads
    /// and downloads do not take it, so downloadParallel of them still overlap.
    static let modelGate = AsyncGate()

    /// Read one asset and compute its vectors and faces, OFF the index actor (the download pass runs
    /// downloadParallel of these at once). `alreadyIndexed`: a stand-in never replaces an entry. `kept`: keptFaces.
    /// `videoFrames` false (the first pass): a video is read like a photo, from its cover frame (one 448 px resizeMode
    /// .fast image request; PhotoKit holds that still locally like a photo's rendition, so no movie is decoded or
    /// downloaded); the frames pass samples it later (sampleVideoFrames). A video whose cover frame PhotoKit cannot give
    /// at all falls back to sampling. Network requests per asset: photo / cover = one image request (PhotoLibrary.read;
    /// local first, then with network); video frames = one AVAsset request (VideoFrames.avAsset; local first, then the
    /// medium-quality derivative for indexing). The EXIF camera read never downloads (and is skipped for videos).
    static func prepare(_ a: LibraryAsset, embedder: Embedder, faceEngine: FaceEngine?, purpose: FetchPurpose,
                        alreadyIndexed: Bool, kept: [DetectedFace]?, videoFrames: Bool) async -> PreparedItem {
        if a.isVideo && videoFrames {           // several moments of the video, each with its vector and faces
            let (units, why) = await frameUnits(a.id, embedder: embedder, faceEngine: faceEngine, purpose: purpose)
            guard let u = units else { return .notRead(why) }
            return .entry(PreparedEntry(vector: u[0].vector, faces: nil, frames: u, camera: nil, lowRes: false,
                                        standInWhy: nil, faceSide: nil))
        }
        let item = await prepareStill(a, embedder: embedder, faceEngine: faceEngine, purpose: purpose,
                                      alreadyIndexed: alreadyIndexed, kept: kept)
        if a.isVideo, case .notRead(.unreadable) = item {
            return await prepare(a, embedder: embedder, faceEngine: faceEngine, purpose: purpose, alreadyIndexed: alreadyIndexed,
                                 kept: nil, videoFrames: true)
        }
        return item
    }

    /// A video's frames for `plan` (FramesPlan; .full = FindPicsCore.videoSampleTimes), each with its image vector and
    /// faces; nil + why when the movie cannot be read now. Holds modelGate while embedding (one video's frames at a time).
    static func frameUnits(_ id: String, embedder: Embedder, faceEngine: FaceEngine?, purpose: FetchPurpose,
                           plan: FramesPlan = .full) async -> ([FrameUnit]?, ReadOutcome) {
        let (av, why) = await VideoFrames.avAsset(id, purpose: purpose)
        guard let asset = av else { return (nil, why ?? .unreadable) }
        let coverFacesFirst: Bool, kept: [FrameUnit]
        switch plan {
        case .full: coverFacesFirst = false; kept = []
        case .sweep1(_, let f): coverFacesFirst = f; kept = []
        case .sweep2(let k): coverFacesFirst = false; kept = k
        }
        let have = kept.filter { $0.t > 0 }.map(\.t)
        await modelGate.acquire()
        let t0 = Date()
        var units = [FrameUnit](), coverFaces = [DetectedFace]()
        let ctx = CIContext()
        func faces(_ im: CIImage) -> [DetectedFace] {
            guard let fe = faceEngine, let c = ctx.createCGImage(im, from: im.extent) else { return [] }
            return (try? fe.faces(in: c)) ?? []
        }
        let got = await VideoFrames.sampleEach(asset, times: { d in
            switch plan {
            case .full: return videoSampleTimes(duration: d)
            case .sweep1: return (coverFacesFirst ? [0.0] : [Double]()) + videoSweep1Times(duration: d)
            case .sweep2: return videoSweep2Times(duration: d, have: have)
            }
        }) { k, t, cg in
            let im = CIImage(cgImage: cg)
            if coverFacesFirst && k == 0 { coverFaces = faces(im); return }   // t = 0: the cover's faces only
            guard let v = try? embedder.vector(of: im) else { return }
            units.append(FrameUnit(t: t, vector: v, faces: faces(im)))
        }
        modelGate.release()
        IndexTiming.record("7 video frames + vectors + faces", Date().timeIntervalSince(t0))
        // unreadable: no duration, or none of the frames asked for came out (sweep 1 of a clip under 1 s asks for none)
        guard let got, got.requested == 0 || got.delivered > 0 else { return (nil, .unreadable) }
        switch plan {
        case .full:
            return units.isEmpty ? (nil, .unreadable) : (units, .unreadable)
        case .sweep1(let cover, _):
            return ([FrameUnit(t: 0, vector: cover, faces: coverFaces)] + units, .unreadable)
        case .sweep2:
            return units.isEmpty ? (nil, .unreadable)
                : (framesAfterSweep2(duration: got.duration, decoded: units, sweep1: kept), .unreadable)
        }
    }

    /// A photo, or a video's cover frame, read at indexReadSide: its image vector and faces.
    private static func prepareStill(_ a: LibraryAsset, embedder: Embedder, faceEngine: FaceEngine?, purpose: FetchPurpose,
                                     alreadyIndexed: Bool, kept: [DetectedFace]?) async -> PreparedItem {
        let img: UIImage, lowRes: Bool, standInWhy: ReadOutcome?
        switch await IndexTiming.measureAsync("1 PhotoLibrary.read", { await PhotoLibrary.read(a.id, side: CGFloat(indexReadSide), purpose: purpose) }) {
        case .full(let ui): img = ui; lowRes = false; standInWhy = nil
        case .notFull(let standIn, let why):
            // a smaller local copy keeps the photo searchable until its original downloads (never shown to the judge)
            guard let s = standIn, max(PhotoLibrary.pixelSize(s).0, PhotoLibrary.pixelSize(s).1) >= minStandInSide,
                  !alreadyIndexed else { return .notRead(why) }
            img = s; lowRes = true; standInWhy = why
        }
        guard let cg = img.cgImage else { return .notRead(.unreadable) }
        // never download for the camera tag: EXIF needs the whole original (170k iCloud originals on Reza's phone);
        // iCloud-only photos get camera "" (selfie scope then misses them; known gap, JOURNAL 10-07). Videos: none
        // (an image-data request on a video gives no EXIF; the frames path never had one either).
        var cam: String? = nil
        if !a.isVideo {
            cam = await IndexTiming.measureAsync("4 PhotoLibrary.camera (EXIF)", { await PhotoLibrary.camera(a.id, network: false) })
        }
        await modelGate.acquire()
        let (vector, faces, faceSide) = computePhoto(cg, lowRes: lowRes, embedder: embedder, faceEngine: faceEngine, kept: kept)
        modelGate.release()
        guard let v = vector else { return .notRead(.unreadable) }
        return .entry(PreparedEntry(vector: v, faces: faces, frames: nil, camera: cam, lowRes: lowRes, standInWhy: standInWhy,
                                    faceSide: faceSide))
    }

    /// The image vector and faces of one photo read (synchronous: runs while holding modelGate).
    private static func computePhoto(_ cg: CGImage, lowRes: Bool, embedder: Embedder, faceEngine: FaceEngine?,
                                     kept: [DetectedFace]?) -> (vector: [Float]?, faces: [DetectedFace]?, faceSide: Double?) {
        guard let v = try? IndexTiming.measure("2 embedder.vector", { try embedder.vector(of: CIImage(cgImage: cg)) }) else {
            return (nil, nil, nil)
        }
        guard let fe = faceEngine else { return (v, nil, nil) }
        if let kept { return (v, kept, faceReadSide) }
        let faces = try? IndexTiming.measure("3 faces(in:) Vision+AuraFace", { try fe.faces(in: cg) })
        return (v, faces, recordedFaceSide(full: !lowRes, requested: indexReadSide, gotLongSide: Double(max(cg.width, cg.height))))
    }

    /// Add what `prepare` read (on the actor), or record why not.
    private func commit(_ a: LibraryAsset, _ item: PreparedItem, faceEngine: FaceEngine?) {
        guard case .entry(let e) = item else {
            if case .notRead(let why) = item { record(a.id, why) }
            return
        }
        if e.lowRes {
            // checked again: an entry made while this read was in flight is never replaced by a stand-in
            if entries[a.id] != nil { record(a.id, e.standInWhy ?? .downloadFailed); return }
            setNotRead(a.id, e.standInWhy)
        }
        let cal = Calendar.current
        let lm = a.created.map { cal.component(.hour, from: $0) * 60 + cal.component(.minute, from: $0) }
        let tAdd = Date()
        add(FullIndexEntry(id: a.id, isVideo: a.isVideo, taken: a.created?.timeIntervalSince1970, localMinutes: lm,
                           lat: a.location?.coordinate.latitude, lon: a.location?.coordinate.longitude, vector: e.vector,
                           faces: facesAllowed ? e.faces : nil,
                           place: a.location.flatMap { geocoder?.placeText(lat: $0.coordinate.latitude, lon: $0.coordinate.longitude) },
                           frames: facesAllowed ? e.frames : e.frames?.map { FrameUnit(t: $0.t, vector: $0.vector, faces: []) },
                           camera: e.camera, isScreenshot: a.isScreenshot, lowRes: e.lowRes ? true : nil,
                           faceModel: facesAllowed ? faceEngine?.profile.id : nil, imageVersion: Embedder.imageVersion,
                           faceSide: facesAllowed ? e.faceSide : nil))
        IndexTiming.record("5 add + save store", Date().timeIntervalSince(tAdd))
        if !e.lowRes { setNotRead(a.id, nil) }
    }

    private func record(_ id: String, _ why: ReadOutcome) {
        guard PhotoLibrary.asset(id) != nil else { setNotRead(id, nil); return }   // deleted meanwhile
        // a stand-in already indexed stays; only its not-read reason changes
        setNotRead(id, why)
    }

    // FindPicsCore.LibraryItem spelled out: DeveloperToolsSupport (in scope via the app's SwiftUI/UIKit imports)
    // also exports a LibraryItem, so the bare name is ambiguous here.
    func libraryItems(order: [String]) -> [FindPicsCore.LibraryItem] {
        order.compactMap { entries[$0] }.map {
            FindPicsCore.LibraryItem(id: $0.id, media: $0.isVideo ? "video" : "photo", taken: $0.taken, localMinutes: $0.localMinutes, place: $0.place,
                                     camera: $0.camera ?? "", isScreenshot: $0.isScreenshot ?? false)
        }
    }
}

/// One frames-pass read (sampleVideoFrames), handed back to the actor: the units (nil: not readable now), the stage the
/// entry had when the read began, whether these are sweep 1's units, and the image preparation to record.
struct SampledFrames: Sendable { let id: String; let stage0: Int?; let units: [FrameUnit]?; let partial: Bool; let version: Int? }

/// One face-upgrade run: photos still waiting (not counting ones skipped this launch) and the ones upgraded.
struct FaceUpgradeRun: Sendable { let left: Int; let upgraded: Set<String> }

/// One asset read and embedded off the index actor (PhotoIndex.prepare), handed to the actor once (commit).
enum PreparedItem: Sendable {
    case entry(PreparedEntry)
    case notRead(ReadOutcome)
}

struct PreparedEntry: Sendable {
    var vector: [Float]
    var faces: [DetectedFace]?
    var frames: [FrameUnit]?
    var camera: String?
    var lowRes: Bool
    var standInWhy: ReadOutcome?        // the stand-in's reason (lowRes only)
    var faceSide: Double?
}

struct PreparedResult: Sendable { let asset: LibraryAsset; let item: PreparedItem }

/// A FIFO async mutex: waiting tasks SUSPEND (a blocking lock would hold one of the few cooperative threads per waiter).
final class AsyncGate: Sendable {
    private struct State: Sendable { var busy = false; var waiters: [CheckedContinuation<Void, Never>] = [] }
    private let state = OSAllocatedUnfairLock(initialState: State())

    func acquire() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let now = state.withLock { s -> Bool in
                if s.busy { s.waiters.append(c); return false }
                s.busy = true; return true
            }
            if now { c.resume() }
        }
    }

    func release() {
        let next = state.withLock { s -> CheckedContinuation<Void, Never>? in
            if s.waiters.isEmpty { s.busy = false; return nil }
            return s.waiters.removeFirst()      // ownership passes straight to the next waiter (busy stays true)
        }
        next?.resume()
    }
}

/// One face-upgrade result handed from a reading task to the index actor.
struct UpgradedFaces: Sendable { let id: String; let faces: [DetectedFace]? }

/// An entry's faces after re-embedding: the photo's, each video frame's, and the read size they came from.
struct NewFaces { var photo: [DetectedFace]?; var frames: [[DetectedFace]]?; var faceSide: Double? }


extension PhotoIndex {
    /// Every face in the library made by face model `model` (default: the shipped one; vectors of two models are never
    /// returned together): fingerprints (mapped rows, not copied), the photo each is in, size and detector confidence.
    func allFaces(model: String = FaceProfile.shipped.id) -> LibraryFaces {
        (try? store?.allFaces(model: model)) ?? LibraryFaces()
    }

    /// One entry's faces with fingerprints: a video frame's (`frameT`) or the photo's.
    func detectedFaces(_ id: String, frameT t: Double?) -> [DetectedFace] {
        guard let e = entries[id] else { return [] }
        let fs: [StoredFace]
        if let t { fs = e.frameTs?.firstIndex(of: t).map { k in e.faces.filter { $0.frame == k } } ?? [] }
        else { fs = e.faces.filter { $0.frame == nil } }
        return (try? store?.detectedFaces(fs)) ?? []
    }

    /// The image vector of each id (nil: not indexed).
    func vectors(_ ids: [String]) -> [[Float]?] { ids.map { (try? store?.vector($0)) ?? nil } }
}

extension PhotoIndex {
    /// Image-vector units: one per photo, one per sampled video frame (unitItem = position in `ids`, unitT = frame time).
    /// The vectors are rows of the store's mapped file, read in blocks by lookScores etc. (never all in RAM).
    func units(ids: [String]) -> (vectors: StoredRows, unitItem: [Int], unitT: [Double?]) {
        (try? store?.units(ids: ids)) ?? (StoredRows(), [], [])
    }
}

/// Per-stage timing for the index pass (docs/MAC_INBOX.md M14: "where do the ~4 s per photo go?").
/// Deliberately NOT `#if DEBUG`: M14 asks for these numbers from a RELEASE build, so it is gated at RUNTIME by the
/// `-timeIndex` launch argument and costs two Date() reads per stage when off.
enum IndexTiming {
    nonisolated(unsafe) private static var samples: [String: [Double]] = [:]
    private static let lock = NSLock()
    nonisolated(unsafe) static var on = false

    static func measure<T>(_ stage: String, _ body: () throws -> T) rethrows -> T {
        guard on else { return try body() }
        let t0 = Date(); defer { record(stage, Date().timeIntervalSince(t0)) }
        return try body()
    }

    static func measureAsync<T>(_ stage: String, _ body: () async -> T) async -> T {
        guard on else { return await body() }
        let t0 = Date(); let r = await body(); record(stage, Date().timeIntervalSince(t0)); return r
    }

    static func record(_ stage: String, _ seconds: Double) {
        guard on else { return }
        lock.lock(); samples[stage, default: []].append(seconds); lock.unlock()
    }

    /// Median ms per stage, plus how many photos contributed, ordered slowest first.
    static func report() -> String {
        lock.lock(); let s = samples; lock.unlock()
        guard !s.isEmpty else { return "no timing collected" }
        let rows = s.map { (stage, xs) -> (String, Double, Int) in
            let sorted = xs.sorted()
            return (stage, sorted[sorted.count / 2] * 1000, xs.count)
        }.sorted { $0.1 > $1.1 }
        let total = rows.reduce(0.0) { $0 + $1.1 }
        return rows.map { String(format: "%@: %.0f ms (n=%d)", $0.0, $0.1, $0.2) }.joined(separator: "\n")
             + String(format: "\nsum of medians: %.0f ms", total)
    }
}
