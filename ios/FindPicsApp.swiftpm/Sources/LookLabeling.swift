// LABEL MY PHOTOS (12-19): the person teaches the app what "me looking heavier" / "me looking fit" mean on their own
// photos. One photo at a time, shown large with the red box the judge sees, four answers. The labels (and, per label,
// the judge's own red-box crop) stay on this phone: Application Support/look_labels.json and Documents/look_labels/.
// Nothing is written to the Photos library and nothing is sent anywhere. Pure logic: FindPicsCore/LookLabels.swift.
import CoreImage
@preconcurrency import FindPicsCore
import Foundation
import Photos
import SwiftUI
import UIKit

/// The labels file and the saved crops (the app's own container; a developer can pull Documents over the cable).
actor LookLabelDisk {
    static let shared = LookLabelDisk()
    private var store = LookLabelStore()
    private var loaded = false
    private let file = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("look_labels.json")
    private let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("look_labels", isDirectory: true)

    private func load() {
        if loaded { return }
        loaded = true
        if let d = try? Data(contentsOf: file), let s = LookLabelStore.decode(d) { store = s }
    }
    private func save() {
        guard let d = store.encoded() else { return }
        try? d.write(to: file, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }
    func snapshot() -> LookLabelStore { load(); return store }
    func cropURL(_ id: String) -> URL { dir.appendingPathComponent(lookLabelFileStem(id) + ".jpg") }

    func add(_ l: LookLabel, crop: Data?) {
        load(); store.add(l); save()
        if let crop {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? crop.write(to: cropURL(l.id), options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        }
    }
    func attachCrop(_ id: String, _ crop: Data) {
        load()
        guard store.uses(id) else { return }          // undone while the crop was being made
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? crop.write(to: cropURL(id), options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }
    func undo(person: String, nameA: String, nameB: String) -> LookLabel? {
        load()
        guard let l = store.undo(person: person, nameA: nameA, nameB: nameB) else { return nil }
        save()
        if !store.uses(l.id) { try? FileManager.default.removeItem(at: cropURL(l.id)) }
        return l
    }
    /// Face matching switched off: the labels hold face boxes and photo ids, so they go too.
    func eraseAll() {
        store = LookLabelStore(); loaded = true
        try? FileManager.default.removeItem(at: file)
        try? FileManager.default.removeItem(at: dir)
    }
}

struct LabelCandidate { let id: String; let face: StoredFace; let faceIndex: Int }

extension SearchEngine {
    /// The photos to label, in walk order: the person's SUBJECT photos with the body in the frame (the same set the example
    /// sort compares: subjectItems + bodyShown), spread over time by lookWalkOrder (cap per event as the example path).
    static func lookLabelCandidates(index: PhotoIndex, person: String, refs r0: [[Float]], others: [[[Float]]],
                                    negatives: [[Float]]) async -> [LabelCandidate] {
        let f = await index.allFaces()
        let small = await index.uncheckedFaceItems()
        let ids = Array(Set(f.item)).sorted()
        let num = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let items = await index.libraryItems(order: ids)
        let m = matchPerson(faces: f.emb, faceItem: f.item.map { num[$0]! }, faceChecked: f.item.map { !small.contains($0) },
                            nItems: ids.count, inScope: [Bool](repeating: true, count: ids.count), refs: r0, others: others,
                            profile: SearchEngine.faceProfile, negatives: negatives)
        let best = m.best
        let subject = subjectItems(faces: f, ids: ids, items: items, best: best, members: m.members)
        let cand = m.members.filter { subject.contains($0) && bodyShown(f.box[best[$0]]) }
        let pids = cand.map { ids[$0] }
        let taken = await index.entries
        let ev = events(pids.map { taken[$0]?.taken })
        let eventOf = Dictionary(uniqueKeysWithValues: zip(pids, ev.map(String.init)))
        let seed = Int(truncatingIfNeeded: fnv1a64(person))
        var order = lookWalkOrder(ids: pids, eventOf: eventOf, seed: seed, cap: exampleEventCap)
        // FOCUS YEARS (12-19: 9 of 106 labels were "heavier"; Reza: heavier in 2022-2023): Documents/label_focus.txt
        // "2022-2023" puts photos taken in those years first, keeping the spread-over-time order inside each part.
        if let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
           let txt = try? String(contentsOf: dir.appendingPathComponent("label_focus.txt"), encoding: .utf8),
           txt.lowercased().contains("album:") {
            // ALBUM FOCUS (12-19, Reza: label the heaviest/fittest inside "Weight Loss June 5- August 30+" and "summer lock in")
            let norm = { (t: String) in String(t.lowercased().filter { $0.isLetter || $0.isNumber }) }
            let wanted = txt.split(separator: "\n").compactMap { l -> String? in
                let t = l.trimmingCharacters(in: .whitespaces); guard t.lowercased().hasPrefix("album:") else { return nil }
                return norm(String(t.dropFirst(6))) }
            var inAlbum = Set<String>()
            PHAssetCollection.fetchAssetCollections(with: .album, subtype: .any, options: nil).enumerateObjects { c, _, _ in
                guard let ct = c.localizedTitle, wanted.contains(where: { norm(ct).hasPrefix($0) || $0.hasPrefix(norm(ct)) }) else { return }
                PHAsset.fetchAssets(in: c, options: nil).enumerateObjects { a, _, _ in inAlbum.insert(a.localIdentifier) }
            }
            order = order.filter { inAlbum.contains(pids[$0]) } + order.filter { !inAlbum.contains(pids[$0]) }
        } else if let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
           let txt = try? String(contentsOf: dir.appendingPathComponent("label_focus.txt"), encoding: .utf8) {
            let yrs = txt.split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
            if let y0 = yrs.first, let y1 = yrs.last {
                var cal = Calendar(identifier: .gregorian); cal.timeZone = .current
                let lo = cal.date(from: DateComponents(year: y0, month: 1, day: 1))!.timeIntervalSince1970
                let hi = cal.date(from: DateComponents(year: y1 + 1, month: 1, day: 1))!.timeIntervalSince1970
                let inFocus = { (n: Int) -> Bool in
                    guard let t = taken[pids[n]]?.taken else { return false }
                    return t >= lo && t < hi
                }
                order = order.filter(inFocus) + order.filter { !inFocus($0) }
            }
        }
        // position of the chosen face among the photo's own faces (stable across runs, unlike the global face row)
        var rank = [Int: Int](), seen = [String: Int]()
        for (i, it) in f.item.enumerated() { rank[i] = seen[it, default: 0]; seen[it, default: 0] += 1 }
        return order.map { n in
            let k = cand[n]
            return LabelCandidate(id: ids[k], face: f.box[best[k]], faceIndex: rank[best[k]] ?? 0)
        }
    }

    /// The photo with the judge's red box on it, for the card: the person crop's box mapped back into the whole frame.
    static func labelBoxFraction(face: StoredFace, imageW: Double, imageH: Double) -> CGRect {
        // face.imageW/H = the size of the photo OR VIDEO FRAME the face was found on; imageW/H = the picture on the card
        let r = lookLabelBoxFraction(box: face.box, faceW: face.imageW, faceH: face.imageH, imageW: imageW, imageH: imageH)
        return CGRect(x: r.x, y: r.y, width: r.w, height: r.h)
    }

    /// The picture a face lives in: a video's frame at the face's `frameT` (NOT the poster, whose box would be misaligned),
    /// else the photo. `full` is true: both are full reads (a photo or video may be downloaded from iCloud).
    static func labelPicture(id: String, face: StoredFace) async -> LabelPhoto? {
        if let t = face.frameT {
            guard let ci = await VideoFrames.frame(id, at: t, side: 1280),
                  let cg = CIContext().createCGImage(ci, from: ci.extent) else { return nil }
            return LabelPhoto(image: UIImage(cgImage: cg), full: true)
        }
        if case .full(let ui) = await PhotoLibrary.read(id, side: 1280, purpose: .judge) { return LabelPhoto(image: ui, full: true) }
        return nil
    }

    /// The judge's crop as saved for training: exactly redBoxCrop's picture, its long side at most 896 px (the judge's size).
    static func labelCropJPEG(_ cg: CGImage, face: StoredFace, body: Bool = false) -> Data? {
        guard let ci = cropAround(cg, face: face, boxed: true, body: body) else { return nil }
        let ctx = CIContext()
        guard var out = ctx.createCGImage(ci, from: ci.extent) else { return nil }
        let long = max(out.width, out.height)
        if long > 896 {
            let s = 896.0 / Double(long), w = max(1, Int((Double(out.width) * s).rounded())), h = max(1, Int((Double(out.height) * s).rounded()))
            guard let c = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
            c.interpolationQuality = .high
            c.draw(out, in: CGRect(x: 0, y: 0, width: w, height: h))
            guard let r = c.makeImage() else { return nil }
            out = r
        }
        return UIImage(cgImage: out).jpegData(compressionQuality: 0.92)
    }
}

/// One photo on a card: the picture and whether it is the full-resolution read (the crop for training needs that).
struct LabelPhoto { let image: UIImage; let full: Bool }

@MainActor
final class LookLabelSession: ObservableObject {
    let person: String, nameA: String, nameB: String
    private let candidates: [LabelCandidate]
    private var refused = Set<String>()
    private var labelled = Set<String>()
    private var cache = [String: LabelPhoto]()
    private var loading = Set<String>()
    private var shown: [String] = []                  // ids labelled this session, newest last (for Undo's card)
    private var undone: [LabelCandidate] = []         // photos to show again, newest first
    @Published private(set) var current: LabelCandidate?
    @Published private(set) var photo: LabelPhoto?
    @Published private(set) var counts = LookLabelCounts()
    @Published private(set) var loadingNote = ""

    init(person: String, nameA: String, nameB: String, candidates: [LabelCandidate]) {
        self.person = person; self.nameA = nameA; self.nameB = nameB; self.candidates = candidates
    }
    var progress: String { lookLabelProgressLine(done: counts.total) }
    var canUndo: Bool { !shown.isEmpty }
    var empty: Bool { candidates.isEmpty }

    func start() async {
        let s = await LookLabelDisk.shared.snapshot()
        labelled = s.labelled(person: person, nameA: nameA, nameB: nameB)
        counts = s.counts(person: person, nameA: nameA, nameB: nameB)
        advance()
    }

    private func queue() -> [LabelCandidate] {
        let ok = Set(lookLabelQueue(walk: candidates.map(\.id), labelled: labelled, refused: refused))
        return candidates.filter { ok.contains($0.id) }
    }

    private func advance() {
        let q = undone.isEmpty ? queue() : undone + queue()
        current = q.first; photo = nil
        guard let c = current else { loadingNote = ""; return }
        for n in q.dropFirst().prefix(3) { prefetch(n.id) }
        if let p = cache[c.id], p.full { photo = p; loadingNote = ""; return }
        photo = cache[c.id]
        loadingNote = photo == nil ? "Loading photo..." : "Getting the sharp version..."
        let id = c.id
        Task { await showFull(id) }
    }

    /// The photo on screen: local copy first (already there or fast), then the full read, which may download from iCloud.
    private func showFull(_ id: String) async {
        guard let face = candidates.first(where: { $0.id == id })?.face else { return }
        // a photo: the local copy first. A video: no stand-in (the poster is a different frame; the box would be misaligned)
        if face.frameT == nil, cache[id] == nil, let ui = await PhotoLibrary.image(id, side: 1280, network: false) {
            cache[id] = LabelPhoto(image: ui, full: false); if current?.id == id { photo = cache[id] }
        }
        if let p = await SearchEngine.labelPicture(id: id, face: face) { cache[id] = p }
        guard current?.id == id else { return }
        if let p = cache[id] { photo = p; loadingNote = p.full ? "" : "Showing a smaller copy (the original is not on this phone yet)." }
        else { refused.insert(id); advance() }       // unreadable: skip it
    }

    /// Next three photos: the local copy only, no iCloud download.
    private func prefetch(_ id: String) {
        guard cache[id] == nil, !loading.contains(id),
              candidates.first(where: { $0.id == id })?.face.frameT == nil else { return }   // videos: frames are read when shown
        loading.insert(id)
        Task {
            let ui = await PhotoLibrary.image(id, side: 1280, network: false)
            loading.remove(id)
            if let ui, cache[id] == nil { cache[id] = LabelPhoto(image: ui, full: false) }
            // keep memory small: only photos near the front stay
            if cache.count > 8 { for k in cache.keys where k != current?.id && !queue().prefix(4).contains(where: { $0.id == k }) { cache[k] = nil } }
        }
    }

    func label(_ choice: LookLabelChoice) {
        guard let c = current else { return }
        let l = LookLabel(id: c.id, box: c.face.box, imageW: c.face.imageW, imageH: c.face.imageH, faceIndex: c.faceIndex,
                          frameT: c.face.frameT, label: choice, time: Date().timeIntervalSince1970, person: person, nameA: nameA, nameB: nameB)
        let have = cache[c.id]
        labelled.insert(c.id); shown.append(c.id); undone.removeAll { $0.id == c.id }
        bump(choice, 1)
        Judge.logMem("LOOKLABEL \(counts.total)")
        advance()
        // the judge's crop for training: from the full read when it is already here, else read it (may download)
        Task.detached(priority: .utility) {
            var data: Data?
            if let p = have, p.full, let cg = p.image.cgImage { data = SearchEngine.labelCropJPEG(cg, face: c.face) }
            if data == nil, let p = await SearchEngine.labelPicture(id: c.id, face: c.face), let cg = p.image.cgImage {
                data = SearchEngine.labelCropJPEG(cg, face: c.face)     // a video: the frame at c.face.frameT
            }
            if data == nil { Judge.logMem("LOOKLABEL crop not saved for one photo") }
            // "Not me" photos are labelled but are not training pictures of the person: still saved, the trainer decides
            await LookLabelDisk.shared.add(l, crop: data)
        }
    }

    func undo() {
        guard let id = shown.last else { return }
        shown.removeLast()
        Task {
            guard let l = await LookLabelDisk.shared.undo(person: person, nameA: nameA, nameB: nameB) else { return }
            labelled.remove(l.id)
            bump(l.label, -1)
            if let c = candidates.first(where: { $0.id == id }) { undone.insert(c, at: 0) }
            Judge.logMem("LOOKLABEL \(counts.total)")
            advance()
        }
    }

    private func bump(_ c: LookLabelChoice, _ d: Int) {
        switch c { case .a: counts.a += d; case .b: counts.b += d; case .neither: counts.neither += d; case .notMe: counts.notMe += d }
    }
}

struct LookLabelView: View {
    @ObservedObject var s: LookLabelSession
    let done: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            HStack {
                Text(s.progress).font(.subheadline.weight(.semibold))
                Spacer()
                Button("Undo") { s.undo() }.disabled(!s.canUndo)
                Button("Done", action: done).buttonStyle(.borderedProminent)
            }.padding(.horizontal)
            if s.current == nil {
                Spacer()
                Text(s.empty ? "No photos to label yet: it needs photos of you with your body in the picture."
                             : "That is every photo it could show. Thank you.")
                    .multilineTextAlignment(.center).foregroundStyle(.secondary).padding()
                Spacer()
            } else {
                GeometryReader { _ in
                    ZStack {
                        Color.black.opacity(0.06)
                        if let p = s.photo, let c = s.current {
                            let box = SearchEngine.labelBoxFraction(face: c.face, imageW: Double(p.image.size.width * p.image.scale),
                                                                    imageH: Double(p.image.size.height * p.image.scale))
                            Image(uiImage: p.image).resizable().scaledToFit()
                                .overlay(alignment: .topLeading) {
                                    if let t = c.face.frameT {
                                        Label("Video \(frameTimeLabel(t))", systemImage: "video.fill").font(.caption.weight(.semibold))
                                            .padding(6).background(.black.opacity(0.65)).foregroundStyle(.white).cornerRadius(8).padding(8)
                                    }
                                }
                                .overlay { GeometryReader { g in
                                    Rectangle().stroke(Color.red, lineWidth: 3)
                                        .frame(width: box.width * g.size.width, height: box.height * g.size.height)
                                        .position(x: (box.minX + box.width / 2) * g.size.width, y: (box.minY + box.height / 2) * g.size.height)
                                } }
                        } else { ProgressView() }
                    }.cornerRadius(10)
                }.padding(.horizontal)
                Text(s.loadingNote.isEmpty ? "Which look is this photo of you (inside the red box)?" : s.loadingNote)
                    .font(.footnote).foregroundStyle(.secondary).padding(.horizontal)
                VStack(spacing: 8) {
                    HStack(spacing: 8) { choice(s.nameA, .a, .orange); choice(s.nameB, .b, .green) }
                    HStack(spacing: 8) { choice("Neither / can't tell", .neither, .gray); choice("Not me", .notMe, .red) }
                }.padding(.horizontal).padding(.bottom, 8)
            }
        }
        .task { await s.start() }
    }

    private func choice(_ title: String, _ c: LookLabelChoice, _ tint: Color) -> some View {
        Button { s.label(c) } label: {
            Text(title).font(.headline).multilineTextAlignment(.center).frame(maxWidth: .infinity, minHeight: 56)
        }.buttonStyle(.borderedProminent).tint(tint).disabled(s.photo == nil)
    }
}

extension AppModel {
    /// Open the labelling cards for the look pair on screen. nil when the person's face is not confirmed yet.
    func makeLabelSession(_ o: LookPairOffer) async -> LookLabelSession? {
        guard let refs = await people.refs(for: o.person, owner: owner) else { return nil }
        await ensureGroups()
        let others = await people.otherGroups(excluding: refs)
        let negatives = await people.negatives(for: o.person, owner: owner)
        let c = await SearchEngine.lookLabelCandidates(index: index, person: o.person, refs: refs, others: others, negatives: negatives)
        return LookLabelSession(person: o.person, nameA: o.nameA, nameB: o.nameB, candidates: c)
    }
}

// MARK: - Developer: export the judge's crops of the person's photos in named albums (12-19, Reza: "weight loss june 5 to
// august 30" = heavier, "summer lock in" = fit progress pics) as WEAK training data for the look judge. Documents/
// export_albums.txt holds one album title per line; crops go to Documents/album_export/<album stem>/<photo stem>.jpg with
// an index.json. Read-only on Photos; nothing leaves the phone except what the Mac pulls over the cable.
extension AppModel {
    func exportAlbumCrops() async {
        guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
              let txt = try? String(contentsOf: dir.appendingPathComponent("export_albums.txt"), encoding: .utf8) else {
            Judge.logMem("ALBUMEXPORT no export_albums.txt"); return
        }
        let titles = txt.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        let person = lookPairOffer?.person ?? "me"
        guard let refs = await people.refs(for: person, owner: owner) else { Judge.logMem("ALBUMEXPORT no face refs for \(person)"); return }
        await ensureGroups()
        let others = await people.otherGroups(excluding: refs)
        let negatives = await people.negatives(for: person, owner: owner)
        let cands = await SearchEngine.lookLabelCandidates(index: index, person: person, refs: refs, others: others, negatives: negatives)
        let byId = Dictionary(cands.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        for title in titles {
            let cols = PHAssetCollection.fetchAssetCollections(with: .album, subtype: .any, options: nil)
            var ids = [String]()
            cols.enumerateObjects { c, _, _ in
                // loose match: letters and digits only ("Weight Loss June 5- August 30+" == "weight loss june 5 to august 30")
                let norm = { (t: String) in String(t.lowercased().filter { $0.isLetter || $0.isNumber }).replacingOccurrences(of: "to", with: "") }
                guard let ct = c.localizedTitle, norm(ct).hasPrefix(norm(title)) || norm(title).hasPrefix(norm(ct)) else { return }
                PHAsset.fetchAssets(in: c, options: nil).enumerateObjects { a, _, _ in ids.append(a.localIdentifier) }
            }
            let out = dir.appendingPathComponent("album_export").appendingPathComponent(lookLabelFileStem(title))
            try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            var rows = [[String: Any]](), written = 0, noFace = 0
            let facesAll = await index.allFaces()
            let withFace = Set(facesAll.item)
            let entries = await index.entries
            var notIndexed = 0, noFaceAtAll = 0, notSubjectOrBody = 0
            for id in ids where byId[id] == nil {
                if entries[id] == nil { notIndexed += 1 } else if !withFace.contains(id) { noFaceAtAll += 1 } else { notSubjectOrBody += 1 }
            }
            let notIdx = ids.filter { entries[$0] == nil }
            let hiddenCount = PHAsset.fetchAssets(withLocalIdentifiers: notIdx, options: { let o = PHFetchOptions(); o.includeHiddenAssets = true; return o }()).countOfAssets(with: .image) > 0
                ? { () -> Int in var n = 0; PHAsset.fetchAssets(withLocalIdentifiers: notIdx, options: { let o = PHFetchOptions(); o.includeHiddenAssets = true; return o }()).enumerateObjects { a, _, _ in if a.isHidden { n += 1 } }; return n }() : 0
            Judge.logMem("ALBUMEXPORT \(title) not-in-index: \(notIdx.count), of which hidden \(hiddenCount)")
            Judge.logMem("ALBUMEXPORT \(title) why dropped: \(notIndexed) not in the index, \(noFaceAtAll) no face found, \(notSubjectOrBody) face found but not matched as \(person) / not the subject / body not visible")
            for id in ids {
                guard let c = byId[id] else { noFace += 1; continue }
                // a video: the frame the face was seen in (frameT), never the poster
                guard let pic = await SearchEngine.labelPicture(id: id, face: c.face), let cg = pic.image.cgImage,
                      let jpg = SearchEngine.labelCropJPEG(cg, face: c.face) else { continue }
                let stem = lookLabelFileStem(id)
                try? jpg.write(to: out.appendingPathComponent(stem + ".jpg"))
                let taken = await index.entries[id]?.taken
                var row: [String: Any] = ["id": id, "file": stem + ".jpg", "taken": taken ?? 0]
                if let t = c.face.frameT { row["frameT"] = t }
                rows.append(row)
                written += 1
            }
            if let d = try? JSONSerialization.data(withJSONObject: ["album": title, "photos": ids.count, "rows": rows], options: [.prettyPrinted]) {
                try? d.write(to: out.appendingPathComponent("index.json"))
            }
            Judge.logMem("ALBUMEXPORT \(title): \(ids.count) items, \(written) crops of \(person), \(noFace) without a body-visible face of \(person)")
        }
        Judge.logMem("ALBUMEXPORT done")
    }
}

// MARK: - Developer: re-make every labelled photo's crop with the BODY box (12-19: the head box hid the body from the judge)
extension AppModel {
    func exportLabelBodyCrops() async {
        guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let out = dir.appendingPathComponent("look_labels_body")
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let labels = await LookLabelDisk.shared.snapshot().labels
        var n = 0, failed = 0
        for l in labels {
            let face = StoredFace(box: l.box, imageW: l.imageW, imageH: l.imageH, confidence: 1, frameT: l.frameT, frame: nil, row: 0)
            var cg: CGImage?
            if let t = l.frameT {
                if let ci = await VideoFrames.frame(l.id, at: t) { cg = CIContext().createCGImage(ci, from: ci.extent) }
            } else if case .full(let ui) = await PhotoLibrary.read(l.id, side: 1280, purpose: .judge) { cg = ui.cgImage }
            guard let c = cg, let jpg = SearchEngine.labelCropJPEG(c, face: face, body: true) else { failed += 1; continue }
            try? jpg.write(to: out.appendingPathComponent(lookLabelFileStem(l.id) + ".jpg")); n += 1
            if n % 50 == 0 { Judge.logMem("LABELBODY \(n) of \(labels.count)") }
        }
        Judge.logMem("LABELBODY done \(n) written, \(failed) failed")
    }
}
