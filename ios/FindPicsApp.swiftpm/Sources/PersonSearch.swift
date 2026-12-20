// Person albums ("me looking heavier"): identity ONLY from faces (the judge cannot recognise people); the judge rates
// the look on a crop around THAT person with a red box; photos are ranked within the person's own photos; two
// opposite looks of one person are split by FindPicsCore.splitPair (the rule measured on Reza's labeled photos).
import CoreGraphics
import CoreImage
@preconcurrency import FindPicsCore
import Foundation
import UIKit

/// `unchecked`: photos in scope whose faces came from a small read (not decided yet; FindPicsCore.matchPerson).
/// `note`: a FACT person search's completeness statement (FindPicsCore.completenessNote), empty otherwise.
/// What an example-photo look pair found: side 0 / 1 / nil per compared photo, and the score (cosine to A minus cosine to B).
struct PairByExamples {
    var ids: [String]; var side: [String: Int?]; var score: [String: Double]
    var eligible: Int, compared: Int; var examplesUsed: (Int, Int); var separable: Bool; var unchecked: Int; var note: String
    var frameAt: [String: Double] = [:]     // videos: the frame each photo's person crop was taken from
}

/// Person-crop vectors of photos already read, by photo and face box, so changing the examples does not read 800 photos
/// again. In memory and on disk (the app's own container).
actor CropVectorCache {
    static let shared = CropVectorCache()
    private var v: [String: [Float]] = [:]
    private var loaded = false, dirty = false
    private let file = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("cropvectors.json")
    private func k(_ id: String, _ f: StoredFace) -> String { cropVectorKey(id: id, box: f.box, frameT: f.frameT) }   // a video's frames differ
    private func load() {
        if loaded { return }
        loaded = true
        if let d = try? Data(contentsOf: file), let m = try? JSONDecoder().decode([String: [Float]].self, from: d) { v = m }
    }
    func get(_ id: String, _ f: StoredFace) -> [Float]? { load(); return v[k(id, f)] }
    func put(_ id: String, _ f: StoredFace, _ x: [Float]) { load(); v[k(id, f)] = x; dirty = true }
    func eraseAll() { v = [:]; loaded = true; dirty = false }
    func save() {
        guard dirty, let d = try? JSONEncoder().encode(v) else { return }
        try? d.write(to: file, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication]); dirty = false
    }
}

/// Example photos for a look pair, per person and pair of albums (the same pattern as SubjectStore).
actor LookExampleStore {
    private(set) var saved: [LookExamples] = []
    private let file = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("lookexamples.json")
    private var loaded = false
    @discardableResult func load() -> Bool {
        if loaded { return true }
        if FileManager.default.fileExists(atPath: file.path) {
            guard let d = try? Data(contentsOf: file), let s = try? JSONDecoder().decode([LookExamples].self, from: d) else { return false }
            saved = s
        }
        loaded = true
        return true
    }
    func eraseAll() { saved = []; loaded = true }
    func get(person: String, nameA: String, nameB: String) -> LookExamples? {
        guard load() else { return nil }
        let key = lookExamplesKey(person: person, nameA: nameA, nameB: nameB)
        return saved.first { $0.key == key }
    }
    func add(_ e: LookExamples) {
        guard load() else { return }
        saved.removeAll { $0.key == e.key }; saved.append(e)
        if let d = try? JSONEncoder().encode(saved) { try? d.write(to: file, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication]) }
    }
}

struct PersonScored { var ids: [String]; var pYes: [String: Double]; var unchecked = 0; var note = ""
    /// videos: the second of the frame the person was matched in (the judge / example sort looked at that frame)
    var frameAt: [String: Double] = [:] }

extension SearchEngine {
    /// The face cuts belong to the face model (FindPicsCore.FaceProfile.shipped; buffalo_l was 0.40 / 0.55 / 0.40).
    static let faceProfile = FaceProfile.shipped
    static var personAccept: Float { faceProfile.accept }
    /// Red-box crops read ahead of the judge in a person search. A person photo costs ~7.95 s to PREPARE (full-
    /// resolution read, often an iCloud download, plus crop and box) against ~3.17 s to judge (M100(4)/M105(h),
    /// 11-06), so reading one photo at a time left the GPU idle most of every photo: 480 calls took ~90 min. With 4
    /// reads in flight the reads overlap the judging. -noPrefetch = 0, the old one-at-a-time reads (A/B).
    static let personLookahead = ProcessInfo.processInfo.arguments.contains("-noPrefetch") ? 0 : 4

    /// Identity-matched photos of the album's person (in scope) and, if the album has a look question, the judge's
    /// P(yes) for each on the red-box crop.
    func runPerson(_ album: Album, refs r0: [[Float]], others: [[[Float]]], negatives: [[Float]] = [],
                   update: @escaping @Sendable (AlbumResult) -> Void) async throws -> PersonScored {
        var res = AlbumResult(name: album.name)
        let f = await index.allFaces()
        let small = await index.uncheckedFaceItems()
        let ids = Array(Set(f.item)).sorted()
        let num = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let items = await index.libraryItems(order: ids)
        // A BARE "selfies" IS A PERSON SEARCH, which is why M50's detector never ran: the planner reads "selfies"
        // as being about the owner, so the search comes here and not through SearchEngine.run's plain-scope path
        // where I first wired it (MEASURED 10-12: "selfies" returned 269 - the camera-tagged photos alone - with
        // no SELFIEANSWER line anywhere in the log).
        // Here the camera filter is relaxed and replaced by the detector: of the owner's photos, keep the ones the
        // camera tag already proves are front-facing, plus the ones the detector scores above THIS library's
        // calibrated cut. ~170k photos whose EXIF we will never download become reachable, still with no judge
        // call. Scoping to the owner's own face set is what makes a 95%-precision cut worth having (M50 step 3).
        let bareSelfie = album.camera == "front" && album.judgeQuestion == nil
        var scopeAlbum = album
        if bareSelfie { scopeAlbum.camera = nil }
        var mask = scopeMask(items, scopeAlbum)
        if bareSelfie, let det = SearchEngine.selfieDetector, let t = await index.selfieThreshold(det) {
            let likely = Set(await index.selfieLikely(det, ids: ids, threshold: t))
            var tagged = 0, byScore = 0
            for i in items.indices where mask[i] {
                if items[i].isScreenshot || items[i].media == "video" { mask[i] = false; continue }
                if items[i].camera == "front" { tagged += 1 }
                else if likely.contains(ids[i]) { byScore += 1 }
                else { mask[i] = false }
            }
            Judge.logMem("SELFIEANSWER tagged=\(tagged) likely=\(byScore) t=\(String(format: "%.3f", t))")
            res.note = "\(tagged.formatted()) your phone recorded with its front camera, plus "
                     + "\(byScore.formatted()) more of you that look like selfies. Nothing was opened by the AI."
        } else if bareSelfie {
            mask = scopeMask(items, album)      // no calibration possible: fall back to the camera tag alone
        }
        // expandRefs + otherIdentities + itemPersonScores on CHECKED faces only: a face found on the ~480 px index read
        // decides nothing (in or out) until the face upgrade re-reads it; those photos are counted in the album note
        let m = matchPerson(faces: f.emb, faceItem: f.item.map { num[$0]! }, faceChecked: f.item.map { !small.contains($0) },
                            nItems: ids.count, inScope: mask, refs: r0, others: others, profile: SearchEngine.faceProfile,
                            negatives: negatives)
        let ident = m.members, best = m.best
        res.inScope = ident.count
        var p = [String: Double]()
        var factNote = ""
        if let q0 = album.judgeQuestion {
            let q = SearchEngine.redBoxQuestion(q0)
            // vote: a person's look uses its first model alone (engine.py; the mean broke heavier/fit, demo 10-06)
            let pj: any PhotoJudge = (judge as? EnsembleJudge)?.first ?? judge
            let pids = ident.map { ids[$0] }
            let faceOf = Dictionary(uniqueKeysWithValues: ident.map { (ids[$0], f.box[best[$0]]) })
            let boxOf = Dictionary(uniqueKeysWithValues: ident.map { (ids[$0], best[$0]) })
            // A PAIR MUST WALK IN LOCKSTEP. "heavier" and "fit" are two albums of the same person, and the split
            // between them is computed from the photos BOTH have scores for. Seeding the walk from the album name
            // gave each its own order, so after 480 calls each they had judged largely DIFFERENT photos and the
            // intersection - the only thing the split can use - was a fraction of either. Seeding from the PERSON
            // makes both walk the same photos in the same order, so every judged photo has both scores.
            // (The cluster's M72(3) goes further - one walk asking both questions on the same crop, halving the
            // reads. That is the speed version; this is the correctness one, and it comes first.)
            let seedSource = isLookQuestion(q0) ? (album.person ?? album.name) : album.name
            let seed = Int(truncatingIfNeeded: fnv1a64(seedSource))
            // ONE JUDGE CALL, SHARED BY BOTH PATHS. `for k in ident` judged every one of his 41,307 photos - 34
            // hours, no first answer, which is why the flagship never once reported (M67). Now both paths stop.
            // PREFETCH (M72(1): "put redBoxCrop behind the Prefetcher like judgeImage"): the next crops load while
            // the current photo is judged; a wrong guess costs one wasted read, never a wrong photo (keyed by id).
            let prefetch = Prefetcher<CIImage> { id in
                guard let face = faceOf[id] else { return nil }
                return await SearchEngine.redBoxCrop(id: id, face: face)
            }
            func key(_ id: String) -> String { id + "|box\(boxOf[id] ?? 0)|" + q }
            /// Ask the prefetcher for `ids` (best first), leaving out photos already answered: they need no read.
            func readAhead(_ ids: [String]) async {
                var want = [String]()
                for id in ids where faceOf[id] != nil { if await pj.cached(key(id)) == nil { want.append(id) } }
                await prefetch.want(want)
            }
            func ask(_ id: String) async throws -> Double {
                let key = key(id)
                if let c = await pj.cached(key) { return c }
                guard let img = await prefetch.take(id) else { return 0 }
                let v = try await SearchEngine.timedPersonJudge { try await pj.pYes(img, question: q) }
                await pj.remember(key, v)
                return v
            }
            if isLookQuestion(q0) {
                // M72(2): a LOOK walks EVENTS, not photos - at most `lookCap` per occasion - so 480 calls spread
                // across his 5,764 events instead of sinking into one wedding. Stops at the first answer.
                let taken = await index.entries
                let ev = events(pids.map { taken[$0]?.taken })
                let eventOf = Dictionary(uniqueKeysWithValues: zip(pids, ev.map(String.init)))
                // the walk streamPersonLook takes (same arguments, so the same order), for the read-ahead hint
                let walk = lookWalkOrder(ids: pids, eventOf: eventOf, seed: seed).map { pids[$0] }
                let walkPos = Dictionary(walk.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
                try await streamPersonLook(ids: pids, eventOf: eventOf, questions: 1, seed: seed, judge: { id, _ in
                    if let n = walkPos[id] {
                        await readAhead(Array(walk[n..<min(walk.count, n + 1 + SearchEngine.personLookahead)]))
                    }
                    let v = try await ask(id); res.judged += 1; return v
                }, onUpdate: { u in
                    p = u.p[0]
                    res.found = []; update(res)
                    return !u.firstAnswer        // stop at the first answer; keep-looking is a later pass
                })
            } else {
                // M72(1): a FACT is an ordinary fast-mode search over his photos, ranked by the look score blended
                // with the learned head, and stopped by the same budget.
                let (units, unitItem, _) = await index.units(ids: pids)
                let looks = try (album.looks.isEmpty ? [q0] : album.looks).map { try embedder.vector(of: $0) }
                let avoid = try album.avoid.map { try embedder.vector(of: $0) }
                let cos = lookScores(units: units, unitItem: unitItem, nItems: pids.count, looks: looks, avoid: avoid)
                let hl = SearchEngine.learnedHead?.fold(question: try embedder.vector(of: q0))
                    .itemLogits(units: units, unitItem: unitItem, nItems: pids.count)
                let order = personFactOrder(cosine: cos, headLogits: hl).map { pids[$0] }
                // M72(1), now as the spec says: the SAME rounds an ordinary fast search runs (FindPicsCore.streamRounds
                // with phoneFastParams) - judge the top of the ranking, judge a random sample of the rest decided
                // before any answer is seen, and state a Clopper-Pearson bound on what the rest can still hold
                // (completenessNote). It used to judge the top 480 and stop, with no bound at all: a FACT person
                // search ("me at the beach") was the one search that could not say how complete it was.
                let params = phoneFastParams(accept: SearchEngine.accept)
                try await streamRounds(n: order.count, params: params, seed: UInt64(truncatingIfNeeded: seed),
                                       lookahead: SearchEngine.personLookahead, upcoming: { pos in
                    await readAhead(pos.map { order[$0] })
                }, judge: { pos in
                    var out = [Double]()
                    for q in pos {
                        // Stop / a new search: answer nothing more (onRound then ends the run); nothing is stored
                        guard !Task.isCancelled else { out.append(0); continue }
                        let v = try await ask(order[q]); p[order[q]] = v; out.append(v)
                        res.judged += 1
                        if res.judged % 20 == 0 { res.found = []; update(res) }
                    }
                    return out
                }, onRound: { r in
                    factNote = completenessNote(r.certificate, inScope: order.count)
                    Judge.logMem("PERSONFIRST round \(r.k) judged \(r.judged) of \(order.count) found \(r.found.count) "
                                 + "bound +\(Int(r.certificate.missedUpper.rounded(.up))) of \(r.certificate.nTail): \(album.name)")
                    update(res)
                    // the first answer, as in a fast search; keep-looking for person albums is a later pass
                    return fastModeWantsMore(r, params: params) && !Task.isCancelled
                })
            }
            let (h, mi, d) = (await prefetch.hits, await prefetch.misses, await prefetch.dropped)
            Judge.logMem("PERSONPREFETCH \(album.name): \(h) read ahead, \(mi) read on the spot, \(d) read ahead for nothing")
            Judge.logMem("PERSONFIRST \(album.name): judged \(res.judged) of \(pids.count), "
                         + (isLookQuestion(q0) ? "look walk" : "fact order")
                         + " | PERSONSPLIT " + (await SearchEngine.personSplitLine()))
        }
        return PersonScored(ids: ident.map { ids[$0] }, pYes: p, unchecked: m.unchecked.count, note: factNote,
                            frameAt: Dictionary(ident.compactMap { k in f.box[best[k]].frameT.map { (ids[k], $0) } }, uniquingKeysWith: { a, _ in a }))
    }

    /// The judge sees a crop with a red box on the person, so "the person" in the question becomes that person.
    static func redBoxQuestion(_ q0: String) -> String {
        q0.replacingOccurrences(of: #"(?i)\bthe person in (?:this|the) (?:photo|image|picture|video)\b|\bthe person\b(?! in the red box)"#,
                                with: "the person in the red box", options: .regularExpression)
    }

    /// TWO OPPOSITE LOOKS OF ONE PERSON IN ONE WALK (M72(3); "me looking heavier vs me looking fit", the flagship).
    /// Before: two runPerson walks over the same photos in the same order (seeded by the person), so every photo was
    /// read and cropped TWICE - and the read is the expensive part (~7.95 s of ~11.1 s per photo, M105(h)). Now one
    /// streamPersonLook(questions: 2): one read per photo, question A then question B on the SAME crop, and the
    /// judge keeps the photo's image prefix between them (keepImage, RESULTS 44 item a), so B skips the vision
    /// encoder too. Same identity, same walk, same first-answer stop (480 calls) as the single walk; the app's
    /// post-loop lookPairAlbums split is unchanged and now sees both scores on every judged photo.
    /// nil when the pair cannot share a walk (the two albums do not cover the same photos, e.g. different dates):
    /// the caller then runs the two single walks as before.
    func runPersonPair(_ a: Album, _ b: Album, refs r0: [[Float]], others: [[[Float]]], negatives: [[Float]] = [],
                       update: @escaping @Sendable (Int, AlbumResult) -> Void) async throws -> (PersonScored, PersonScored)? {
        guard let qa0 = a.judgeQuestion, let qb0 = b.judgeQuestion, isLookQuestion(qa0), isLookQuestion(qb0),
              a.person == b.person else { return nil }
        let f = await index.allFaces()
        let small = await index.uncheckedFaceItems()
        let ids = Array(Set(f.item)).sorted()
        let num = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let items = await index.libraryItems(order: ids)
        // look albums never take runPerson's bare-selfie path (that needs judgeQuestion == nil), so scopeMask is all
        let maskA = scopeMask(items, a), maskB = scopeMask(items, b)
        guard maskA == maskB else { return nil }
        let m = matchPerson(faces: f.emb, faceItem: f.item.map { num[$0]! }, faceChecked: f.item.map { !small.contains($0) },
                            nItems: ids.count, inScope: maskA, refs: r0, others: others, profile: SearchEngine.faceProfile,
                            negatives: negatives)
        let best = m.best
        // BODY-VISIBLE PHOTOS ONLY (12-18, Reza: the heavier album was FaceTime screenshots and close-up faces): a look
        // is judged on a crop of the person, and a face with no body in the frame cannot show heavier or fit.
        // FindPicsCore.bodyVisible infers it from the face box; with too few such photos the pair keeps all of them.
        let subject = SearchEngine.subjectItems(faces: f, ids: ids, items: items, best: best, members: m.members)
        let bodyIdent = m.members.filter { subject.contains($0) && SearchEngine.bodyShown(f.box[best[$0]]) }
        let useBody = bodyIdent.count >= pairMin
        let ident = useBody ? bodyIdent : m.members
        let bodyNote = useBody
            ? "Only photos where your body is in the frame count (\(bodyIdent.count.formatted()) of \(m.members.count.formatted()) photos of you)."
            : "Too few photos show your whole body to filter by it, so all of them count."
        let pids = ident.map { ids[$0] }
        let faceOf = Dictionary(uniqueKeysWithValues: ident.map { (ids[$0], f.box[best[$0]]) })
        let boxOf = Dictionary(uniqueKeysWithValues: ident.map { (ids[$0], best[$0]) })
        let qs = [SearchEngine.redBoxQuestion(qa0), SearchEngine.redBoxQuestion(qb0)]
        let pj: any PhotoJudge = (judge as? EnsembleJudge)?.first ?? judge
        let seed = Int(truncatingIfNeeded: fnv1a64(a.person ?? a.name))     // the person, as the single walks do
        var resA = AlbumResult(name: a.name), resB = AlbumResult(name: b.name)
        resA.inScope = ident.count; resB.inScope = ident.count

        let prefetch = Prefetcher<CIImage> { id in
            guard let face = faceOf[id] else { return nil }
            return await SearchEngine.redBoxCrop(id: id, face: face)
        }
        func key(_ id: String, _ qi: Int) -> String { id + "|box\(boxOf[id] ?? 0)|" + qs[qi] }
        let taken = await index.entries
        let ev = events(pids.map { taken[$0]?.taken })
        let eventOf = Dictionary(uniqueKeysWithValues: zip(pids, ev.map(String.init)))
        let walk = lookWalkOrder(ids: pids, eventOf: eventOf, seed: seed).map { pids[$0] }
        let walkPos = Dictionary(walk.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        // the crop of the photo being asked about, kept for its second question (one read per photo)
        var held: (id: String, img: CIImage?)? = nil
        var pA = [String: Double](), pB = [String: Double]()
        try await streamPersonLook(ids: pids, eventOf: eventOf, questions: 2, seed: seed, judge: { id, qi in
            if let c = await pj.cached(key(id, qi)) { return c }
            if held?.id != id {
                if let n = walkPos[id] {
                    var want = [String]()
                    for w in walk[n..<min(walk.count, n + 1 + SearchEngine.personLookahead)] {
                        let haveA = await pj.cached(key(w, 0)) != nil, haveB = await pj.cached(key(w, 1)) != nil
                        if !(haveA && haveB) { want.append(w) }
                    }
                    await prefetch.want(want)
                }
                held = (id, await prefetch.take(id))
            }
            guard let img = held?.img else { return 0 }
            let v = try await SearchEngine.timedPersonJudge {
                try await pj.pYes(img, question: qs[qi], keepImage: qi == 0)
            }
            await pj.remember(key(id, qi), v)
            return v
        }, onUpdate: { u in
            pA = u.p[0]; pB = u.p[1]
            resA.judged = u.judged; resB.judged = u.judged
            update(0, resA); update(1, resB)
            return !u.firstAnswer && !Task.isCancelled      // stop at the first answer, as the single walk does
        })
        let (h, mi, d) = (await prefetch.hits, await prefetch.misses, await prefetch.dropped)
        Judge.logMem("PERSONFIRST pair \(a.name) | \(b.name): \(pA.count) photos asked both of \(pids.count) | "
                     + "PERSONPREFETCH \(h) ahead, \(mi) on the spot, \(d) for nothing | PERSONSPLIT "
                     + (await SearchEngine.personSplitLine()))
        let frameAt = Dictionary(ident.compactMap { k in f.box[best[k]].frameT.map { (ids[k], $0) } }, uniquingKeysWith: { a, _ in a })
        return (PersonScored(ids: pids, pYes: pA, unchecked: m.unchecked.count, note: bodyNote, frameAt: frameAt),
                PersonScored(ids: pids, pYes: pB, unchecked: m.unchecked.count, note: bodyNote, frameAt: frameAt))
    }

    static func bodyShown(_ f: StoredFace) -> Bool {
        bodyVisible(face: Rect(f.box[0], f.box[1], f.box[2], f.box[3]), imageW: f.imageW, imageH: f.imageH)
    }

    /// The person is the PHOTO'S SUBJECT (12-19, checking the example albums: a FaceTime screenshot of his father with
    /// him in the corner inset, a home-screen screenshot, a tablecloth): not a screenshot, and their face is the
    /// largest face in the photo. Item indices (into `ids`) that pass.
    static func subjectItems(faces f: LibraryFaces, ids: [String],
                             items: [FindPicsCore.LibraryItem], best: [Int], members: [Int]) -> Set<Int> {
        var largest = [String: Double]()
        for (i, it) in f.item.enumerated() {
            let b = f.box[i].box, a = (b[2] - b[0]) * (b[3] - b[1]) / max(1, f.box[i].imageW * f.box[i].imageH)
            // areas are fractions of the face's OWN frame (imageW/H); a video's faces compete per frame, not across the video
            let key = faceFrameKey(item: it, frameT: f.box[i].frameT)
            largest[key] = max(largest[key] ?? 0, a)
        }
        var ok = Set<Int>()
        for k in members where k < items.count && !items[k].isScreenshot {
            let b = f.box[best[k]].box
            let a = (b[2] - b[0]) * (b[3] - b[1]) / max(1, f.box[best[k]].imageW * f.box[best[k]].imageH)
            if a >= (largest[faceFrameKey(item: ids[k], frameT: f.box[best[k]].frameT)] ?? 0) * 0.999 { ok.insert(k) }
        }
        return ok
    }

    /// At most this many body-visible photos are read and embedded per pair search (each is a full-resolution read, the
    /// slow part, ~8 s when the original is in iCloud); the walk spreads them over events (lookWalkOrder, capped per event).
    static let exampleScanCap = 800, exampleEventCap = 6

    /// TWO LOOKS FROM EXAMPLE PHOTOS (12-18). No judge: the person's body crop of each eligible photo is embedded by the
    /// app's image embedder and assigned to the side whose example crops it is closer to (FindPicsCore.assignByExamples).
    /// nil when the pair cannot share a scope or an example side has no usable photo (the caller then runs the judge pair).
    func runPersonPairByExamples(_ a: Album, _ b: Album, examples: (a: [String], b: [String]), refs r0: [[Float]],
                                 others: [[[Float]]], negatives: [[Float]] = [],
                                 update: @escaping @Sendable (Int, AlbumResult) -> Void) async throws -> PairByExamples? {
        let f = await index.allFaces()
        let small = await index.uncheckedFaceItems()
        let ids = Array(Set(f.item)).sorted()
        let num = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let items = await index.libraryItems(order: ids)
        let maskA = scopeMask(items, a)
        guard maskA == scopeMask(items, b) else { return nil }
        // identity once over the whole library (the examples need not lie in the search's dates), then the scope
        let m = matchPerson(faces: f.emb, faceItem: f.item.map { num[$0]! }, faceChecked: f.item.map { !small.contains($0) },
                            nItems: ids.count, inScope: [Bool](repeating: true, count: ids.count), refs: r0, others: others,
                            profile: SearchEngine.faceProfile, negatives: negatives)
        let best = m.best, member = Set(m.members)
        func vec(_ id: String, _ face: StoredFace) async throws -> [Float]? {
            if let c = await CropVectorCache.shared.get(id, face) { return c }
            guard let img = await SearchEngine.plainPersonCrop(id: id, face: face, allowDownload: true) else { return nil }
            let v = try embedder.vector(of: img)
            await CropVectorCache.shared.put(id, face, v)
            return v
        }
        func exampleVectors(_ list: [String]) async throws -> [[Float]] {
            var out = [[Float]]()
            for id in list {
                guard let i = num[id], member.contains(i), let v = try await vec(id, f.box[best[i]]) else { continue }
                out.append(v)
            }
            return out
        }
        let exA = try await exampleVectors(examples.a), exB = try await exampleVectors(examples.b)
        guard !exA.isEmpty, !exB.isEmpty else { return nil }
        let subject = SearchEngine.subjectItems(faces: f, ids: ids, items: items, best: best, members: m.members)
        let candidates = m.members.filter { maskA[$0] && subject.contains($0) && SearchEngine.bodyShown(f.box[best[$0]]) }
        let pids = candidates.map { ids[$0] }
        let faceOf = Dictionary(uniqueKeysWithValues: candidates.map { (ids[$0], f.box[best[$0]]) })
        let taken = await index.entries
        let ev = events(pids.map { taken[$0]?.taken })
        let eventOf = Dictionary(uniqueKeysWithValues: zip(pids, ev.map(String.init)))
        let seed = Int(truncatingIfNeeded: fnv1a64(a.person ?? a.name))
        let walk = lookWalkOrder(ids: pids, eventOf: eventOf, seed: seed, cap: SearchEngine.exampleEventCap)
            .prefix(SearchEngine.exampleScanCap).map { pids[$0] }
        var resA = AlbumResult(name: a.name), resB = AlbumResult(name: b.name)
        resA.inScope = walk.count; resB.inScope = walk.count
        let prefetch = Prefetcher<CIImage> { id in
            guard let face = faceOf[id] else { return nil }
            return await SearchEngine.plainPersonCrop(id: id, face: face)
        }
        var vectors = [String: [Float]]()
        for (n, id) in walk.enumerated() {
            if Task.isCancelled { break }
            var vv: [Float]? = await CropVectorCache.shared.get(id, faceOf[id]!)
            if vv == nil {
                await prefetch.want(Array(walk[n..<min(walk.count, n + 1 + SearchEngine.personLookahead)]))
                if let img = await prefetch.take(id) {
                    vv = try embedder.vector(of: img)
                    await CropVectorCache.shared.put(id, faceOf[id]!, vv!)
                }
            }
            if let v = vv { vectors[id] = v }
            if (n + 1) % 10 == 0 { resA.judged = n + 1; resB.judged = n + 1; update(0, resA); update(1, resB) }
            // save as it goes: 12-19 04:3x a mirroring pause sent the app to the background at ~400 of 800 and every
            // vector read so far was lost with it
            if (n + 1) % 50 == 0 { await CropVectorCache.shared.save(); Judge.logMem("LOOKEXAMPLES \(n + 1) of \(walk.count) read, \(vectors.count) compared") }
        }
        await prefetch.want([])
        await CropVectorCache.shared.save()
        let r = assignByExamples(vectors: vectors, examplesA: exA, examplesB: exB)
        var note = "Sorted by your example photos (\(exA.count) + \(exB.count)), comparing the person crop of each photo; "
            + "only photos where your body is in the frame count: \(vectors.count.formatted()) of \(candidates.count.formatted()) "
            + "such photos were compared."
        if !r.separable { note = "Your example photos look too alike to tell the two looks apart; pick clearer ones. " + note }
        return PairByExamples(ids: Array(vectors.keys), side: r.side, score: r.score, eligible: candidates.count, compared: vectors.count,
                              examplesUsed: (exA.count, exB.count), separable: r.separable, unchecked: m.unchecked.count, note: note,
                              frameAt: faceOf.compactMapValues(\.frameT))
    }

    /// WHERE A PERSON SEARCH'S TIME ACTUALLY GOES (M64/M66). The flagship has now failed to finish twice on the
    /// device - 4 judge calls in 10 minutes on 10-12, and nothing at all overnight - and the suspicion is that the
    /// cost is not the judge but THIS: every judged photo is read at full resolution, which for an iCloud-only
    /// original means a download per photo. The rule is that the judge is never shown a smaller copy, so the fix
    /// cannot be to lower resolution; it has to be prefetching, ordering or skipping. That decision needs the
    /// number, so each read is timed and reported every 10 photos: read seconds vs the rest.
    /// THE SPLIT THE CLUSTER ASKED FOR (M100(4), repeated as M105(h)): read vs crop+box vs judge, per photo. It
    /// decides what the flagship fix has to be, and the three have different fixes - a read is prefetching or
    /// ordering, a crop is cheaper pixels, a judge call is nothing but fewer calls.
    /// AND IT CORRECTS A NUMBER I GAVE THE CLUSTER. I reported 7.95 s/photo for "person searches" from PERSONREAD
    /// (90 photos, 715.4 s), and PERSONREAD wrapped redBoxCrop only - the full-resolution read AND the crop AND the
    /// box, with NO judge call in it. So 7.95 s was image preparation, and the judge's ~3.17 s sits on top of it.
    /// A person leaf is therefore at least ~11.1 s, not 7.95, and the price in SearchEngine was too low.
    /// A tiny actor rather than a lock: the counters are touched from an async context, where NSLock is unavailable.
    private actor ReadClock {
        private var read = 0.0, crop = 0.0, judge = 0.0, n = 0, judged = 0
        func addPrep(read r: Double, crop c: Double) -> (Int, Double, Double) {
            read += r; crop += c; n += 1; return (n, read, crop)
        }
        func addJudge(_ s: Double) -> (Int, Double) { judge += s; judged += 1; return (judged, judge) }
        func line() -> String {
            String(format: "read %.2f s + crop/box %.2f s + judge %.2f s = %.2f s per photo "
                   + "(%d prepared, %d judged)",
                   n > 0 ? read / Double(n) : 0, n > 0 ? crop / Double(n) : 0,
                   judged > 0 ? judge / Double(judged) : 0,
                   (n > 0 ? (read + crop) / Double(n) : 0) + (judged > 0 ? judge / Double(judged) : 0),
                   n, judged)
        }
    }
    private static let readClock = ReadClock()

    /// The split as one line, for the end of a person album.
    static func personSplitLine() async -> String { await readClock.line() }

    /// Time one judge call of a person search into the same clock, so the three parts are reported together.
    static func timedPersonJudge<T>(_ work: () async throws -> T) async throws -> T {
        let t0 = Date()
        let out = try await work()
        _ = await readClock.addJudge(Date().timeIntervalSince(t0))
        return out
    }

    /// The analysed image (same size the faces were found on), cropped around the person, red box on them.
    static func redBoxCrop(id: String, face: StoredFace) async -> CIImage? {
        var readS = 0.0
        let t0 = Date()
        let out = await redBoxCropInner(id: id, face: face, readSecs: &readS)
        let prep = Date().timeIntervalSince(t0)
        let (n, r, c) = await readClock.addPrep(read: readS, crop: max(0, prep - readS))
        if n % 10 == 0 {
            Judge.logMem(String(format: "PERSONSPLIT %d photos: read %.2f s + crop/box %.2f s each | %@",
                                n, r / Double(n), c / Double(n), await readClock.line()))
        }
        return out
    }

    /// The same person crop WITHOUT the red box: what the image embedder sees when photos are compared with example
    /// photos (a red rectangle would be part of every vector).
    /// `allowDownload`: the few EXAMPLE photos may be fetched from iCloud (12-19 18:01: examples picked from years ago had
    /// no local copy, the side came back empty and the pair fell through to the judge path); the 800 candidates may not.
    static func plainPersonCrop(id: String, face: StoredFace, allowDownload: Bool = false) async -> CIImage? {
        var readS = 0.0
        if allowDownload, face.frameT == nil, case .full(let ui) = await PhotoLibrary.read(id, side: 1280, purpose: .judge),
           let c = ui.cgImage {
            return cropPlain(c, face: face)
        }
        return await redBoxCropInner(id: id, face: face, readSecs: &readS, boxed: false)
    }

    private static func cropPlain(_ cg: CGImage, face: StoredFace) -> CIImage? {
        let sx = Double(cg.width) / face.imageW, sy = Double(cg.height) / face.imageH
        let fr = Rect(face.box[0] * sx, face.box[1] * sy, face.box[2] * sx, face.box[3] * sy)
        let (crop, _) = personCrop(face: fr, imageW: Double(cg.width), imageH: Double(cg.height))
        guard crop.x2 > crop.x1, crop.y2 > crop.y1,
              let sub = cg.cropping(to: CGRect(x: crop.x1, y: crop.y1, width: crop.x2 - crop.x1, height: crop.y2 - crop.y1)) else { return nil }
        return CIImage(cgImage: sub)
    }

    private static func redBoxCropInner(id: String, face: StoredFace, readSecs: inout Double, boxed: Bool = true) async -> CIImage? {
        let cg: CGImage
        let r0 = Date()
        if let t = face.frameT {                 // a video: the frame the face was seen in
            guard let ci = await VideoFrames.frame(id, at: t), let c = CIContext().createCGImage(ci, from: ci.extent) else { return nil }
            cg = c
        } else {
            // the JUDGE's red-box crop: full resolution only (an iCloud original is downloaded when allowed); never a
            // smaller stand-in. A PLAIN crop only feeds the image embedder (224 px input), so the phone's local copy
            // (~480-640 px, no download) is enough - 12-18: the example sort read up to 800 iCloud originals, ~8 s each.
            if !boxed {
                // local copy only (no iCloud download): a photo with no usable copy on the phone is skipped, not waited
                // for - 12-19: the fallback to the 1280 px original made ~6 s per photo
                guard let local = await PhotoLibrary.image(id, side: 640, network: false), let c = local.cgImage,
                      max(c.width, c.height) >= 320 else { return nil }
                cg = c
            } else {
                guard case .full(let ui) = await PhotoLibrary.read(id, side: 1280, purpose: .judge), let c = ui.cgImage else { return nil }
                cg = c
            }
        }
        readSecs = Date().timeIntervalSince(r0)
        return cropAround(cg, face: face, boxed: boxed)
    }

    /// The person crop of an already-read photo, red box drawn when `boxed` (what the judge is shown).
    static func cropAround(_ cg: CGImage, face: StoredFace, boxed: Bool, body: Bool = false) -> CIImage? {
        let sx = Double(cg.width) / face.imageW, sy = Double(cg.height) / face.imageH
        let fr = Rect(face.box[0] * sx, face.box[1] * sy, face.box[2] * sx, face.box[3] * sy)
        let (crop, box) = body ? personBodyCrop(face: fr, imageW: Double(cg.width), imageH: Double(cg.height))
                               : personCrop(face: fr, imageW: Double(cg.width), imageH: Double(cg.height))
        let cw = Int(crop.x2 - crop.x1), ch = Int(crop.y2 - crop.y1)
        guard cw > 0, ch > 0, let sub = cg.cropping(to: CGRect(x: crop.x1, y: crop.y1, width: Double(cw), height: Double(ch))),
              let ctx = CGContext(data: nil, width: cw, height: ch, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.draw(sub, in: CGRect(x: 0, y: 0, width: cw, height: ch))
        if boxed {
            ctx.setStrokeColor(red: 1, green: 0, blue: 0, alpha: 1)
            let lw = CGFloat(boxLineWidth(cropW: Double(cw), cropH: Double(ch))); ctx.setLineWidth(lw)
            // CGContext origin is bottom-left; the box is in top-left coordinates
            ctx.stroke(CGRect(x: box.x1 + Double(lw) / 2, y: Double(ch) - box.y2 + Double(lw) / 2,
                              width: box.x2 - box.x1 - Double(lw), height: box.y2 - box.y1 - Double(lw)))
        }
        return ctx.makeImage().map { CIImage(cgImage: $0) }
    }
}

/// Within-person rank (fraction of the person's photos scoring at or below), like the server's `rel`.
// withinPersonRank: FindPicsCore (Pairing.swift), tested against the engine.
