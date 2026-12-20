@preconcurrency import FindPicsCore
import FindPicsCore
import PhotosUI
import SwiftUI

struct SearchView: View {
    @EnvironmentObject var model: AppModel
    @State var text = ""
    @State var showing: String?
    @State var saved = ""
    @State var opened = Set<String>()     // expanded "+N similar" stacks
    @State var subjectOpen = false              // "find a specific pet / thing / place" from example photos
    @State var subjectPicks: [PhotosPickerItem] = []
    @State var subjectName = ""
    @State var subjectKind = ""
    /// Whether the search field is up. Closed on submit: see the note on .searchable below.
    @State var searchFieldUp = false
    /// M57(4): the public food-photo labelling sheet is open.
    @State var foodNotionOpen = false
    @State var labelSession: LookLabelSession?
    @State var labelOpen = false
    @State var labelBusy = false
    @State var lookExamplesOpen = false         // example photos for a look pair

    var body: some View {
        NavigationStack {
            ScrollView {
                if let p = model.indexProgress {
                    Text(p.faces ? faceUpgradeLine(checked: p.done, total: p.total)
                                   + " photos with faces read at full size (Wi-Fi; people searches use a photo once its faces are read)."
                         : p.downloading ? "Reading the rest from iCloud (\(max(0, p.total - p.done).formatted()) left; Wi-Fi; nothing is uploaded). Everything already read is searchable now; the rest continues while you use find pics, or while the phone charges (don't swipe find pics away)."
                                       : "Adding new photos to the search (\(max(0, p.total - p.done).formatted()) left).")
                        .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                    // a bar + measured rate / time left: a slow pass must not look like a stuck app (Reza 10-08). The
                    // bar and headline count the WHOLE library, so they never go down across launches (MAC 08:47)
                    if !p.faces, model.libraryCount > 0 {
                        let s = searchableSoFar(libraryCount: model.libraryCount, passTotal: p.total, passDone: p.done)
                        Text("\(s.formatted()) of \(model.libraryCount.formatted()) photos and videos searchable")
                            .font(.caption.bold()).padding(.horizontal)
                        ProgressView(value: Double(s), total: Double(model.libraryCount)).padding(.horizontal)
                    } else {
                        ProgressView(value: Double(min(p.done, p.total)), total: Double(max(p.total, 1))).padding(.horizontal)
                    }
                    Text(model.progressETA ?? "Working… (estimating time left)")
                        .font(.caption2).foregroundStyle(.secondary).padding(.horizontal)
                }
                // the frames pass, secondary to the line above: every video is already searchable by its cover frame;
                // sweep 1 ("Checking more of each video") then sweep 2 ("Looking closer inside videos"), whole job
                if let v = model.videoFrames,
                   let line = videoFramesLine(sweep1Done: v.sweep1Done, sweep2Done: v.sweep2Done, videos: v.videos,
                                              unreadable: v.unreadable, longVideos: v.longVideos) {
                    Text(line).font(.caption2).foregroundStyle(.secondary).padding(.horizontal)
                }
                if !model.faceReindexNote.isEmpty {
                    Text(model.faceReindexNote).font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                }
                if !model.indexStatus.isEmpty {
                    Text(model.indexStatus).font(.caption).foregroundStyle(.orange).padding(.horizontal)
                }
                if !model.nightPassLine.isEmpty {
                    Text(model.nightPassLine).font(.caption2).foregroundStyle(.secondary).padding(.horizontal)
                }
                if !model.engineNote.isEmpty {
                    Text(model.engineNote).font(.caption).foregroundStyle(.orange).padding(.horizontal)
                }
                if !model.planNote.isEmpty { Text(model.planNote).font(.footnote).foregroundStyle(.secondary).padding(.horizontal) }
                if DevTools.enabled, !model.foodNotion.isEmpty {   // #foodnotion is a developer measurement
                    // THE SHEET HANGS OFF THIS BUTTON, not off the NavigationStack. SwiftUI honours ONE .sheet per
                    // view, and the stack already had four chained onto it, so this one was silently shadowed by
                    // the one declared after it - the button worked, nothing appeared (Reza 10-12: "im trying to
                    // click blue button nothign happens").
                    Button("Check these \(model.foodNotion.count) photos") {
                        Judge.logMem("FOODNOTION tapped files=\(model.foodNotion.count)")
                        foodNotionOpen = true
                    }
                    .buttonStyle(.borderedProminent).padding(.horizontal)
                    .sheet(isPresented: $foodNotionOpen) {
                        SampleCheckSheet(query: "food notion 35", ids: [], files: model.foodNotion,
                                         ask: "Is this a food photo?")
                    }
                }
                if let offer = model.lookPairOffer {   // ABOVE the albums (12-19: under 300 photos nobody could reach it); shown at once: examples need no judge pass (Reza 12-18: "don't see teach it with examples")
                    // the sheet hangs off this button (one .sheet per view; see the foodNotion button above)
                    VStack(alignment: .leading, spacing: 4) {
                        Button(offer.using == nil ? "Teach it with example photos" : "Change my example photos") { lookExamplesOpen = true }
                            .buttonStyle(.borderedProminent)
                        Text(offer.using.map { "Sorted by \($0.0) + \($0.1) photos you picked." }
                             ?? "Pick a few photos of each look and these albums are sorted by them.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    .padding(.horizontal)
                    .sheet(isPresented: $lookExamplesOpen) {
                        LookExamplesSheet(offer: offer) { a, b in lookExamplesOpen = false; model.provideLookExamples(a: a, b: b) }
                    }
                    // LABEL MY PHOTOS (12-19): tap through your own photos one by one to teach it these two looks
                    VStack(alignment: .leading, spacing: 4) {
                        Button(labelBusy ? "Getting your photos ready..." : "Label my photos (helps it learn)") {
                            labelBusy = true
                            Task {
                                labelSession = await model.makeLabelSession(offer)
                                labelBusy = false
                                labelOpen = labelSession != nil
                            }
                        }.buttonStyle(.bordered).disabled(labelBusy)
                        Text("Tell it, photo by photo, which look is you: \(offer.nameA), \(offer.nameB), or neither. It stays on this phone.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    .padding(.horizontal)
                    .fullScreenCover(isPresented: $labelOpen) {
                        if let s = labelSession { LookLabelView(s: s) { labelOpen = false } }
                    }
                }
                ForEach(model.results) { r in
                    AlbumCard(r: r, groups: model.bursts[r.id] ?? [], opened: $opened, showing: $showing, saved: $saved)
                }
                if model.lookingOn {
                    // RESULTS 44b: after the first answer the search keeps looking, paced by the phone's temperature
                    Button("Stop looking") { model.stopLooking() }.padding()
                } else if !model.busy, !model.results.isEmpty, model.results.contains(where: { $0.judged < $0.inScope }) {
                    // THE JUDGE IS BEHIND THIS BUTTON NOW, AND THE BUTTON SAYS WHAT IT COSTS (M95(a)). It used to
                    // start on its own the moment the quick answer appeared and run for 20-32 minutes, heating the
                    // phone, for an answer the person may already have been happy with. The price is the cascade's own
                    // floor (CascadeSession.judgeFloor) at 2.4 s a photo measured on this phone - a floor, so the
                    // wording is "about" and "at least", never a promise.
                    // ONE CAREFUL MODE, AND THE BUTTON SAYS WHAT IT DOES RATHER THAN "check these" (M97(1)). The
                    // quick answer's known weakness is photos it MISSED, not photos it got wrong - the cluster
                    // measures the facts scorer at ~.97 precision but ~79% of the judge's matches - and only the
                    // cascade can add. A "remove the wrong ones" button would spend an hour mostly confirming.
                    // "AT LEAST", never "about" (M96(1)): judgeFloor is a minimum and an extension can only push the
                    // real cost past it, so the screen must not understate what it is asking for.
                    if let cost = model.carefulCost {
                        Button("Look for photos the quick check missed — the AI opens at least \(cost.calls.formatted()) photos, at least \(cost.words)") {
                            Judge.logMem("CAREFUL tapped: floor \(cost.calls) calls, \(Int(cost.seconds)) s")
                            model.rerun(careful: true)
                        }.buttonStyle(.borderedProminent).padding(.horizontal)
                        // WHAT THE FLOOR ACTUALLY UNDERSTATES BY (M102(4)). RESULTS 71 measured the real careful
                        // cost against this same floor: median 1.0x, p90 2.0-2.3x, worst 10x.
                        // So the floor is a good median and a bad promise, and the screen says so in one line
                        // rather than letting "at least" quietly carry a factor of two.
                        Text("About 1 in 10 checks takes twice that.")
                            .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                        if cost.seconds > 15 * 60 {
                            Text("Best on the charger, with find pics open.")
                                .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                        }
                    }
                    // THE SECOND, CHEAPER BUTTON (M102(3), D5). My M97 premise was wrong: I had told this screen
                    // the quick answer's only weakness was photos it MISSED, so one button was enough. RESULTS 71
                    // measures it ALSO including ~25% the judge rejects - precision .47-.75 for objects,
                    // attributes, person+look, multi-hop, vague and follow-ups. Re-checking what is already on
                    // screen is bounded by the number of results, so it is the cheap half of the two.
                    if let v = model.verifyShownCost {
                        // careful: true AS WELL - the engine's verify pass is `if careful, verifyShownOnly`, so the
                        // flag on its own silently falls through to an ordinary search.
                        // "photos it showed" is v.photos; the TIME comes from v.calls, which is larger whenever the
                        // plan has an exclude or filter question (M98(3)). Saying "N photos" and pricing it off the
                        // photo count would understate exactly those plans.
                        Button("Check the \(v.photos.formatted()) photos it showed and remove the wrong ones — up to \(v.words)") {
                            Judge.logMem("VERIFYSHOWN tapped: \(v.photos) photos, up to \(v.calls) judge calls")
                            model.rerun(careful: true, verifyShownOnly: true)
                        }.padding(.horizontal)
                        Text("This can only take out photos it got wrong, never find one it missed.")
                            .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                    }
                    if model.carefulSameAnswer {
                        Text("For this kind of question the careful check would give the same answer.")
                            .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                    }
                    Button("Look at everything (slower, more complete)") { model.rerun(exhaustive: true) }.padding()
                    if let h = model.lookAtEverythingPrice {
                        Text("Look at everything has the AI open every photo — about \(h).")
                            .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
                    }
                }
                if !saved.isEmpty { Text(saved).font(.footnote).padding() }
                Text("Your photos never leave this phone.").font(.caption2).foregroundStyle(.secondary).padding()
                // THE SEARCH BAR FLOATS OVER THIS LIST, so whatever is last gets hidden behind it. Seen in the
                // Simulator (11-06): "Look at everything" was half under the bar as soon as the careful-check button
                // and its warning were added above it. Room for the bar, so the last control is always reachable.
                Color.clear.frame(height: 72)
            }
            .navigationTitle("find pics")
            .toolbar {
                // The engine menu and Self-check are developer tools: a store build shows neither (DevTools.swift).
                if DevTools.enabled {
                ToolbarItem(placement: .topBarLeading) {
                    Menu("Model: \(model.engine)") {   // side-by-side test: same searches, different judge/planner
                        Button("Qwen (downloaded)") { model.engine = "qwen" }
                        Button("Qwen3-VL photo judge") { model.engine = "qwen3vl" }
                        Button("Two-model vote (Qwen3-VL + Qwen3.5)") { model.engine = "vote" }
                        Button("Apple, 1-10 rating") { model.engine = "apple-rating" }
                        Button("Apple, 0-100 rating") { model.engine = "apple-rating100" }
                        Button("Apple, yes/no") { model.engine = "apple-yesno" }
                    }.font(.caption)
                }
                }
                ToolbarItem(placement: .bottomBar) {
                    Button("Find a specific pet or thing…") { subjectOpen = true }.font(.footnote)
                }
                ToolbarItem(placement: .bottomBar) {
                    NavigationLink("People") { PeopleView(model: model) }.font(.footnote)   // who is "me", fix a wrong pick [F8]
                }
                ToolbarItem(placement: .bottomBar) {
                    NavigationLink("Past searches") { PastSearchesView(model: model) }.font(.footnote)
                }
                if DevTools.enabled {
                    ToolbarItem(placement: .topBarTrailing) {
                        NavigationLink("Self-check") { SelfCheckView(embedder: model.embedder, faces: model.faceEngine) }
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    NavigationLink("About") { AboutView() }
                }
            }
            // CLOSE THE SEARCH FIELD ONCE THE SEARCH HAS BEEN ASKED FOR. MEASURED 10-12: with the field still
            // active, taps in the results landed roughly one control ABOVE where they were aimed - Reza tapped
            // "Check a sample" three times and got the photo under it (device log: PHOTOVIEW opened, no AUDIT
            // tapped), then found it himself: "i clicked above check a sample and look my screen now" -> AUDIT
            // tapped + AUDIT open. An active .searchable field inserts itself into the scroll view, and the hit
            // testing below it ends up offset by its height. Dismissing it also stops the keyboard covering the
            // results, which is what anyone would expect after pressing Search.
            .searchable(text: $text, isPresented: $searchFieldUp, prompt: "e.g. me looking heavier vs me looking fit")
            .onSubmit(of: .search) {
                let follow = !model.results.isEmpty && looksLikeFollowUp(text)
                model.search(text, followUp: follow); text = ""
                searchFieldUp = false
            }
            .overlay { if model.busy && model.results.isEmpty { ProgressView("Understanding your request…") } }
            .overlay {
                if model.chargerModeOn {       // describe while charging: black screen, tap to stop
                    ZStack {
                        Color.black.ignoresSafeArea()
                        Text("Describing your photos while charging. \(model.nightPassLine)\nTap to stop.")
                            .font(.footnote).foregroundStyle(.gray.opacity(0.5)).multilineTextAlignment(.center).padding()
                    }
                    .contentShape(Rectangle())
                    .onTapGesture { model.endChargerMode() }
                }
            }
            .sheet(item: Binding(get: { showing.map { Shown(id: $0) } }, set: { showing = $0?.id })) { s in FullPhoto(id: s.id) }
            .sheet(isPresented: $subjectOpen) {
                NavigationStack {
                    Form {
                        PhotosPicker("Pick 1-3 photos of it", selection: $subjectPicks, maxSelectionCount: 3, matching: .images,
                                     photoLibrary: .shared())
                        Text("\(subjectPicks.count) photo(s) picked").font(.caption)
                        TextField("Its name (e.g. Max)", text: $subjectName)
                        TextField("What it is (e.g. dog, bike, house)", text: $subjectKind)
                        Button("Find it") {
                            let ids = subjectPicks.compactMap { $0.itemIdentifier }
                            subjectOpen = false
                            model.searchSubject(ids: ids, name: subjectName.isEmpty ? "it" : subjectName,
                                                kind: subjectKind.isEmpty ? "thing" : subjectKind)
                        }.disabled(subjectPicks.isEmpty)
                    }.navigationTitle("A specific pet or thing")
                }
            }
            .sheet(isPresented: $model.askSubject) {
                if let ask = model.pendingSubject {
                    SubjectAskSheet(ask: ask) { ids in model.provideSubjectPhotos(ids) }
                }
            }
        }
        // "Who is X?" on the stack itself, not on its root view: it opens from a search AND from the pushed People screen
        .sheet(isPresented: $model.askWhichFace) { FacePickerSheet(model: model) }
    }

    /// "only the ones outdoors", "also videos", "drop the blurry ones": edits the current search.
    func looksLikeFollowUp(_ t: String) -> Bool {
        t.lowercased().range(of: #"^(only|also|just|but|and|without|no |not |drop|remove|exclude|actually|make it|now)\b"#, options: .regularExpression) != nil
    }
}

struct Shown: Identifiable { let id: String }

/// "This is me heavier / this is me fit": a few example photos for each side of a look pair, remembered per person and pair.
struct LookExamplesSheet: View {
    let offer: LookPairOffer
    let save: ([String], [String]) -> Void
    @State var picksA: [PhotosPickerItem] = []
    @State var picksB: [PhotosPickerItem] = []
    var body: some View {
        NavigationStack {
            Form {
                Text("Pick about 3 photos for each look, ones where your body is in the picture.").font(.headline)
                Text("find pics then sorts your photos by which set they look more like, on this phone.")
                    .font(.footnote).foregroundStyle(.secondary)
                Section(offer.nameA) {
                    PhotosPicker("Pick photos", selection: $picksA, maxSelectionCount: 6, matching: .images, photoLibrary: .shared())
                    Text("\(picksA.count) photo(s) picked").font(.caption)
                }
                Section(offer.nameB) {
                    PhotosPicker("Pick photos", selection: $picksB, maxSelectionCount: 6, matching: .images, photoLibrary: .shared())
                    Text("\(picksB.count) photo(s) picked").font(.caption)
                }
                Button("Sort my photos") {
                    save(picksA.compactMap { $0.itemIdentifier }, picksB.compactMap { $0.itemIdentifier })
                }   // a side left empty keeps its saved examples (12-19: Reza changed only "heavier" and could not sort)
                .disabled((picksA.isEmpty && (offer.using?.0 ?? 0) == 0) || (picksB.isEmpty && (offer.using?.1 ?? 0) == 0) || (picksA.isEmpty && picksB.isEmpty))
            }.navigationTitle("Example photos")
        }
    }
}

/// "Show me Max: pick 1-3 clear photos of Max." A named pet / thing (FindPicsCore.namedSubjects); the picked photos are
/// remembered on this phone and the same search runs again as a subject search.
struct SubjectAskSheet: View {
    let ask: SubjectAsk
    let use: ([String]) -> Void
    @State var picks: [PhotosPickerItem] = []
    var body: some View {
        NavigationStack {
            Form {
                Text(ask.prompt).font(.headline)
                Text("find pics then looks for this \(ask.kind) in your library, side by side with these photos, on this phone.")
                    .font(.footnote).foregroundStyle(.secondary)
                PhotosPicker("Pick 1-3 photos", selection: $picks, maxSelectionCount: 3, matching: .images, photoLibrary: .shared())
                Text("\(picks.count) photo(s) picked").font(.caption)
                Button("Find \(ask.display)") { use(picks.compactMap { $0.itemIdentifier }) }.disabled(picks.isEmpty)
            }.navigationTitle(ask.display)
        }
    }
}

struct Thumb: View {
    let id: String
    @State var img: UIImage?
    var body: some View {
        Color.gray.opacity(0.15).aspectRatio(1, contentMode: .fit)
            .overlay { if let i = img { Image(uiImage: i).resizable().scaledToFill() } }
            .clipped().cornerRadius(6)
            .task { img = await PhotoLibrary.image(id, side: 300) }
    }
}

struct FullPhoto: View {
    let id: String
    @State var img: UIImage?
    @State var sharp = false
    /// TWO STAGES, because one was unusable (Reza 10-11: "when i click on an image it doesnt open up larger or
    /// take way too long"). Asking straight for 1600 px with network: true means an iCloud-only photo - which is
    /// nearly all of his library - downloads its original before ANYTHING appears, behind a bare spinner.
    /// So: show the local thumbnail at once (the grid already had it, so it costs nothing), then replace it with
    /// the full-size image when that arrives, and say plainly that it is still sharpening.
    @Environment(\.dismiss) private var dismiss

    /// A WAY OUT. 10-12: Reza tapped a photo, got a full-screen image with no title, no button and no hint, and
    /// spent several minutes looking for the Yes/No of a different screen - "am i blind go look at my phone".
    /// Swiping a sheet down is not discoverable, and nothing on screen said this was a photo rather than the app
    /// being broken. A plain Done button costs one line.
    var body: some View {
        NavigationStack {
            Group {
                if let i = img {
                    Image(uiImage: i).resizable().scaledToFit()
                        .overlay(alignment: .bottom) {
                            if !sharp {
                                Text("Loading the full-size photo…")
                                    .font(.caption).padding(6)
                                    .background(.ultraThinMaterial, in: Capsule()).padding(.bottom, 12)
                            }
                        }
                } else { ProgressView() }
            }
            .navigationTitle("Photo")
            .task { Judge.logMem("PHOTOVIEW opened") }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .task {
            if let quick = await PhotoLibrary.image(id, side: 600, network: false) { img = quick }
            if let big = await PhotoLibrary.image(id, side: 1600, network: true) { img = big }
            sharp = true
        }
    }
}


/// One album: header, progress, note, and the photo grid with "+N similar" stacks (split out of SearchView so the
/// compiler type-checks small pieces).
struct AlbumCard: View {
    let r: AlbumResult
    let groups: [Int]                 // burst group of each found photo (empty = no stacks yet)
    @Binding var opened: Set<String>
    @Binding var showing: String?
    @Binding var saved: String
    /// "Check a sample" (SampleCheck.swift): a random hand-check of the results, because a 41k result set cannot
    /// be eyed and the top of the ranking is the easy part of it.
    @State private var auditing = false

    /// Photos to show: the first photo of every stack, plus all photos of the stacks the person opened.
    struct Tile: Identifiable { let k: Int; let id: String; let n: Int }

    var visible: [Tile] {
        let g = groups, stacked = g.count == r.found.count
        var out: [Tile] = []
        for (k, id) in r.found.enumerated() {
            if !stacked { out.append(Tile(k: k, id: id, n: 1)); continue }
            let first = !g[..<k].contains(g[k])
            if first || opened.contains(key(k)) { out.append(Tile(k: k, id: id, n: first ? g.filter { $0 == g[k] }.count : 1)) }
        }
        return out
    }

    func key(_ k: Int) -> String { r.id.uuidString + "\(groups[k])" }

    /// NEVER A DENOMINATOR THE SEARCH WILL NOT REACH (Reza 11-05: "can you explain why i see 'searching checked 80 of
    /// 148k'"; M92(4)). It said "checked 80 of 148,428" while the fast answer was 80 calls into a stream that stops at
    /// about 480 - so it read as 0.05% done when it was nearer a sixth of the way through the thing it was doing. The
    /// scope is not the target. The one number that is honest while a search runs is how many photos it has checked;
    /// the scope goes back in only when it really was the target, an exhaustive run that reached it. What the answer
    /// is WORTH is `note`'s job (the first-answer bound), not this line's.
    var progressLine: String {
        let n = r.judged.formatted()
        // nothing opened by the AI: this is the quick answer, and "Checked 0 photos" beside "1,509 found" reads as a
        // bug. The note already says what the quick check did, so this line stays out of the way.
        if r.judged == 0 { return "" }
        if r.inScope > 0 && r.judged >= r.inScope { return "Checked all \(r.inScope.formatted()) photos in scope" }
        if r.stillLooking { return "Still looking — checked \(n) photos so far" }
        return r.done ? "The AI opened \(n) photos" : "Searching — the AI has opened \(n) photos"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            header
            if !progressLine.isEmpty { Text(progressLine).font(.caption).foregroundStyle(.secondary) }
            if !r.status.isEmpty { Text(r.status).font(.caption).foregroundStyle(.orange) }
            if !r.note.isEmpty { Text(r.note).font(.caption).foregroundStyle(.secondary) }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 100), spacing: 4)], spacing: 4) {
                ForEach(visible) { v in tile(v) }
            }
        }.padding(.horizontal)
    }

    var header: some View {
        HStack {
            Text("\(r.name) — \(r.found.count)").font(.headline)
            Spacer()
            // "Check a sample" DOES NOT WAIT FOR THE SEARCH. Reza, 10-12: "for food photos does check a sample
            // button come up after a while?" It did - it needed r.done, which for a judge-bound search is 10 min
            // on a cool phone and 45+ on a warm one, so he would have had to sit and watch for it. Sampling what
            // has been found so far is honest: the answers are stored per photo, so reopening the sheet after the
            // search finishes keeps them and recomputes the range against the final count.
            if !r.found.isEmpty {
                // NOT A FOOTNOTE. It was 11-point text in a crowded header row, next to the photo grid, and Reza
                // tapped a photo instead three times running. This is the control the whole measurement depends on.
                Button("Check a sample") {
                    // WHICH CONTROL ACTUALLY FIRED. 10-12: Reza says he is tapping this button and lands on the
                    // photo viewer instead, and no AUDIT line is ever written. Pixels cannot separate "he missed
                    // the button" from "the button fired and the sheet did not open", so both now say so.
                    Judge.logMem("AUDIT tapped: \(r.name) found=\(r.found.count) done=\(r.done)")
                    auditing = true
                }
                    .buttonStyle(.borderedProminent).controlSize(.regular).font(.callout)
                    .contentShape(Rectangle())
                if r.done { Button("Save as album") { save() }.font(.footnote) }
            }
        }
        // judged == 0 means no photo was ever opened by the judge: the results came from the face matcher or the
        // vectors alone, so the sheet says what a wrong one actually means (cluster, M43-ANSWER).
        .sheet(isPresented: $auditing) {
            SampleCheckSheet(query: r.name, ids: r.found, faceOnly: r.judged == 0, stillSearching: !r.done)
        }
    }

    func tile(_ v: Tile) -> some View {
        Thumb(id: v.id).onTapGesture { showing = v.id }
            .overlay(alignment: .topTrailing) {
                if let t = r.frameAt[v.id] {         // a video matched at this moment (FindPicsCore.frameTimeLabel)
                    Label(frameTimeLabel(t), systemImage: "video.fill").font(.caption2).padding(3)
                        .background(.black.opacity(0.6)).foregroundStyle(.white).cornerRadius(5).padding(3)
                }
            }
            .overlay(alignment: .bottomLeading) {
                if v.n > 1 {
                    Button(opened.contains(key(v.k)) ? "hide" : "+\(v.n - 1) similar") {
                        if opened.contains(key(v.k)) { opened.remove(key(v.k)) } else { opened.insert(key(v.k)) }
                    }.font(.caption2).padding(4).background(.black.opacity(0.6)).foregroundStyle(.white).cornerRadius(6).padding(4)
                }
            }
    }

    func save() {
        let name = r.name, ids = r.found
        Task { @MainActor in
            if PhotoLibrary.isLimited {   // limited access: albums cannot be created
                saved = "To save albums, allow Full Access: Settings > find pics > Photos."
                return
            }
            do { try await PhotoLibrary.saveAlbum(named: name, ids: ids); saved = "Saved '\(name)'" }
            catch { saved = "Could not save '\(name)': \(error.localizedDescription)" }
        }
    }
}
