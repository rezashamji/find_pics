// The face-matching consent screen and the People switch (App Store build). Logic and tests: FindPicsCore/FaceConsent.swift.
import SwiftUI

/// Shown once, before anything reads a face. Both buttons lead into the app; "Not now" is a full, working app.
struct FaceConsentScreen: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("Search for people by face?").font(.title2.bold())
                Text("If you turn this on, find pics looks at the faces in your photos and videos so you can search for a person (\"me at the beach\", \"Mom in a red dress\").")
                Text("What happens to faces").font(.headline)
                VStack(alignment: .leading, spacing: 8) {
                    Label("Faces are found and turned into a short list of numbers on this iPhone. Nothing about a face ever leaves your phone.", systemImage: "iphone")
                    Label("Those numbers are used only to tell whose face is whose for your searches. Not for ads, not to identify anyone to anybody.", systemImage: "person.crop.circle")
                    Label("You can turn this off at any time in People. That deletes every face number find pics stored, and the people you named. Your photos are never touched.", systemImage: "trash")
                    Label("Deleting find pics deletes it all too.", systemImage: "xmark.bin")
                }.font(.subheadline)
                Text("If you say Not now, everything else still works: searching by what is in a photo, places, dates, pets and things, and albums. Searches that name a person will say face matching is off.")
                    .font(.footnote).foregroundStyle(.secondary)
                Text("Face data can be sensitive. Turn this on only for photos you are allowed to search, and only if you are comfortable with it.")
                    .font(.footnote).foregroundStyle(.secondary)
                Button { model.grantFaceMatching() } label: { Text("Turn on face matching").frame(maxWidth: .infinity) }
                    .buttonStyle(.borderedProminent).controlSize(.large)
                Button { model.declineFaceMatching() } label: { Text("Not now").frame(maxWidth: .infinity) }
                    .buttonStyle(.bordered).controlSize(.large)
            }.padding()
        }
    }
}

/// The switch inside People. Turning it off asks first, because it deletes.
struct FaceMatchingSection: View {
    @ObservedObject var model: AppModel
    @State private var confirmOff = false
    @State private var erasing = false
    var body: some View {
        Section(footer: Text(model.faceMatchingOn
            ? "Face matching is on. Turning it off deletes the face data find pics stored on this phone. Your photos are not touched."
            : "Face matching is off: no face has been read since you turned it off, and none is stored. Searches that name a person need it on.")) {
            Toggle("Face matching", isOn: Binding(
                get: { model.faceMatchingOn },
                set: { on in
                    if on { model.grantFaceMatching() } else { confirmOff = true }
                }))
                .disabled(erasing)
        }
        .confirmationDialog("Delete find pics' face data? This removes every face number it stored and the people you named. Your photos are not touched.",
                            isPresented: $confirmOff, titleVisibility: .visible) {
            Button("Turn off and delete face data", role: .destructive) {
                erasing = true
                Task { await model.switchOffFaceMatching(); erasing = false }
            }
            Button("Keep face matching on", role: .cancel) {}
        }
    }
}
