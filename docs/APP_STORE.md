# App Store materials (final text 2026-12-19; nothing published or entered into App Store Connect)

Text below is ready to paste. Items marked OWNER need Reza's Apple ID, money or legal judgement. The submission checklist is at the bottom.

## Listing

**Name (30 max):** find pics
**Subtitle (30 max; 29 used):** Search your photos, privately

**Promotional text (170 max, 154 used):**
Type what you're looking for in your own words. find pics searches your library on your iPhone, says how complete each answer is, and nothing is uploaded.

**Description (paste as is):**
find pics searches your photo library the way you'd describe a photo to a friend.

Type "food photos from last summer", "my cats", "dogs in the snow" or "sunsets at the beach" and find pics finds those photos and videos. Save any result as an album with one tap.

PRIVATE BY DESIGN
- Every photo is read and searched on your iPhone. Nothing is uploaded, ever. No accounts, no ads, no tracking.
- find pics never deletes or edits a photo. It only adds albums, and only when you tap Save.

HONEST ANSWERS
- Each answer says how complete it is, for example "at least 92% found, with 95% confidence", based on a random check of the photos it did not look at closely.

GETS BETTER WHILE YOU SLEEP
- While your iPhone charges, find pics quietly describes your photos, so searches get faster and more accurate.

PEOPLE, PETS AND THINGS
- Optional face matching (off until you turn it on): pick a face once, then search "me at the beach" or "Dad in a suit". Face data stays on your phone, and one switch deletes it.
- Show it a few photos of your pet or a favourite thing, then find every photo of it.

REQUIREMENTS
iPhone 15 Pro or newer (8 GB of memory). A one-time download of about 6 GB of on-device AI (Wi-Fi recommended), plus a further 1.8 GB later on Wi-Fi while charging. Large libraries take time to read the first time; it continues while the phone charges.

**What's New (version 1.0):** First release.

**Keywords (100 chars max; this string is 88):**
photo search,find photos,private,on-device,albums,people,pets,gallery,AI search,organize

**Category:** Photo & Video (primary), Productivity (secondary)
**Age rating:** 4+ (answer the questionnaire No to everything; user photos are not "user-generated content" shared with anyone)
**Price:** OWNER (free is simplest: no tax or banking forms)

## App Review notes
Use the text in docs/RELEASE.md ("Review notes to paste for App Review"); it was updated 11-22 for the ~6 GB + 1.8 GB
downloads. Add a demo note: the reviewer's test device needs photos in its library; the app is useful only with a
library of a few hundred photos or more. Expect questions about face recognition and download size.

## App Privacy ("nutrition label")
- Data collection: **Data Not Collected** (no analytics, no crash reporting, no accounts; the only network traffic is
  downloading the AI models from Hugging Face).
- Tracking: none. The privacy manifest (Sources/PrivacyInfo.xcprivacy) declares the same.

## Export compliance
Already answered in the app: ITSAppUsesNonExemptEncryption = NO (HTTPS and Apple system crypto only).

## Privacy policy and support pages (written 12-19; URL needs one OWNER click)
Static pages, accurate to the code (checked 12-19): docs/site/privacy.html and docs/site/support.html (Markdown copies privacy.md /
support.md are generated from them; edit the HTML), styled by docs/site/style.css, entry page docs/site/index.html. What they say, and where it
is true in code: no analytics or accounts (no such SDK in Package.swift); the only network use is the Hugging Face model downloads
(Judge.swift / FactsWriter.swift via swift-huggingface; the one other URLSession call, in a developer-only parity runner behind DevTools.enabled,
is compiled to nothing reachable in store builds); photos read from iCloud by iOS (PhotoLibrary.swift); faces only after opt-in
(FindPicsCore/FaceConsent.swift) and erasable (switch in People).

Two placeholders remain in privacy.html and support.html: **[SUPPORT EMAIL - OWNER]** and **[DATE OF PUBLICATION - OWNER]**
(search for "OWNER"). The biometric wording still needs the legal read already on the list (BIPA / GDPR); the app side (opt-in, on-device only,
one-switch deletion) is built.

**To publish with GitHub Pages (not done; needs the repo owner):**
1. github.com/rezashamji/find_pics -> Settings -> Pages -> Source: "Deploy from a branch" -> Branch `main`, folder `/docs` -> Save.
   (The repo is public, which free Pages requires. docs/.nojekyll is already there so the pages are served as written. The whole docs/ folder
   becomes public, including internal notes such as STATUS.md; it is already public in the repo.)
2. After the merge to main, the pages appear within a minute or two at:
   - Privacy policy URL: `https://rezashamji.github.io/find_pics/site/privacy.html`
   - Support URL: `https://rezashamji.github.io/find_pics/site/support.html`
3. Open both in a browser, then paste them into App Store Connect (App Information -> Privacy Policy URL; version page -> Support URL).

## Support URL
`https://rezashamji.github.io/find_pics/site/support.html` once Pages is on (see above). It needs the support email filled in.

## Device rule (done 12-19)
- Deployment target iOS 17.0 (Package.swift; the built Info.plist says MinimumOSVersion 17.0) and iPhone only (UIDeviceFamily 1).
  UNVERIFIED: the app has only been run on iOS 27 (device and Simulator); nothing was tried on 17-26. Raising the target to the oldest
  iOS you have actually tested is a one-line change (`.iOS("17.0")` in Package.swift) and is the safer choice for a first release.
- UIRequiredDeviceCapabilities: arm64 + metal (FindPicsInfo.plist; confirmed merged into the built Info.plist). The App Store has no key
  for memory, so "iPhone 15 Pro or newer / 8 GB" is stated in the description and enforced in the app: FindPicsCore `DeviceRule` refuses
  below 7 GiB of physical memory (8 GB phones report ~7.4-7.9 GiB, 6 GB phones ~5.5; 8 unit tests on the threshold), shows "This iPhone is not
  supported" before any download or photo read, and stops the background task. Increased-memory-limit entitlement was already present.
  UNVERIFIED: the refusal screen has not been seen on a real 6 GB phone (none available); the threshold values are from published device specs.
- Apple Intelligence-only features are optional, so the minimum is not tied to them.

## Screenshots (done 12-19: docs/site/screenshots/, 1320 x 2868 = 6.9")
Made on the iOS 27 Simulator (iPhone 18 Pro Max, 1320 x 2868 confirmed) with Debug `-demoUI -demoStore`, public-domain/CC0 sample photos
only (credits: docs/site/screenshots/CREDITS.md), no personal photos. I viewed each at full size: no identifiable person in any shot.
1. 1_search_results.png: "food photos" and "cats" albums with the completeness line.
2. 2_more_results.png: dogs / sunsets / cats.
3. 3_face_matching_consent.png: the face-matching question shown before any face is read (real first-launch screen).
4. 4_people_face_switch.png: People with the Face matching switch (real screen).
CAVEAT (disclose if asked): shots 1-2 are laid out by a demo mode; the albums, counts and "at least 92%" lines are sample text in the app's
own wording, not output of a real search (the Simulator cannot run the AI). Replace them with real searches on a device with a library you may show
if you want them to be literal. Apple requires at least 1 and allows up to 10; "Save as album" and download screens are not included.
The store listing's 6.5" slot can reuse these (Apple scales 6.9" down).

## Open-source credits still to add to About (AboutView.swift)
ios/ATTRIBUTIONS.md lists the direct ones. Licences checked 11-22 from the package checkouts:

| Package | Licence |
|---|---|
| mlx-swift, mlx-swift-lm (ml-explore) | MIT |
| swift-transformers, swift-huggingface, swift-jinja (Hugging Face) | Apache-2.0 |
| swift-collections, swift-crypto, swift-asn1, swift-numerics, swift-syntax (Apple) | Apache-2.0 |
| EventSource (Mattt) | MIT |
| yyjson (YaoYuan) | MIT |

swift-syntax only runs at build time (macros) and is not in the shipped binary; listing it is harmless.

## Submission checklist for Reza (only what needs your Apple ID, your money, or a lawyer)
Done in the repo 12-19 and verified where marked: store configuration compiles (Release, generic iOS, FINDPICS_STORE flags, no developer
tools in the binary: `scripts/check_store_bundle.sh` OK); SelfCheck face removed from the bundle; face-matching consent + deletion switch;
8 GB refusal; privacy/support pages; listing text; screenshots; FindPicsCore tests green.

Before you click anything:
- [ ] Move the old test face out of the bundle folder on your Mac: `mkdir -p ~/find_pics/data/private/selfcheck && mv ~/find_pics/ios/FindPicsApp.swiftpm/Sources/SelfCheck/face.png ~/find_pics/data/private/selfcheck/`
      (it is untracked, so merging this branch does not remove it; `scripts/check_store_bundle.sh` fails a store build that still has it).
- [ ] Merge this branch to main and push (the coordinator does this).
- [ ] Put the Core ML models in Sources/Models as in docs/BUILD_ON_MAC.md (a fresh checkout lacks them; the compile check above passed without them, the app will not run without them).
- [ ] Fill the two OWNER placeholders in docs/site/privacy.html and support.html (support email, effective date), commit, push.
- [ ] Legal read of the face-matching wording (BIPA / GDPR) - a lawyer, or accept the risk knowingly. The app asks first, keeps face data on the phone, and deletes it on request.

Apple ID / account clicks:
1. developer.apple.com: confirm the paid Program membership (team YYP85AQ2C5) and that App ID com.rezashamji.findpics has "Increased Memory Limit" enabled.
2. GitHub -> Settings -> Pages -> `main` / `/docs` (steps above); open the two URLs.
3. App Store Connect -> My Apps -> + -> New App: platform iOS, name "find pics", language English (U.S.), bundle ID com.rezashamji.findpics, SKU e.g. findpics-1.
4. App Information: subtitle, category Photo & Video (secondary Productivity), privacy policy URL, age rating questionnaire (all No -> 4+).
5. Pricing and Availability: Free (simplest: no tax or banking forms) or set a price (then Agreements, Tax, Banking).
6. App Privacy: "Data Not Collected" (matches PrivacyInfo.xcprivacy), tracking: No.
7. Version 1.0 page: paste promotional text, description, keywords, What's New, support URL; upload the four screenshots (6.9" slot);
   App Review notes: paste RELEASE.md's review notes plus "Face matching is optional and off until the user turns it on (People > Face matching). The test device needs a photo library of a few hundred photos; first launch downloads ~6 GB of models after asking."; no sign-in needed.
8. Export compliance: already answered in the app (ITSAppUsesNonExemptEncryption = NO).
9. Build and upload: on your Mac, Xcode -> open ios/FindPicsApp.swiftpm -> scheme "find pics", destination "Any iOS Device (arm64)" -> Product -> Archive (a plain Release archive has no FINDPICS_DEV, so developer tools are off; the entitlements file must be applied as in scripts/build_device_entitled.sh) -> Distribute App -> App Store Connect -> Upload.
   Then run `bash scripts/check_store_bundle.sh` on the archive's .app (Show in Finder -> Show Package Contents -> Products/Applications).
   UNVERIFIED: a signed Archive and upload were not run (needs your signing identity); only an unsigned Release compile was.
10. TestFlight: wait for processing, add yourself as an internal tester, install, go through a first launch on your phone (consent screen -> download -> index -> search; People switch off/on).
11. Submit for Review; choose manual or automatic release.
