# CWS bioacoustics prototype: bats first, then Ghats birds

Software-only, open-source. Everything runs from `cws/` (library) and `app.py` (Streamlit UI).

```
pip install -r requirements.txt
python -m unittest discover -s tests          # 423 tests, ~10 min
streamlit run app.py                          # UI: drop your own .wav / .mp3 / .flac recordings
```

## What each tab does
* **Analyse audio**: pick a downloaded recording or upload one. Shows the "hours reduced" banner, before/after
  spectrograms, audio playback (ultrasound is played 10x slower so you can hear it), bat call features, species matches.
* **Expert queue**: three actions per card. **✓ Accept** (hollow matte-teal pill) verifies the AI's species; **↻ Validate** (hollow slate-blue) verifies the species you picked in the dropdown and logs both the original prediction and your label; **✕ Reject** (hollow terracotta) marks the detection a false-positive acoustic artifact, removes it from the active queue and keeps it out of `verified_dataset.csv`. Each action is written to the SHA-256 audit log (`queue_accept` / `queue_validate` / `queue_reject`), and a session counter shows Accepted vs Rejected. Every click rewrites `data/triage_queue.csv` and `data/verified_dataset.csv`
  immediately, stamped with reviewer + UTC time. Endangered and priority species come first. Undo is available. The three buttons are
  stacked in one same-width column to the right of the species inputs; the whole tab uses the dark graphite card surface.
* **Verified & Reviewed** (between Expert queue and Two-recorder GIS): five live cards (Accepted, Validated, Rejected, Spot-Checked,
  Auto-Verified) and four tables (Accepted, Validated / Relabelled, Rejected, Spot-Checked). Every queue action moves the row to its
  table and the counts follow; undo moves it back to pending. Auto-verified detections list a `spot_check` checkbox: ticking it
  verifies the clip by hand, audits `queue_spot_check` and moves it to the Spot-Checked table (and can be removed again).
* **Two-recorder GIS**: editable table of detections, **geographic range guardrail** (within documented range / out-of-range
  anomaly, per species and recorder), friendly movement badges, Esri World Topo map (zoom capped at 15 so no blank "Map data not
  yet available" tiles) with steel-blue markers in range and signal-orange markers for anomalies.
  **Mask exact GPS coordinates (anti-poaching protection)** lives in the **Settings** tab, which is behind a **step-up phone
  verification**: a Senior Conservation Lead first sees a "LOCKED · Anti-Poaching Masking Active" card with the masked phone on
  file (`+91 ••••• •4821` for `demo.lead@cwsindia.org`) and a button that sends a 6-digit code (`secrets.randbelow`). Offline demo:
  the SMS is simulated by an on-screen banner. The code lasts 5 minutes, is stored only as an HMAC, and is never written to the audit log;
  3 wrong codes lock verification for 60 s (`SETTINGS_STEP_UP_LOCKOUT`). A correct code logs `SETTINGS_STEP_UP_UNLOCKED` and reveals the
  toggle; **Re-Lock Settings** (or signing out) locks it again and switches masking back ON. Numbers on file: the demo lead is built in; add
  others in `config/phones.json` (`{"name@cwsindia.org": "+91 ..."}`); an account with no number can never unlock Settings. While masking is ON the tab shows only the read-only table rounded to 0.1 degree (~11 km), the
  editable exact-coordinate table is not rendered at all and the map is replaced by a notice; speed and distance are still computed
  from the exact values. Range-guardrail cards alternate steel blue / amber-orange.
* **Polish**: the 6-digit code boxes (gate login and Settings step-up) are password-type so digits show as dots, in an amber-ochre
  frame on graphite. While **Run pipeline** runs, a shimmering skeleton (4 KPI boxes, spectrogram card,
  detection cards) shows in place of the results, and Streamlit's rerun dimming is switched off so the page stays sharp.
* **Demo flow**: the login gate opens straight on the form (no banner or helper lines) and the sidebar has no title. The bird classifier
  now loads in a background thread started when the gate first renders, so signing in never waits for it: the dashboard appears at once
  with a "loading" note, which turns into the usual BirdNET / fallback badge by itself, and **Run pipeline** waits for it only if it is
  still loading. The UI uses an *Enterprise Matte* palette: page `#0E1116`, cards `#151921`, elevated inputs `#1B202A`, 8 % white hairline borders and **no
  glow box-shadows anywhere**; every hover is a border-brightness shift plus `translateY(-1px)` over 0.16 s. The queue buttons are hollow
  matte pills (teal / slate blue / terracotta), `Undo` is a neutral slate pill, each Verified & Reviewed table sits in a hairline card in its
  status colour with a tinted header band and a CSS status pill, and primary actions are matte amber-ochre `#B4691E`. The teal sits outside
  the green hue band, so the old green exception is gone.
* **Field Logbook Light** uses its own light tokens (`#F8FAFC` page, `#FFFFFF` cards, `#F1F5F9` headers, `#0F172A` text, `#475569` muted, `#CBD5E1` borders):
  white action/filter pills with matte-accent text, `#0F172A` metric numbers, a white OTP box with an ochre border, and light Verified & Reviewed cards and audit table with
  darker-text matte pills (every text/background pair is contrast-tested to WCAG AA in `tests/test_light_mode.py`). The dark modes are unchanged. Figures are encoded by
  `viz.fig_png()` and shown with `st.image(..., width="stretch")`, so no `st.pyplot` savefig-kwarg or `use_container_width` deprecation banners appear.
* **Speed.** `Run pipeline` memoises the expensive part (noise gate + bat DSP or BirdNET inference) in `cws/pipeline.py`, keyed on the audio's SHA-256,
  sample rate, time-expansion, mode, confidence, window overlaps, location/date, gate switch, species-list filter and classifier instance, so the same file with
  the same settings returns the exact stored detections at once while any other file or setting runs full live inference (`pipeline.cache_info()`,
  `pipeline.clear_cache()`, `CWS_RESULT_CACHE=0` to disable). Queue logging, triage and clip saving still happen on every run. One BirdNET `Analyzer` per process
  (`bird.shared_analyzer`). Figures render at 120 dpi and are closed after drawing. BirdNET input is resampled with `soxr_hq` when `soxr` is installed (`CWS_BIRDNET_RESAMPLE=off` disables).
* **Security & Audit** shows the chain as a custom matte HTML table (IST timestamps, category pills from the real event type, every cell escaped) with a horizontal category filter above it (All Events, Intrusion & Lockouts, Authentication & Settings, Triage Decisions; `security.AUDIT_FILTERS`). It only filters the view: the chain badge always verifies the whole log, and a caption shows "Showing X of Y verified SHA-256 chain entries".
  **Quick Demo Unlock (Senior Conservation Lead)** in Settings skips the SMS step for a live demo: only while `CWS_DEMO_MODE` is on, only
  for the lead role, audited as `settings_demo_unlock`.
* **KPI bar** (above the tabs, live, persisted in `data/run_log.csv`): Raw Audio Scanned, Noise & Rain Stripped (% Saved),
  Auto-Verified, IUCN Priority Queue Pending. Re-analysing a file replaces its row rather than double counting.
* **Display Mode** (sidebar): *Task-Adaptive (default)* gives each tab its own palette (Analyse = charcoal/ochre workbench,
  Expert queue = light stone-paper logbook with terracotta, GIS = graphite telemetry with signal orange/steel blue);
  *Field Station Dark* and *Field Logbook Light* force one palette everywhere. No green and no purple anywhere (a test audits
  every colour). Base theme is in `.streamlit/config.toml`; run `streamlit run app.py` from the project folder. Palettes live in `cws/theme.py`.

## Security and access control (`cws/security.py`, standard library only)
* **Access gate** before the workspace: only `@cwsindia.org` / `@wildlife-partner.org` addresses (exact domain match), a role,
  then a 6-digit one-time code (RFC 6238 TOTP, replay-protected) **or** a device passkey (HMAC-SHA256 challenge-response bound to
  the browser session, single-use, 60 s). Three failures lock the account and the session for 60 s. Blocked attempts are audited.
* **Roles:** Field Technician (analyse audio), Taxonomist / Reviewer (verify, relabel, export CSV), Senior Conservation Lead
  (everything, plus unmask GPS and the audit tab). GPS masking is ON by default and locked ON for the first two roles; they never
  see the coordinate editor. A lead's unmask and re-mask are audited. Buttons are disabled *and* re-checked server-side.
* **Input filter** on uploaded file names (also a strict allow-list), reviewer name, custom species label, recorder IDs and species
  in the table: SQL injection, path traversal, XSS, command injection, null bytes, length. Blocks are logged by hash, never by content.
* **Coordinates** are held as ciphertext in the session (HMAC-SHA256 stream cipher + integrity tag, key derived from the session secret).
* **Audit log** `data/security_audit_log.jsonl`: SHA-256 hash chain; the *Security & Audit* tab verifies it and offers `security_audit_log.json`.
* Quick Demo Login (one click, Lead) and the on-screen demo code exist only while `CWS_DEMO_MODE` is not `0`.

**What this is not.** The e-mail check cannot prove mailbox ownership. In demo mode anyone can pick any role and the code is shown on
screen. The passkey is a shared-secret simulation held in server memory, not hardware-backed WebAuthn. The cipher is a home-made
construction nobody has audited: use AES-GCM (`cryptography`) for real use. The audit log is tamper-*evident*: someone who can rewrite
the whole file can recompute the chain, so keep the head hash elsewhere. The input filter is a pattern list, not a substitute for
safe coding. Streamlit's own table widget keeps the leads' edits in server memory in plain form. For real deployment: set
`CWS_DEMO_MODE=0`, `CWS_AUTH_KEY`, a `config/roles.json` ({"email": "role"}), serve over HTTPS behind your identity provider.

## Accuracy upgrades (`cws/accuracy.py`, `cws/bat.py`, `cws/bird.py`, `cws/pipeline.py`, `cws/synth.py`)
* **BirdNET inference:** see *BirdNET conditioning* below.
* **Overlapping windows:** detection runs on 5 s windows with 50% overlap over audio the gate kept. Duplicate detections of one event are
  removed by non-maximum suppression, keeping the window with the highest integrated SNR (bats: per pulse; birds: per species). The noise
  gate's own non-overlapping accounting (the KPI numbers) is unchanged.
* **Bat morphology:** per pulse Fpeak, Fstart, Fend, sweep bandwidth (Fstart - Fend), sweep rate (kHz/ms), CF-tail energy ratio and integrated SNR;
  per train IPI consistency. Species score = peak-frequency fit x morphology fit (`MORPH_PRIORS`), confidence discounts short or erratic trains.
  **The morphology ranges are qualitative and unverified** (as is `data/bat_reference.csv`); they need calibrating on labelled recordings.
* **Realistic synthetic test audio** (`tests/generate_samples.py`, used by the tests and the benchmark only, not reachable from the app): *Rhinolophus rouxii* CF-FM, *Pipistrellus
  ceylonicus* FM-QCF, *Scotophilus heathii*, a *Montecincla cachinnans* duet and *Ficedula nigrorufa* phrases, with harmonics, natural contours and
  interval jitter. They are stylised renditions, not recordings. The bird file is named by a small template matcher built from the same generator
  and applied **only** to that file name; any other file still gets BirdNET, the Xeno-canto matcher or "Unidentified bird".

**What this does not prove.** All tests and demos use synthetic audio made by the same code that defines the priors, so they show the logic is
consistent, not that species are identified correctly in the field. The SNR fusion constants and the calibration (tolerance 5%, squared share)
were set by hand. Real accuracy needs labelled Indian recordings and more real audio than the two North American clips described under *BirdNET conditioning*.

## Autonomous mode (`cws/autonomous.py`): zero-human pipeline
`Analyse audio` opens with the **Autonomous Mode (Zero-Human Pipeline)** switch (default ON). **Start Autonomous Watchdog (Process All Field
Recordings)** ingests the files staged in this session, denoises, classifies (BirdNET for birds, DSP for bats),
runs four automated layers, publishes survivors to the **Verified Conservation Dataset** (`verified_dataset.csv`, action `auto`), moves the
rest to **Auto-Quarantined Noise** (`auto_quarantine.csv`, with the failed layers and reasons), writes `autonomous_published.csv`
(station coordinates always rounded to 0.1 degree) and appends `auto_watchdog_start / auto_publish / auto_quarantine / auto_watchdog_done`
to the SHA-256 audit chain (the CSV's own SHA-256 is in the `auto_publish` entry). No Accept / Validate / Reject click exists in this path;
the Expert queue stays available as *Optional Post-Hoc Audit Overrides*.

The four layers (thresholds at the top of `cws/autonomous.py`): **L1** band SNR >= 10 dB and >= 40% of the detection inside audio the rain/wind gate
kept; **L2** birds: raw peak confidence >= 0.55 across >= 2 overlapping windows, or a single-window peak >= 0.80; (Ghats-list species: see the lower rule below); bats: >= 5 pulses, >= 75% of pulses vote for
the same species, median call inside that species' CF/FM band and confidence >= 0.80; threatened / priority species need >= 0.90 and >= 3 windows;
**L3** the species must be on the Ghats allowlist and inside its range corridor if it has one; **L4** station metadata must be physically
consistent (one position per recorder, coordinates in India, readable time) and same-species detections at different recorders go through
the flight-speed rule (`gis.find_movement_pairs`).

**What the three badges mean (they are computed, not typed in).**
* *Published Dataset Precision* is measured only against recordings whose contents are known (the synthetic `ghats_*` samples,
  `REFERENCE_TRUTH`). It shows the real figure and the real false-positive count with its n. On unlabelled recordings it says
  "not measurable" and reports gate passes: precision cannot be measured without ground truth.
* *Reference Benchmark Accuracy* runs 15 clean synthetic Western Ghats reference calls (3 bats x 3 seeds, 2 birds x 3 seeds, unseen seeds)
  plus 4 noise-only negative controls through the same pipeline and gates. These are stylised renditions and the thresholds were set with
  the synthetic samples in view, so it is a regression check, NOT an out-of-sample accuracy for real animals. Real BirdNET accuracy on real
  recordings must be measured with labelled field data (no labelled Ghats recordings were available when this was built).
* *Human Interventions Required* is the number of detections this run left waiting for a person (0 by construction).
* Layer 4 cannot reject a real animal for "moving too fast": two stations hearing one species is two animals (reported as such). It rejects
  impossible metadata.

### Automatic domain router (`cws/router.py`) and the dropzone
No mode selection in Autonomous Mode: every file is tagged from its own audio. Effective sample rate < 96 kHz -> **Bird (Avian)** (BirdNET).
>= 96 kHz -> **Bat (Ultrasonic)** when the bat pulse detector finds >= 5 pulses (or > 50% of the energy above 10 kHz sits above 18 kHz), and
**Dual Avian + Ultrasonic** (both engines) when tonal events in 1-12 kHz are also present. Evidence is sampled from at most ~30 s of each file.
Each processed file row, the `Verified Conservation Dataset` table (column *Domain*), `auto_domains.csv` and the published CSV show the
`Auto-Detected Domain: ...` badge. Limits: a time-expanded file whose factor is not set looks like a low-rate file and is tagged Bird; an audible
bat recorded at 48 kHz is also tagged Bird; a high-rate file with no clear events is tagged by its rate (Bat).
The multi-file uploader saves each new file (name through the WAF, base name only, .wav/.mp3/.flac only,
no overwrite of different content) into `data/raw` and processes it at once with no button press. .mp3 needs `pip install soundfile`.

### Watchdog reliability notes
* **BirdNET / TFLite:** every inference runs under one process-wide lock; on `There is at least 1 reference to internal data in the interpreter` the
  cached `Analyzer` is rebuilt once and the file retried; any other error, or a second failure, is reported for that file only.
* **data/raw isolation:** *Start* processes only the files staged through the dropzone in this session. Older files in
  `data/raw` are processed only after *Scan entire data/raw folder*. *Clear staged raw files* deletes only this session's staged files.
* **L3 geofence (strict):** only birds on the Ghats allowlist in `config/regional_birds.json` can pass, whatever the confidence; everything else gets
  `L3: Rejected — species outside Western & Eastern Ghats of India`. If a recording's strongest match (raw BirdNET score) is a foreign bird that outscores every
  Ghats candidate, no bird from that recording is published. Nothing is ever re-labelled as a Ghats species. The list (433 species) comes from BirdNET's
  eBird-based occurrence model at 24 Ghats sites plus hand curation, and has NOT been checked by an ornithologist: a real Ghats bird missing from it is
  rejected and can take its recording with it. Negative controls with Nilgiri settings (real V2.4 model, recordings from North and South America, Africa and
  Europe, 52 whole files and 10 s cuts): 0 published. Cosmopolitan species (House Sparrow, Barn Swallow...) are Ghats birds too, so a foreign
  recording of one of them cannot be told apart by name.
* **Speed:** BirdNET input is resampled with `soxr_hq` by default when `soxr` is installed (`CWS_BIRDNET_RESAMPLE=off` disables); results are cached by the
  audio SHA-256 plus confidence and every other setting (`pipeline._analyse_cached`); one progress step per file.

### BirdNET conditioning (`cws/bird.py`, `cws/accuracy.py`)
* **Install:** `pip install birdnetlib librosa resampy audioread soxr soundfile tensorflow`, plus `audioop-lts` on Python 3.13 or newer.
* **Place, all seasons:** every call passes lat and lon (sidebar, *BirdNET region*; default 11.403, 76.695) with `week_48=-1`, so migrants of any season stay in
  (276 species for the Nilgiris instead of 183 for mid March). A date in the file name is written to the results; files without one get the
  sidebar date and `date_source = assumed`.
* **Endemics rescue:** even year-round, BirdNET's list for the Nilgiris omits *Ficedula nigrorufa*, *Eumyias albicaudatus*, *Sholicola major* and *S. albiventris*, so a
  species is kept if BirdNET predicts it OR it is in `config/regional_birds.json`. V2.4 has no label at all for *Montecincla cachinnans*, *M. jerdoni*,
  *M. meridionalis* or *Columba elphinstonii*: BirdNET can never name those four.
* **Windows:** 3 s chunks every 0.5 s, floor 0.10, over whole gate-kept stretches. One short sound already falls in about 6 chunks, so "2 windows" is no longer
  independent confirmation; the peak score does the work.
* **Level:** RMS-normalised to -20 dBFS with a 0.95 peak limit. This makes faint clips louder; it does not change their signal-to-noise ratio.
* **Band-pass 350 Hz - 11 kHz:** a sidebar switch, OFF by default. Real V2.4 model, 12 short clips (7-15 s) cut from two North American recordings, off / on:
  clips with a plausible bird 10 / 7, detections of species that do not occur there 2 / 6. Taking the better of both passes gave 10 and 7. With Nilgiri settings
  the filter also produced a false *Phylloscopus magnirostris* (0.58). Compare on your own clips with `python scripts/check_birdnet_real.py FILE`.

### Batch runs, stored benchmark and Audio Vault
* **Uploads:** every dropped file goes on a pending list that is emptied only when a batch has finished, so a Streamlit restart (another upload
  arriving, any click) never loses a file. *Processed recordings* lists every file of the session with the species or the reason nothing was published.
* **Benchmark:** the badge shows a stored result (`config/benchmark_result.json`) with its date. It is tied to a fingerprint of the code and config: if those
  change, the badge turns amber and asks for *Re-run Benchmark*. After editing the pipeline run `python scripts/run_benchmark.py`.
* **Ghats species rule (L2):** target species (`l2_target` in `config/regional_birds.json`) that are not CR / EN / priority also pass with SNR >= 15 dB and a peak confidence >= 0.30 (the SNR-adjusted
  figure the tables show; at 40+ dB it equals a raw BirdNET score of about 0.16), or two windows with a raw score >= 0.25. Such rows carry `l2_rule = ghats` in the CSV. This is weaker evidence: with these thresholds applied to ALL species, two real North American
  clips gave 4 of 20 and 8 of 16 passes for species that do not occur there (1 of 14 and 3 of 9 under the standard rule). Limiting it to Ghats
  species removes foreign birds, not confusion between two Ghats species. Listen before citing. Pure noise measures 12-14 dB on this SNR scale.
* **Protected Audio Vault (`cws/vault.py`, `data/vault/`):** originals are kept byte for byte with SHA-256 and metadata (no coordinates). Settings shows, plays and
  downloads them only for a Senior Conservation Lead after the step-up code; each open, download and checksum failure is in the audit chain.
  **Limits:** the lock is enforced by the app. Files on disk are not encrypted; working copies stay in `data/raw` (playable by analysts under *Downloaded
  recordings*) and short clips in `data/clips` (Expert queue). The SMS is a demo: the code is shown on screen until a real gateway is connected.

### Results tables
*Verified Conservation Dataset* and *Auto-Quarantined Noise* are sorted by confidence; the best row of each recording is tinted and marked *Top Match* (in
quarantine: the strongest rejected candidate, still unconfirmed). Analysing a file again replaces its earlier automatic rows; human decisions are kept.

## Pipeline
`audio -> noise gate -> engine -> triage -> saved clips -> queue`
* Gate: per-bin SNR vs. each bin's own noise floor + tonality + breadth (rejects rain-drop clicks), 5 s windows.
* **Bat engine**: pulse detection; FMAXE, start/end freq, bandwidth, duration, IPI, CF/QCF/FM; heuristic species match.
* **Bird engine** (`cws/bird.py`), tried in order, never fails and never returns "no classifier":
  1. BirdNET via `birdnetlib` (best accuracy, local install with internet)
  2. offline scikit-learn baseline (`scripts/train_bird_baseline.py`)
  3. **spectral template matcher** (pitch, centroid, bandwidth, 13 MFCCs over the call frames). Its reference profiles are built
     automatically from the Xeno-canto audio in `data/raw` (via `data/dataset_manifest.csv`) and cached in `models/bird_profiles.json`.
     Coarse: 17 numbers cannot separate similar species; confirm with an expert.
  4. features only: with no reference audio at all, every call is still detected and measured and queued as **"Unidentified bird"**
     for an expert to label. The app never invents a species name it cannot support.
* Triage: >0.85 auto-verified, 0.40-0.85 expert, <0.40 background, **except**: CR/EN and `priority_review` species are never
  auto-verified; threatened species get a lower review threshold; clear pulse trains with an unsure species go to an expert
  instead of being discarded; a random 5% of auto-verified items are flagged for spot-check.

## Scripts
| Script | Purpose |
|---|---|
| `scripts/fetch_xenocanto.py` | Step 1: Xeno-canto **API v3** downloader + licence manifest (needs your API key) |
| `scripts/train_bird_baseline.py` | train the offline bird baseline from `data/dataset_manifest.csv` |

## Test audio
The app works on real recordings only and contains no audio generator. The test suite and the reference benchmark still use synthetic calls
(`cws/synth.py`, `tests/generate_samples.py`) because their contents are known exactly; that is why the benchmark badge says "synthetic references".

## What is and is not verified
Tested (423 tests): gate, bat features, triage rules, queue store (both CSVs), GIS maths, Xeno-canto fetcher (against a local
mock server), baseline classifier (synthetic species), BirdNET *adapter* (against a stand-in module), samples, pipeline, and
`app.py` driven by a stand-in `streamlit` (wiring and callbacks, not appearance).

**Not verified, because it needs internet or a real browser:**
1. `streamlit run app.py` visually: layout, widget behaviour on your Streamlit version.
2. BirdNET accuracy on Indian recordings (the real model was only run on two North American clips and synthetic noise).
3. The Xeno-canto fetcher against the live v3 API, and MP3 decoding of its downloads.
4. Map tiles loading (Esri World Topo) in your browser; Esri's public tile service is fine for demos, check its terms for production.
   The map page itself was not rendered here (its Leaflet CDN is blocked in my sandbox). The theme CSS was checked in
   Chromium against Streamlit 1.69 only; it relies on `:has()` (Chrome 105+, Firefox 121+, Safari 15.4+) and Streamlit's internal
   `data-testid` names, which can change between versions. Tables use an invert filter in light areas; matplotlib figures stay dark.
5. **Anything on real recordings.** All audio so far is synthetic.

## Range guardrail: what it is and is not
It compares the recorder's GPS point with the region(s) listed for the species in `config/species_config.json`
(Western Ghats / Eastern Ghats / Pan-India), using coarse ridge-line corridors in `config/regions.json` (60 km buffer).
It is **not** an IUCN range-polygon check, and most species' `region_verified` flags are still false. "Pan-India" is a
rectangle around India (does not exclude Nepal, Bangladesh, northern Sri Lanka). Edit `regions.json`, or replace it with real
CWS / IUCN polygons, before trusting edge cases. Out-of-range detections are never auto-verified; they go to an expert.
With a location supplied, it also applies to bats. Check "Recording location" in the Analyse tab.

## Known limitations
* `data/bat_reference.csv` call-frequency ranges are approximate/unverified. IUCN status is verified for 14 of 22 species
  (`iucn_verified` in `config/species_config.json`); the rest are placeholders.
* Species confidence is a heuristic, not a calibrated probability; thresholds need calibrating on labelled data.
* Calls above ~91 kHz need >=250 kHz sampling to be seen at all (e.g. *Hipposideros pomona*, ~120 kHz, needs 384 kHz audio).
* Weak, very short (~2 ms) FM calls can drop out of the gate; ultra-broadband sweeps are treated as clicks.
* The offline baseline is a weak, clip-level model. A real CNN needs labelled field data and a GPU.
* Not built yet: Silero-VAD speech removal, a FastAPI service, real range polygons.
* GIS speed is a lower bound: it can exclude a single animal, never confirm one.
Submitted by Team Cynera — CWS BioAcoustic Guard Prototype
