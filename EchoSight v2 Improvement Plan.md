# EchoSight v2: Improvement Plan

Prepared for Tanmoy Samanta | Based on the current EchoSight README | December 2026

## 1. Goal

Turn EchoSight from a webcam learning project into a unique, usable assistive vision assistant. It should tell a visually impaired person what is around them, where it is and how close it is, in their own language, from a phone browser.

Success means a hiring manager can open a link and try it in 10 seconds, watch a 90-second video, and read a README with real measurements and honest limits.

## 2. Where the project stands today

**Strengths to keep**

- Clean modular structure: camera, detector, depth, fusion, scene, navigation, decision
- Change-based alerts, so the same condition is not repeated
- Speech priority handling: navigation is suppressed while OCR is speaking
- On-demand OCR design, with clear reasoning for why it is not continuous
- An honest Limitations section

**Gaps to close**

| Area | Today | Target |
| --- | --- | --- |
| Interface | Desktop webcam script | Phone-friendly web app, plus the existing desktop mode |
| Voice | pyttsx3 (offline) | Multilingual Indian-language voice, pyttsx3 kept as offline fallback |
| Detection | Pretrained YOLO only | Pretrained plus fine-tuned hazard classes, benchmarked |
| Distance | Box-size heuristic, uncalibrated | Calibrated per class, error measured and reported |
| False detections | Hands and books detected as persons | Filters plus temporal smoothing, false-alarm rate measured |
| Decisions | Hand-written rules | Scored priority engine with cooldowns, unit tested |
| Evidence | Demo video only | Metrics: FPS, latency, accuracy, per-class recall |
| Engineering | No tests or packaging | Tests, config file, Docker, simple CI |
| Positioning | Learning project | Assistive aid with a clear user, problem and honest limits |

## 3. Do you need training?

**For the core upgrade: no. For the standout version: yes, a small amount.**

- **No training needed** for everyday objects such as person, chair, bottle, car, bus, bicycle and dog. Pretrained COCO weights already cover them.
- **Training is worth it** for India-specific hazards COCO does not cover: stairs or steps, potholes, speed breakers, auto-rickshaws, cows, poles. This is also what makes the project unique.

**Fine-tuning plan**

- Data: 1,500 to 3,000 photos you take yourself (different places, lighting and angles), plus public datasets after checking their licenses
- Classes: 8 to 10 hazard classes only. Do not try to detect everything.
- Labeling tools: Roboflow, CVAT or Label Studio
- Split: keep the test set from different locations and times than the training set. If train and test photos come from the same street, the accuracy will look better than it really is.
- Metrics: mAP50, and especially per-class recall for hazards. Missing a staircase is worse than a false alarm.
- Show a before and after table in the README: pretrained vs fine-tuned

Training is the first thing to cut if time runs short. Ship everything else first.

## 4. Model choice

The README says YOLO and your resume says YOLOv8. Ultralytics released YOLO26 in January 2026, with NMS-free inference and a nano model that it says runs up to 43% faster on CPU than YOLO11n. It uses the same interface as earlier releases, so trying it means swapping the weights file.

Plan: benchmark YOLOv8n and YOLO26n on your own machine, using the same videos, and keep the results table. Treat the vendor speed claim as unverified until you measure it. Saying 'I compared both and chose X because of Y' is a strong interview answer.

## 5. How the system should work

**Two modes sharing one core**

- Local mode: the existing main.py with webcam, keyboard SPACE for OCR
- Web mode: phone camera streams to a FastAPI server over WebSocket, audio returns to the phone, OCR runs from an on-screen button

**Pipeline**

1. **Capture:** phone sends small JPEG frames (about 480p, 5 to 10 fps). More frames add delay without helping.
2. **Latest-frame-only queue:** if the server falls behind, drop old frames. For a safety aid a fresh frame matters more than a complete record.
3. **Detection and tracking:** each object gets a stable ID so it is not announced again every frame.
4. **Filtering:** class-specific confidence thresholds, minimum box size and aspect-ratio checks, and a rule that an object must appear in N consecutive frames before it counts. This is the fix for hands and books being detected as persons.
5. **Direction:** left, center and right zones from the box center (your fusion.py logic).
6. **Distance:** box height with known typical object heights, bucketed into very close, near and far. Calibrate with a tape measure at 1, 2, 3 and 4 metres and report the error honestly. A small depth model can be a later upgrade.
7. **Priority engine:** score = hazard weight x closeness x approaching (box growing over frames) x in-path (center zone). Speak only the top item.
8. **Speech rules:** a very close hazard in the center interrupts immediately. Everything else speaks only on change, at most one message every 2 seconds, with a per-object cooldown.
9. **Messages:** templates such as '{object}, {direction}, {distance}'. Short, predictable and easy to translate.
10. **Voice:** Sarvam text-to-speech (model bulbul:v4-flash at the time of writing). Its documentation lists 11 languages including Hindi, Bengali and Tamil, first audio in under 250 ms, a 2,500-character limit on the REST endpoint, and streaming options. Check current pricing and limits before building.
11. **Audio cache:** because messages are templated, pre-generate audio for common phrases in each language. This cuts latency and cost, and keeps alerts working if the API is slow or offline.
12. **Fallback:** if there is no internet, fall back to pyttsx3 in English.
13. **On-demand features:** read text (OCR), describe scene (your scene.py), find my object.

## 6. Efficiency targets

These are targets to measure and report. Your hardware decides the real numbers.

| Metric | Target |
| --- | --- |
| Hazard alert, camera to first audio | under about 1 second |
| Server inference rate | 10+ fps on the demo machine |
| Phone upload | 480p, 5 to 10 fps, small JPEGs |
| Hazard recall on custom classes | Report it; aim as high as possible |
| Stability | 30+ minutes without a crash |
| Repeated announcements | None for the same unchanged object |

**Speed techniques, in order of effort**

1. Smaller input size and the nano model
2. Latest-frame-only queue and frame skipping
3. Export to ONNX or OpenVINO for faster CPU inference
4. FP16 on GPU, or INT8 quantization on CPU (re-check accuracy afterwards)
5. Cached TTS audio

**Measure every stage:** log time for capture and encode, network, inference, logic and TTS separately, and show it on a small metrics page. 'My bottleneck was X, I fixed it, and latency dropped from A to B' is exactly what interviewers want to hear.

## 7. Repository structure

Keep your current modules and grow around them.

```
EchoSight/
├── main.py                 # keep: local desktop mode
├── app/                    # new: web mode
│   ├── server.py           # FastAPI + WebSocket
│   └── config.py           # thresholds, languages, model path
├── audio/
│   ├── speaker.py          # keep: pyttsx3 as fallback
│   ├── sarvam_tts.py       # new
│   ├── messages.py         # templates + translations
│   └── cache/              # pre-generated phrase audio
├── ocr/
│   └── ocr_reader.py       # keep, add preprocessing
├── vision/
│   ├── camera.py
│   ├── detector.py         # model-agnostic loader
│   ├── tracker.py          # new
│   ├── depth.py            # calibrated
│   ├── fusion.py
│   ├── scene.py
│   ├── navigation.py
│   └── decision.py         # becomes the scored priority engine
├── web/                    # new: phone UI
├── training/               # data.yaml, train and eval scripts
├── benchmarks/             # latency and accuracy scripts, results
├── tests/
├── docs/                   # architecture diagram, demo GIF
├── Dockerfile
└── README.md
```

## 8. Roadmap (about 4 weeks)

| Phase | Time | Main work | Done when |
| --- | --- | --- | --- |
| 1. Baseline and cleanup | Week 1 | Measure current behavior, refactor config, add logging, tests, false-detection fixes | Baseline numbers saved, tests pass |
| 2. Web mode and voice | Week 2 | FastAPI + WebSocket, phone camera page, Sarvam TTS, audio cache | Phone demo works in 2 languages |
| 3. Intelligence and training | Week 3 | Tracker, priority engine, calibration, fine-tuning | Before/after accuracy table |
| 4. Polish and present | Week 4 | Metrics page, Docker, deploy, README, video, user tests | Live link and video ready |

### Phase 1: Baseline and cleanup (Week 1)

- Record 5 fixed test videos (hallway, outdoor, crowded, low light, text reading). Use these same videos for every later comparison.
- Measure today's FPS, per-frame latency and number of false detections, and save the numbers. You cannot show improvement without a baseline.
- Move thresholds and settings into a config file.
- Add logging instead of print statements.
- Write unit tests for fusion.py, depth.py and decision.py, since they are pure logic.
- Reduce false person detections: class-specific confidence, minimum box size, aspect-ratio check, N-frame confirmation. Re-measure.

### Phase 2: Web mode and voice (Week 2)

- Build the FastAPI server with a WebSocket endpoint that receives frames and returns alert messages.
- Build the phone page: camera access, large high-contrast buttons, a language selector, an OCR button.
- Add sarvam\_tts.py, messages.py with templates in English, Hindi and Bengali, and the audio cache. Keep pyttsx3 as fallback.
- Test on a real phone over Wi-Fi.

### Phase 3: Intelligence and training (Week 3)

- Add tracker.py and use track IDs for cooldowns and the 'approaching' signal.
- Rewrite decision.py as the scored priority engine and test it.
- Calibrate depth.py per class with the tape-measure experiment. Record the error.
- Collect and label data, fine-tune, evaluate on the held-out test set, and compare with the pretrained model.
- Benchmark YOLOv8n against YOLO26n.

### Phase 4: Polish and present (Week 4)

- Add the metrics page (FPS, per-stage latency, detections per class).
- Write the Dockerfile and deploy, or document the laptop-on-same-Wi-Fi setup.
- Rewrite the README (outline in section 10).
- Run 2 or 3 user tests and record honest feedback.
- Record the demo video and a backup video.

### Optional extras (only after the above)

- Find my object: guide left or right until the object is centered
- Scene description for the 'what is in front of me' command, using a vision-language model
- Opt-in known faces, stored only on the user's device
- Hardware prototype (Raspberry Pi or Jetson), only if the software is already polished

## 9. Evaluation and testing plan

**Fixed test set:** the 5 videos from Phase 1. Run every version on them.

**Metrics to report**

- FPS and end-to-end latency, with a per-stage breakdown
- mAP50 and per-class recall on the held-out hazard test set
- False alarms per minute (before and after the filtering fixes)
- Distance error in metres at 1, 2, 3 and 4 m
- Repeated announcements per minute

**Results table to keep updating**

| Version | FPS | Latency | False alarms/min | Hazard recall | Distance error |
| --- | --- | --- | --- | --- | --- |
| Baseline (current) |  |  |  |  |  |
| + filtering |  |  |  |  |  |
| + tracker and priority engine |  |  |  |  |  |
| + fine-tuned model |  |  |  |  |  |

**User test (2 or 3 people):** give them a task such as walking toward a chair and reading a label. Ask what was confusing, what was too talkative and what they would change. Quote their feedback honestly. If you cannot test with visually impaired users, say it has not been user-tested.

## 10. Documentation and presentation

**README outline**

1. One-line pitch and demo GIF at the top
2. Problem and who it is for
3. Features
4. Architecture diagram
5. Quick start in 3 commands (plus Docker)
6. Results table and metrics
7. Design decisions (why change-based alerts, why latest-frame-only, why cached audio)
8. Limitations and safety note
9. Roadmap and credits

**90-second demo video**

- 0:00 to 0:10, the problem
- 0:10 to 0:50, live demo: obstacle alert, a Hindi or Bengali switch, reading a label
- 0:50 to 1:05, architecture in one diagram
- 1:05 to 1:20, key numbers
- 1:20 to 1:30, live link and your name

Add subtitles. Put a QR code to the live link in the README and on your resume.

**LinkedIn post:** the video, the problem, one surprising thing you learned, and the link.

## 11. Safety, privacy and honesty

- State clearly that it is an assistive aid and not a replacement for a cane, guide or caregiver. Never claim it is safe for navigation.
- Do not store video. Say so in the README.
- Any face recognition must be opt-in and local.
- Keep the Limitations section: low light, motion blur, crowds, distance error, hazards the model has not seen.
- Do not use confidential material from Zeexy or Gaara AI anywhere in this project.
- Be clear about what AI tools helped you write, and be able to explain every line.

## 12. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| Server too slow on CPU | Nano model, smaller input, ONNX or OpenVINO export, more frame skipping |
| Wi-Fi or API fails during a demo | Cached audio, pyttsx3 fallback, local mode, backup video |
| Not enough training data | Fewer classes, more augmentation, or skip fine-tuning and ship the rest |
| Distance estimate is unreliable | Report the error and use coarse buckets (very close, near, far) |
| Time runs out | Priority order: Phase 1, Phase 2, Phase 4, then Phase 3 |

## 13. Interview preparation

Be ready to answer these in your own words:

1. What problem does it solve, and for whom?
2. Draw the pipeline from camera to speech.
3. How do you estimate distance, and how accurate is it? How did you measure that?
4. Why drop old frames instead of queueing them?
5. How did you reduce hands and books being detected as persons?
6. How does the priority engine decide what to say?
7. Why template messages and cached audio instead of calling TTS every time?
8. How did you avoid train and test leakage?
9. What fails most often, and what would you do next?
10. What did you build yourself, and what did tools or libraries do?

## 14. Definition of done

- Baseline numbers and a results table in the README
- Unit tests passing for fusion, depth and the priority engine
- Phone web mode working in at least 2 Indian languages
- Offline fallback working
- Per-stage latency visible on a metrics page
- Hazard model evaluated on a held-out test set (or training clearly marked as future work)
- Fresh clone runs in 3 commands, or with Docker
- README, demo GIF, 90-second video and live link ready
- Limitations and safety note written
- You can explain every module without looking at the code
