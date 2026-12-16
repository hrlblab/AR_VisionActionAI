# AR_VisionActionAI

AR_VisionActionAI is a standalone Unity webcam frontend and local Python backend for step-by-step LEGO
assembly and removal guidance. This is a research prototype snapshot, not a claim
of reliable physical assembly verification or production-ready AR registration.

## Demo

**Full demonstration video (3 min 27 sec)**

https://github.com/user-attachments/assets/c5f4483c-4e08-4341-b620-eadd62985e10

**Animated preview: Unity webcam interaction**

[![AR_VisionActionAI webcam demo with detection overlays and protocol status](media/demo-preview.gif)](https://github.com/user-attachments/assets/c5f4483c-4e08-4341-b620-eadd62985e10)

[Compact MP4, 8.1 MB](media/AR_VisionActionAI-demo.mp4) | [Original MP4, 61.5 MB](media/ARProject.mp4) | [View the GIF](media/demo-preview.gif)

The compact MP4 preserves the full recording and audio at 800 x 600, 15 fps.
Use the original video for the clearest interface text.

The looping preview is a silent, 14-second excerpt from **01:12-01:26** of the
supplied video, cropped to the Unity Game view at the original playback speed.
It shows observed detections and protocol-status updates, including withheld
guidance; detection outlines alone are not verified placement indicators.
The recording predates the AR_VisionActionAI display-name update.

The standalone GitHub attachment URL above renders as an inline video player
on GitHub. If another Markdown viewer shows only a link, click it or use the
local MP4 links above. The GIF remains a portable animated preview. The video
was uploaded as a GitHub attachment; updating this local README does not commit
or push any repository changes.

## Screenshots

These are cropped frames from the supplied recording, not generated mockups.
The original overlays, uncertainty messages and older interface branding are
preserved. Click an image to inspect it at full size.

### Camera Perception

[![Unity webcam view with SAM object outlines and the current protocol](media/demo-detection.jpg)](media/demo-detection.jpg)

**01:12.** The camera view, SAM instance outlines and protocol panel are visible
together. Cyan outlines are detection diagnostics; this frame explicitly reports
no admitted task target.

### Assembly Protocol

[![Assembly mode with the current structure and a three-step protocol](media/demo-assembly.jpg)](media/demo-assembly.jpg)

**01:48.** Assembly mode shows the observed structure next to the step list.
The receiving-plane check is unresolved in this frame, so installation guidance
is withheld rather than drawing an unsupported destination.

### Reverse Removal Protocol

[![Removal mode with the reversed step list and visibility feedback](media/demo-interaction.jpg)](media/demo-interaction.jpg)

**02:30.** Removal mode displays the reversed protocol and asks for a clearer
view of the task pieces. The screenshot illustrates the interface and visibility
feedback, not verified completion or a successful removal highlight.

## Included

- The current `LegoOnlineCamera` interface, camera capture, native UI indicators,
  protocol switching, and local microphone controls.
- A SAM 3 segmentation worker and FastAPI camera service.
- Image-space receiving-surface localization using stud grids, receiver identity,
  installed-prefix constraints, and whole-protocol rotation equivalence.
- A reviewed three-step demonstration recipe with assembly and reverse-removal
  modes, reference images, masks, and hash-bound surface evidence.
- Focused backend regression tests and Unity contract validation.
- `media/ARProject.mp4`, copied from the user-provided presentation video. The
  video is documentation only; the online service does not read it as input.
- A compact full-length MP4, GIF preview, poster and three screenshots derived
  from that video for the README.

Historical experiment galleries, generated replay videos, integration/export
scripts, diagnostic captures, logs, model checkpoints, local environments, and
credentials are intentionally not included. Reference images and compact review
records under `server/protocols/` are required runtime assets, not test outputs.

## Layout

```text
Assets/ARPlayground/
  Scenes/LegoOnlineCamera.unity    Webcam scene
  Scripts/Client/                 UI, session binding, voice command routing
  Scripts/Perception/             Webcam/AR frame sampling and microphone input
  Scripts/Indicators/             Polygons, contact rings, labels, TTL checks
  Editor/                        Scene menu and contract checks
Packages/                        Unity package manifest and lock
ProjectSettings/                 Unity project settings; camera-only build list
server/
  lego_camera_server.py           Protocol registry and API mounts (port 8013)
  lego_live_server.py             Sessions, frame admission, state gates, tracking
  sam3_worker.py                  Local GPU segmentation (port 8012)
  agent/                         Recipe, rotation and guidance logic
  perception/                    Matching, stud geometry and receiving planes
  protocols/lego-demo/            Frozen reviewed demonstration resources
  tests/                         Portable regression tests
  run_lego_camera.ps1             Starts and owns both local worker processes
media/ARProject.mp4               Supplied demonstration video
media/AR_VisionActionAI-demo.mp4   Compact full-length video with audio
media/demo-preview.gif            14-second looping webcam excerpt
media/demo-poster.jpg             Video poster frame
media/demo-*.jpg                  Recorded interface screenshots
```

## Runtime Flow

```mermaid
flowchart TD
    Camera[Unity webcam] --> Frame[JPEG + frame ID + image hash]
    Frame --> API[FastAPI session]
    API --> SAM[SAM 3 instance masks]
    SAM --> Geometry[Role matching + visual stage + receiving plane]
    Recipe[Reviewed recipe + references + rotation plan] --> Geometry
    Geometry --> Gate[Rotation checks + repeated-observation gate]
    Gate -->|Admitted| Cue[Removal highlight or installation footprint]
    Gate -->|Uncertain or occluded| Hold[Withhold cue + visibility feedback]
    Cue --> Binding[Validate session + protocol + image hash + TTL]
    Binding -->|Fresh and bound| UI[Unity indicator on the analyzed frame]
    Binding -->|Expired or mismatched| Hold
```

Plain-text flow for viewers without Mermaid support:

```text
Unity webcam -> oriented JPEG + frame ID + image hash
  -> FastAPI session -> SAM 3 masks -> role/identity association
  -> visual protocol stage + independently observed receiving plane
  -> rotation-equivalence checks + repeated-observation step gate
  -> removal highlight OR installation footprint/contact rings
  -> Unity validates session, protocol, image hash and TTL -> draws indicator
```

Installation guidance uses the current receiver's measured stud topology. The
target footprint includes the next part's extent, including overhang when the
recipe specifies it. Upper receiving planes are fitted independently, not
projected from the base plane. Removal guidance highlights the proposed next part.
Ambiguous, occluded, inconsistent, or expired observations must withhold cues.

The large analysis view displays the exact frame associated with the indicator;
the separate live view shows the latest camera image. This avoids drawing a late
response on an unrelated frame. Cyan SAM outlines alone are detection diagnostics,
not installation or removal guidance.

## Requirements

- Windows and Unity **6000.4.6f1** (the version recorded in `ProjectVersion.txt`).
- Python **3.11**; the development environment used 3.11.7.
- An NVIDIA CUDA GPU for the SAM worker. Development used an RTX 4080 SUPER with
  16 GB VRAM; latency and available memory vary with other GPU applications.
- Approved access to the `facebook/sam3` model and its Transformers checkpoint.
- A webcam; a microphone is optional. No headset is required for this scene.

No weights or access tokens are bundled. Follow each model/package's own license
and access terms. AR Foundation packages and the frame-sampler integration point
are retained, but this snapshot has not been validated as a headset deployment.

## Backend Setup

Run these commands in PowerShell from this repository's root:

```powershell
cd server
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

py -3.11 -m venv .venv-sam3
.\.venv-sam3\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-sam3\Scripts\python.exe -m pip install -r requirements-sam3.txt
```

After obtaining model access, authenticate locally and download the Transformers
checkpoint. Do not put credentials in source files:

```powershell
.\.venv-sam3\Scripts\hf.exe auth login
.\.venv-sam3\Scripts\hf.exe download facebook/sam3 --local-dir local_data/models/sam3
```

The worker expects `config.json`, processor configuration, and model weights in
`server/local_data/models/sam3`. It uses local files only and does not silently
substitute another model. Downloads can be large. `setup_sam3.ps1` is an
alternative installer for users who already have `uv` installed.

Optional speech setup, using a small CPU model to leave GPU memory for SAM:

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"
```

The setup command downloads the ASR model once. Runtime ASR uses
`local_files_only=True`. Change `ASR_MODEL`, `ASR_DEVICE`, and `ASR_LANGUAGE` in
the untracked `.env` if needed. GPU ASR also requires compatible cuBLAS/cuDNN
libraries. Speech is optional; buttons and typed commands work without it.

## Start and Test

1. From `server/`, run `powershell -ExecutionPolicy Bypass -File .\run_lego_camera.ps1`.
2. Wait for `http://127.0.0.1:8013/health` to report `status: ready`. Model loading
   can take time; `loading` or HTTP 503 is not an active guidance session.
3. Add this repository root as a project in Unity Hub, using Unity 6000.4.6f1.
4. Open `Assets/ARPlayground/Scenes/LegoOnlineCamera.unity`, or choose
   **AR_VisionActionAI > Online Camera > Open Camera Scene**. Press Play.
5. Press **Connect**, choose **Assembly** or **Removal**, and press
   **Start guidance**. Allow camera access and select the correct webcam.
6. Assembly starts from the separated parts with all pieces visible. Removal
   starts from the assembled reference. Keep receiving surfaces and studs visible.

Use **Next protocol** to switch the registered assembly/removal pair. Typed or
finalized voice commands include `start guidance`, `stop guidance`,
`switch protocol`, `assembly mode`, `removal mode`, `next step`,
`hide indicators`, and `show indicators`. Enable **Live mic** for speech.
`next step` asks for guidance; it does not force completion or bypass perception.

Stop the launcher with Ctrl+C. It stops only its own two worker processes.
Logs are written under `server/local_data/unity_camera_runs/`, which is ignored by
Git. Ports 8012 and 8013 must be free; stop an older launcher before starting a new
one. The services bind to loopback only and are not hardened for public exposure.

## Protocols and Extension Points

`server/lego_camera_protocols.json` uses relative resource paths. The two entries
share the same reviewed recipe and specify different operation modes. A protocol
manifest binds the recipe, reference images/masks, rotation plan and surface
reviews by SHA-256. Do not hand-edit a reference asset without regenerating the
related checksums and revalidating its evidence.

For another structure, supply a new recipe, identities, geometry, receiving-plane
evidence and reviewed manifest. The solver does not use frame numbers or a
per-video timing schedule to drive live progression. However, this package is
**not an automatic arbitrary-video-to-protocol authoring system**. The bundled
geometry was reviewed from a demonstration; human and assistant reviews are
explicitly distinguished in its evidence records. Runtime does not require a VLM.

The first target has user-reviewed evidence; later receiving surfaces have
assistant-reviewed evidence. Historical rejected model selection is retained as
provenance, not presented as model approval. Redundant unselected candidate records
and source-machine paths were removed for this release, and integrity hashes were
regenerated. Geometry and teaching images/masks were not changed.

For future AR work, replace/adapt the frame source and add camera calibration,
depth, world poses and anchoring. The existing indicator contract is image-space;
a 2D footprint is not a metric 3D hologram or evidence of mechanical engagement.

## Validation

```powershell
cd server
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

These tests use synthetic observations, mocked segmentation/API responses and
bundled protocol resources; they do not need SAM weights or a webcam. In Unity,
**AR_VisionActionAI > Online Camera > Validate Contracts** checks camera transforms and
response binding. **Test Live Camera Chain** starts a bounded metadata check and
leaves guidance running under user control afterward.

### Snapshot Verification (2026-12-08)

- Runtime and Editor C# scripts compiled against the installed Unity 6000.4.6f1
  assemblies. A fresh Unity import/player build and new live-camera acceptance
  session were not performed for this export.
- Production app construction, both protocol catalog entries and the speech
  status endpoint passed in-process API smoke checks.
- Both protocol modes loaded after relocation to a temporary directory. Teaching
  images/masks, recipe geometry and installation surfaces match the working copy.
- The copied MP4's SHA-256 matches the supplied original.
- Backend regression suite: **135 tests, 133 passed, 2 failed**. Both failures also
  reproduce in the original working project and were not hidden or skipped:
  `test_each_height_uses_its_current_rims_not_base_transform` and
  `test_occlusion_never_creates_orientation_evidence` in
  `tests/test_multiplane_contacts.py`. Current partial-rim matching retains extra
  offset hypotheses, causing `plane_inequivalent_poses` in these fixtures. This
  remains a known localization issue; packaging did not change the solver.
- Dependencies were taken from the existing local environments. A clean network
  install and model download were not repeated. Current FastAPI TestClient emits
  an upstream HTTPX deprecation warning; the API tests still execute.

## Limitations

- Visual stage estimates and contact proposals do not verify hidden joints,
  exact physical engagement, collision-free motion or completed assembly.
- Small parts, blur, glare, oblique viewpoints, merged masks and hand occlusion
  can produce `unresolved`. Withholding an indicator is preferable to inventing
  an installation location.
- Full-protocol rotation equivalence is restricted to the represented stud-grid
  geometry and supported proper rotations; arbitrary mirrored structures and
  arbitrary real-world symmetry are not assumed equivalent.
- This is a current code snapshot, not a newly completed live three-step acceptance
  test. The supplied video is not a benchmark or proof that every current path
  succeeds. See the verification notes below for snapshot test results.

## Repository Hygiene

The original working project is not needed to run this copy after dependencies
and model weights are installed. Export helpers and experiment outputs are not
part of this repository. The local speech adapter is decoupled from the legacy
general-purpose Agent frontend/backend; the active camera UI and command routing
are retained. Only the camera scene is listed in the build settings.

`.gitignore` excludes Unity caches, Python environments, models, `.env`, logs and
captures. The supplied MP4 is 61,527,532 bytes and is tracked as a binary file.
Protocol resources disable Git newline conversion because their checksums bind
exact bytes. Before publishing, review the demo video and reference photographs
for privacy and confirm that you have the rights to share them. No new license
grant for the project or third-party models is implied by this export.

To create your own repository, run `git init` in this directory, review
`git status --short`, then add and commit the files and configure your chosen
remote. No Git repository, remote, commit or push was created by this export.
