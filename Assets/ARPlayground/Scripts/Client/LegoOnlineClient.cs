using System;
using System.Collections;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem.UI;
using UnityEngine.Networking;
using ARStarter.Playground.Perception;
using ARStarter.Playground.Indicators;

namespace ARStarter.Playground.Client
{
    [Serializable] public sealed class LegoOnlineProtocol
    {
        public string key, label, protocolId, familyId, mode, scope;
        public int stateCount;
        public string[] instructions;
    }
    [Serializable] public sealed class LegoOnlineReply
    {
        public string sessionId, protocolId, sourceSha256, error, instruction, userHint;
        public int sourceFrameId, width, height;
        public double ttlSeconds, processingMs;
        public bool completionAllowed;
        public bool trackingOnly;
        public double semanticAgeMs;
        public GuidancePacket guidance;
        public GuidancePacket[] detections;
        public int rawCandidateCount, handCandidateCount;
        public LegoViewCalibration calibration;
        public LegoPlaneStatus protocolRotation;
    }

    [Serializable] public sealed class LegoPlaneStatus
    {
        public string status, planId, geometrySource;
        public int planeHeight, matchedRims;
        public bool allStepsBound, requiresTaskConfirmation;
    }

    [Serializable] public sealed class LegoViewChoice
    { public int id; public string label; public GuidancePoint[] polygon, studCenters; }
    [Serializable] public sealed class LegoViewCalibration
    {
        public string token,imageSha256,protocolId,targetId;
        public int frameId;
        public double expiresInSeconds;
        public bool requiresExplicitSelection;
        public LegoViewChoice[] choices;
    }

    // Input and presentation stay in Unity. No VideoPlayer, frame cache or replay clock.
    public sealed class LegoOnlineClient : MonoBehaviour
    {
        [Serializable] private class Catalog { public LegoOnlineProtocol[] protocols; }
        [Serializable] private class Session { public string sessionId, protocolId; }
        [Serializable] private class FrameRequest { public int frameId; public double captureSeconds; public string imageBase64; }
        [Serializable] private class SpeechStatus { public string state, error; }
        [Serializable] private class CalibrationRequest { public string token; public int candidateId; }
        public string ServerUrl = "http://127.0.0.1:8013";
        public PerceptionFrameSampler FrameSource;
        public float RequestInterval = .15f;
        public string LastStatus { get; private set; }
        public bool CatalogReady { get; private set; }
        public LegoOnlineReply LastReply { get; private set; }
        public bool IsCueVisible => lastCuePresented && Time.realtimeSinceStartupAsDouble < evidenceDeadline;
        private bool lastCuePresented;
        private Canvas canvas;
        private RawImage picture, live;
        private RectTransform viewport;
        private Text status, steps, sourceLabel, speechLabel;
        private InputField command;
        private Button sendButton;
        private Font font;
        private ScreenGuidancePresenter overlay;
        private readonly GuidancePolygonGraphic[] detectionGraphics = new GuidancePolygonGraphic[12];
        private readonly Text[] detectionLabels = new Text[12];
        private bool showingDetections, displayTest, showingTracking;
        private bool requestCalibration, calibrationPaused, calibrationSubmitting;
        private bool autoCalibrationOffered;
        private LegoViewCalibration calibration;
        private double calibrationDeadline;
        private readonly Button[] calibrationButtons=new Button[8];
        private double displayedCapture;
        private LocalSpeechInput speech;
        private Texture2D analyzed;
        private LegoOnlineProtocol[] protocols = Array.Empty<LegoOnlineProtocol>();
        private int selected, epoch, cameraIndex, lastFrame = -1;
        private string sessionId, sessionBase;
        private Coroutine network, micRoutine;
        private UnityWebRequest activeRequest;
        private bool indicators = true;
        private double evidenceDeadline;
        private LegoOnlineProtocol Protocol => protocols.Length == 0 ? null : protocols[selected];

        private void Start()
        {
            if (FrameSource == null) FrameSource = gameObject.AddComponent<PerceptionFrameSampler>();
            FrameSource.CanonicalWebcamFrames = true;
            BuildUi();
            Connect();
        }

        private void Update()
        {
            if (picture == null || live == null) return;
            canvas.GetComponent<CanvasScaler>().matchWidthOrHeight = Screen.width / (float)Mathf.Max(1, Screen.height) < 1.6f ? 0f : 1f;
            var texture = FrameSource != null ? FrameSource.PreviewTexture : null;
            live.texture = texture;
            Fit(live.rectTransform, texture, 260, 160);
            if (calibrationPaused)
            {
                if (Time.realtimeSinceStartupAsDouble>=calibrationDeadline)
                { EndCalibration(); Say("Region confirmation expired. Click Confirm region for a new snapshot."); }
                else
                {
                    sourceLabel.text="REGION CONFIRMATION / choose orientation below / NOT camera calibration";
                    Fit(picture.rectTransform,picture.texture,viewport.rect.width,viewport.rect.height);
                    PositionCalibrationLabels();
                    return;
                }
            }
            if (Time.realtimeSinceStartupAsDouble >= evidenceDeadline)
            {
                overlay.Clear(); ClearDetections(); picture.texture = texture; displayTest = false;
                sourceLabel.text = "LIVE CAMERA / " + FrameSource.ReadinessLabel + " / no stale overlay";
            }
            else sourceLabel.text = displayTest ? "DISPLAY TEST / synthetic image, NOT camera guidance" :
                (showingDetections ? "SAM DETECTION ONLY / NOT NEXT-STEP GUIDANCE" : showingTracking ? "CURRENT CAMERA / SHORT-LIVED 2D TRACK" : "NEXT-PIECE PROPOSAL / analyzed camera frame")
                + " / age " + (Time.realtimeSinceStartupAsDouble - displayedCapture).ToString("F1") + "s / LIVE at right";
            Fit(picture.rectTransform, picture.texture, viewport.rect.width, viewport.rect.height);
        }

        private static void Fit(RectTransform rect, Texture texture, float width, float height)
        {
            if (texture == null || texture.width < 1 || texture.height < 1) return;
            float scale = Mathf.Min(width / texture.width, height / texture.height);
            rect.sizeDelta = new Vector2(texture.width * scale, texture.height * scale);
        }

        public void Connect()
        {
            CatalogReady = false;
            StopGuidance();
            network = StartCoroutine(LoadCatalog(epoch));
        }
        private IEnumerator LoadCatalog(int version)
        {
            Say("Connecting to VisionLanguageProtocol backend...");
            using var request = UnityWebRequest.Get(ServerUrl.TrimEnd('/') + "/protocols");
            activeRequest = request; request.timeout = 10;
            yield return request.SendWebRequest(); activeRequest = null;
            if (version != epoch) yield break;
            if (request.result != UnityWebRequest.Result.Success) { Say("Backend unavailable. Start run_lego_camera.ps1, then Connect. " + request.error); yield break; }
            Catalog catalog = null;
            try { catalog = JsonUtility.FromJson<Catalog>(request.downloadHandler.text); }
            catch (Exception e) { Say("Invalid catalog: " + e.Message); }
            protocols = catalog?.protocols ?? Array.Empty<LegoOnlineProtocol>(); selected = 0;
            CatalogReady = protocols.Length > 0;
            ShowProtocol(-1);
            Say(protocols.Length == 0 ? "No online-compatible protocols configured." : "Choose protocol, review its scope, then Start guidance. No recording is active.");
        }

        public void NextProtocol()
        {
            StopGuidance(); if (protocols.Length == 0) return;
            selected = (selected + 1) % protocols.Length; ShowProtocol(-1);
            Say("Protocol selected. Restore its initial state before starting.");
        }
        public void StartGuidance()
        {
            StopGuidance();
            if (Protocol == null) { Say("Connect and select a protocol first."); return; }
            FrameSource.SelectWebcam(CurrentCamera());
            network = StartCoroutine(Stream(epoch, Protocol));
        }
        public void SelectMode(string mode)
        {
            if (Protocol == null) { Say("Connect before selecting assembly or removal."); return; }
            if (Protocol.mode == mode) { Say("Mode already selected. Restore the initial state, then Start guidance."); return; }
            int match = -1;
            for (int i=0;i<protocols.Length;i++)
                if (protocols[i].mode==mode && !string.IsNullOrEmpty(Protocol.familyId) && protocols[i].familyId==Protocol.familyId)
                { match=i; break; }
            if (match<0) { Say("No paired mode for this reference. Choose another protocol explicitly."); return; }
            StopGuidance(); selected=match; ShowProtocol(-1);
            Say(mode=="remove" ? "REMOVAL: show the completed reference assembly, then Start guidance." :
                "ASSEMBLY: show the initial receiver and separated loose pieces, then Start guidance.");
        }
        private IEnumerator Stream(int version, LegoOnlineProtocol protocol)
        {
            string endpoint = ServerUrl.TrimEnd('/') + "/p/" + UnityWebRequest.EscapeURL(protocol.key);
            using (var request = JsonRequest(endpoint + "/sessions", "{}"))
            {
                activeRequest = request; Say("Starting VisionLanguageProtocol session...");
                yield return request.SendWebRequest(); activeRequest = null;
                if (version != epoch) yield break;
                if (request.result != UnityWebRequest.Result.Success) { Say("Session failed: " + request.error); yield break; }
                Session session = null;
                try { session = JsonUtility.FromJson<Session>(request.downloadHandler.text); }
                catch (Exception e) { Say("Invalid session: " + e.Message); }
                if (string.IsNullOrEmpty(session?.sessionId) || session.protocolId != protocol.protocolId)
                { Say("Protocol binding changed. Connect again."); yield break; }
                sessionId = session.sessionId; sessionBase = endpoint;
            }
            lastFrame = -1;
            while (version == epoch && !string.IsNullOrEmpty(sessionId))
            {
                if (calibrationPaused) { yield return new WaitForSecondsRealtime(.1f); continue; }
                if (!FrameSource.TryCaptureSnapshot(out var frame) || frame.captureFrameId == lastFrame)
                { Say("Waiting for a fresh camera frame. " + FrameSource.ReadinessLabel); yield return new WaitForSecondsRealtime(.3f); continue; }
                lastFrame = frame.captureFrameId;
                byte[] bytes = Convert.FromBase64String(frame.imageBase64);
                string hash = Sha(bytes);
                double sent = FrameSource.LastWebcamCaptureSeconds;
                string id = sessionId;
                var payload = new FrameRequest { frameId = lastFrame, captureSeconds = sent, imageBase64 = frame.imageBase64 };
                using (var request = JsonRequest(endpoint + "/sessions/" + UnityWebRequest.EscapeURL(id) + "/frames", JsonUtility.ToJson(payload)))
                {
                    activeRequest = request;
                    yield return request.SendWebRequest(); activeRequest = null;
                    if (version != epoch) yield break;
                    if (request.result != UnityWebRequest.Result.Success)
                    {
                        ClearCue(); Say("No cue: HTTP " + request.responseCode + " / " + request.error);
                        if (request.responseCode == 404) { sessionId = null; yield break; }
                    }
                    else
                    {
                        LegoOnlineReply reply = null;
                        try { reply = JsonUtility.FromJson<LegoOnlineReply>(request.downloadHandler.text); }
                        catch (Exception e) { Say("Invalid response: " + e.Message); }
                        ClearCue();
                        if (Bound(reply, id, protocol.protocolId, frame.captureFrameId, hash, frame.width, frame.height))
                        {
                            LastReply = reply;
                            lastCuePresented = false;
                            ShowProtocol(reply.guidance.state);
                            double deadline = sent + reply.ttlSeconds;
                            var context = new GuidanceFrame { StreamId = id, ProtocolId = protocol.protocolId,
                                FrameId = frame.captureFrameId, ImageSha256 = hash, Deadline = deadline };
                            bool fresh = GuidanceGeometry.Matches(reply.guidance, context, Time.realtimeSinceStartupAsDouble);
                            bool taskCue = indicators && fresh && GuidanceGeometry.ValidCue(reply.guidance);
                            bool detectionCue = indicators && fresh && reply.detections != null && reply.detections.Length > 0;
                            if (taskCue || detectionCue)
                            {
                                if (analyzed == null) analyzed = new Texture2D(2, 2, TextureFormat.RGB24, false);
                                if (analyzed.LoadImage(bytes))
                                {
                                    picture.texture = analyzed;
                                    Fit(picture.rectTransform, analyzed, viewport.rect.width, viewport.rect.height);
                                    evidenceDeadline = deadline; displayedCapture = sent;
                                    showingTracking = reply.trackingOnly;
                                    if (taskCue) lastCuePresented = overlay.Present(reply.guidance, context);
                                    else PresentDetections(reply.detections, context);
                                }
                            }
                            Say((taskCue ? (reply.trackingOnly ? "TRACKED NEXT PIECE" : "NEXT PIECE") : "NO TASK TARGET")
                                + (reply.trackingOnly ? " | semantic evidence age: " + reply.semanticAgeMs.ToString("F0") + " ms" : " | SAM candidates: " + reply.rawCandidateCount)
                                + " | " + reply.processingMs.ToString("F0") + " ms / budget " + (reply.ttlSeconds * 1000).ToString("F0") + " ms"
                                + (reply.protocolRotation != null && reply.protocolRotation.matchedRims > 0
                                    ? " | receiving layer " + reply.protocolRotation.planeHeight + " / " + reply.protocolRotation.matchedRims + " measured rims" : "")
                                + "\n" + (fresh ? (string.IsNullOrEmpty(reply.userHint) ? reply.guidance.reason : reply.userHint) : "Response expired: no stale overlay. " + reply.userHint));
                            if ((requestCalibration || !autoCalibrationOffered) && fresh && ValidCalibration(reply.calibration,reply))
                                BeginCalibration(reply.calibration,bytes,context);
                        }
                        else Say("Rejected mismatched response. No indicator displayed.");
                    }
                }
                yield return new WaitForSecondsRealtime(Mathf.Max(.1f, RequestInterval));
            }
        }

        public static bool Bound(LegoOnlineReply r, string session, string protocol, int frame, string sha, int width, int height)
        {
            return r != null && r.guidance != null && !r.completionAllowed && r.sessionId == session && r.protocolId == protocol
                && r.sourceFrameId == frame && r.sourceSha256 == sha && r.width == width && r.height == height
                && r.ttlSeconds > 0 && r.ttlSeconds <= 2 && r.guidance.streamId == session
                && r.guidance.protocolId == protocol && r.guidance.frameId == frame && r.guidance.imageSha256 == sha;
        }
        private static string Sha(byte[] bytes)
        { using var sha = SHA256.Create(); return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant(); }
        private static UnityWebRequest JsonRequest(string url, string json)
        {
            var r = new UnityWebRequest(url, "POST") { uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(json)),
                downloadHandler = new DownloadHandlerBuffer(), timeout = 18 };
            r.SetRequestHeader("Content-Type", "application/json"); return r;
        }
        public void StopGuidance()
        {
            LastReply = null; lastCuePresented = false;
            EndCalibration();requestCalibration=false;autoCalibrationOffered=false;
            epoch++; activeRequest?.Abort(); activeRequest = null;
            if (network != null) { StopCoroutine(network); network = null; }
            if (!string.IsNullOrEmpty(sessionId) && isActiveAndEnabled)
                StartCoroutine(DeleteSession(sessionBase + "/sessions/" + UnityWebRequest.EscapeURL(sessionId)));
            sessionId = null; ClearCue(); Say("Guidance stopped. Camera preview remains live.");
        }
        private IEnumerator DeleteSession(string url)
        { using var r = UnityWebRequest.Delete(url); r.timeout = 3; yield return r.SendWebRequest(); }
        private void ClearCue() { evidenceDeadline = 0; overlay?.Clear(); ClearDetections(); displayTest = false; showingTracking=false; }

        public static bool ValidCalibration(LegoViewCalibration value,LegoOnlineReply reply)
        {
            if (value==null || reply==null || !value.requiresExplicitSelection || string.IsNullOrEmpty(value.token)
                || value.frameId!=reply.sourceFrameId || value.imageSha256!=reply.sourceSha256 || value.protocolId!=reply.protocolId
                || !(value.expiresInSeconds>0 && value.expiresInSeconds<=45) || value.choices==null
                || value.choices.Length<1 || value.choices.Length>8) return false;
            var ids=new System.Collections.Generic.HashSet<int>();
            foreach (var choice in value.choices)
            {
                if (choice==null || choice.id<0 || !ids.Add(choice.id)) return false;
                var packet=new GuidancePacket{purpose="proposal",kind="propose_place",projectionType="observed_stud_contact",
                    frameId=value.frameId,evidenceFrameId=value.frameId,visible=true,requiresUserConfirmation=true,
                    polygon=choice.polygon,studCenters=choice.studCenters};
                if (!GuidanceGeometry.ValidCue(packet)) return false;
            }
            return true;
        }
        private void RequestCalibration()
        {
            if (calibrationPaused) { EndCalibration(); Say("Calibration canceled. Resuming new camera observations."); return; }
            if (string.IsNullOrEmpty(sessionId)) { Say("Start guidance before calibrating the camera view."); return; }
            requestCalibration=true;
            Say("Waiting for a clear receiving-stud lattice. Keep hands away and all loose pieces separated.");
        }
        private void BeginCalibration(LegoViewCalibration value,byte[] bytes,GuidanceFrame context)
        {
            ClearCue();
            if (analyzed==null) analyzed=new Texture2D(2,2,TextureFormat.RGB24,false);
            if (!analyzed.LoadImage(bytes)) return;
            picture.texture=analyzed;Fit(picture.rectTransform,analyzed,viewport.rect.width,viewport.rect.height);
            calibration=value;calibrationPaused=true;requestCalibration=false;calibrationSubmitting=false;autoCalibrationOffered=true;
            command.gameObject.SetActive(false);sendButton.gameObject.SetActive(false);
            // This extended deadline belongs ONLY to a labeled review still, not
            // to an operation cue. Selection is followed by fresh re-observation.
            calibrationDeadline=Time.realtimeSinceStartupAsDouble+Math.Max(1,value.expiresInSeconds-2);
            for (int i=0;i<value.choices.Length;i++)
            {
                var choice=value.choices[i];var graphic=detectionGraphics[i];
                var packet=new GuidancePacket{purpose="inspection",kind="inspect_identity",visible=true,
                    frameId=context.FrameId,evidenceFrameId=context.FrameId,requiresUserConfirmation=true,polygon=choice.polygon};
                Vector2 center=Vector2.zero;
                foreach(var p in choice.polygon) center+=GuidanceGeometry.ToLocal(p,picture.rectTransform.rect);
                center/=choice.polygon.Length;graphic.SetLabelAnchor(center);graphic.Display(packet);
                detectionLabels[i].rectTransform.anchoredPosition=center;detectionLabels[i].text="REGION "+(i+1);detectionLabels[i].enabled=true;
                calibrationButtons[i].gameObject.SetActive(true);calibrationButtons[i].interactable=true;
            }
            Say("ORIENTATION CONFIRMATION: choose the receiving region matching the demonstration. This frozen image is NOT live guidance. Confirm region again cancels.");
        }
        private void EndCalibration()
        {
            calibrationPaused=false;calibrationSubmitting=false;calibration=null;
            if(command!=null)command.gameObject.SetActive(true);
            if(sendButton!=null)sendButton.gameObject.SetActive(true);
            foreach(var button in calibrationButtons) if(button!=null)button.gameObject.SetActive(false);
            ClearCue();
        }
        private void PositionCalibrationLabels()
        {
            if(calibration==null)return;
            for(int i=0;i<calibration.choices.Length;i++)
            {
                Vector2 center=Vector2.zero;
                foreach(var point in calibration.choices[i].polygon) center+=GuidanceGeometry.ToLocal(point,picture.rectTransform.rect);
                center/=calibration.choices[i].polygon.Length;
                detectionGraphics[i].SetLabelAnchor(center);detectionLabels[i].rectTransform.anchoredPosition=center;
            }
        }
        private void ChooseCalibration(int index)
        {
            if (!calibrationPaused || calibrationSubmitting || calibration==null || index>=calibration.choices.Length) return;
            calibrationSubmitting=true;
            foreach(var button in calibrationButtons) if(button!=null)button.interactable=false;
            StartCoroutine(SubmitCalibration(epoch,calibration.token,calibration.choices[index].id));
        }
        private IEnumerator SubmitCalibration(int version,string token,int candidate)
        {
            using var request=JsonRequest(sessionBase+"/sessions/"+UnityWebRequest.EscapeURL(sessionId)+"/calibration",
                JsonUtility.ToJson(new CalibrationRequest{token=token,candidateId=candidate}));
            activeRequest=request;yield return request.SendWebRequest();activeRequest=null;
            if (version!=epoch) yield break;
            EndCalibration();
            Say(request.result==UnityWebRequest.Result.Success ?
                "View confirmed. Waiting for new clear observations before showing installation guidance." :
                "Region choice rejected or expired. Click Confirm region again. "+request.error);
        }
        private void ClearDetections()
        {
            showingDetections = false;
            for (int i = 0; i < detectionGraphics.Length; i++)
            { detectionGraphics[i]?.Display(null); if (detectionLabels[i] != null) detectionLabels[i].enabled = false; }
        }
        private void PresentDetections(GuidancePacket[] packets, GuidanceFrame context)
        {
            for (int i = 0; i < Mathf.Min(packets.Length, detectionGraphics.Length); i++)
            {
                var p = packets[i];
                if (p == null || p.purpose != "inspection" || !GuidanceGeometry.Matches(p, context, Time.realtimeSinceStartupAsDouble)
                    || !GuidanceGeometry.ValidCue(p)) continue;
                var rect = picture.rectTransform.rect;
                Vector2 center = Vector2.zero;
                foreach (var point in p.polygon) center += GuidanceGeometry.ToLocal(point, rect);
                center /= p.polygon.Length;
                detectionGraphics[i].SetLabelAnchor(center);
                detectionGraphics[i].Display(p);
                detectionLabels[i].rectTransform.anchoredPosition = center;
                detectionLabels[i].text = "SAM " + i;
                detectionLabels[i].enabled = true;
                showingDetections = true;
            }
        }
        private void TestOverlay()
        {
            StopGuidance(); indicators = true;
            if (analyzed != null) Destroy(analyzed);
            analyzed = new Texture2D(640, 480, TextureFormat.RGB24, false);
            var pixels = new Color32[640 * 480];
            for (int y = 0; y < 480; y++) for (int x = 0; x < 640; x++)
                pixels[y * 640 + x] = (x / 40 + y / 40) % 2 == 0 ? new Color32(30,48,60,255) : new Color32(50,68,80,255);
            analyzed.SetPixels32(pixels); analyzed.Apply(); picture.texture = analyzed;
            Fit(picture.rectTransform, analyzed, viewport.rect.width, viewport.rect.height);
            var p = new GuidancePacket { schemaVersion = 1, streamId = "local-display-test", protocolId = "display-test",
                frameId = 0, evidenceFrameId = 0, imageSha256 = "synthetic-test", coordinateSpace = "image-normalized-top-left",
                purpose = "inspection", kind = "hold_still", visible = true, requiresUserConfirmation = true,
                label = "DISPLAY TEST ONLY", instruction = "Cyan rectangle checks the renderer. This is NOT a detected object.",
                polygon = new[] { new GuidancePoint { x=.25f, y=.25f }, new GuidancePoint { x=.75f, y=.25f },
                    new GuidancePoint { x=.75f, y=.75f }, new GuidancePoint { x=.25f, y=.75f } } };
            evidenceDeadline = Time.realtimeSinceStartupAsDouble + 5; displayTest = true;
            overlay.Present(p, new GuidanceFrame { StreamId=p.streamId, ProtocolId=p.protocolId, FrameId=0,
                ImageSha256=p.imageSha256, Deadline=evidenceDeadline });
            Say("Display test: a cyan rectangle should appear for 5 seconds on a checkerboard. Click Start guidance to resume the camera task.");
        }
        private string CurrentCamera()
        { var devices = WebCamTexture.devices; return devices.Length == 0 ? null : devices[cameraIndex % devices.Length].name; }
        private void NextCamera()
        { StopGuidance(); cameraIndex++; FrameSource.SelectWebcam(CurrentCamera()); Say("Camera changed. Start a new guidance session."); }
        private void ShowProtocol(int state)
        {
            if (Protocol == null) { steps.text = "No protocol loaded"; return; }
            var text = new StringBuilder(Protocol.label + "\n\n");
            var instructions = Protocol.instructions ?? Array.Empty<string>();
            for (int i = 0; i < instructions.Length; i++) text.Append(i == state ? "> " : i < state ? "[seen] " : "   ").Append(i + 1).Append(". ").Append(instructions[i]).Append("\n\n");
            text.Append("SCOPE\n").Append(Protocol.scope).Append("\n\nVisual state is not physical completion.");
            steps.text = text.ToString();
        }
        private void Say(string value) { LastStatus = value; if (status != null) status.text = value; }

        public void ExecuteCommand(string text, string language = "")
        {
            if(string.Equals(text?.Trim(),"assembly mode",StringComparison.OrdinalIgnoreCase) || text?.Trim()=="\u5b89\u88c5\u6a21\u5f0f") { SelectMode("assemble"); return; }
            if(string.Equals(text?.Trim(),"removal mode",StringComparison.OrdinalIgnoreCase) || text?.Trim()=="\u62c6\u5378\u6a21\u5f0f") { SelectMode("remove"); return; }
            if(string.Equals(text?.Trim(),"calibrate view",StringComparison.OrdinalIgnoreCase)) { RequestCalibration(); return; }
            if(string.Equals(text?.Trim(),"confirm region",StringComparison.OrdinalIgnoreCase)) { RequestCalibration(); return; }
            if(string.Equals(text?.Trim(),"test overlay",StringComparison.OrdinalIgnoreCase)) { TestOverlay(); return; }
            switch (LegoVoiceCommands.Parse(text))
            {
                case LegoVoiceAction.Start: if (sessionId == null) StartGuidance(); break;
                case LegoVoiceAction.Stop: StopGuidance(); break;
                case LegoVoiceAction.Hide: indicators = false; ClearCue(); Say("Indicators hidden."); break;
                case LegoVoiceAction.Show: indicators = true; Say("Waiting for a new valid cue."); break;
                case LegoVoiceAction.Hint: case LegoVoiceAction.Status: Say(LastStatus); break;
                case LegoVoiceAction.MicOff: StopMic(); break;
                default:
                    if (string.Equals(text?.Trim(), "switch protocol", StringComparison.OrdinalIgnoreCase) || text?.Trim() == "\u5207\u6362\u534f\u8bae") NextProtocol();
                    else Say("Commands: start guidance, stop guidance, switch protocol, next step, hide indicators, show indicators. Voice cannot force step completion.");
                    break;
            }
        }
        private void ToggleMic()
        {
            if (speech.IsActive || micRoutine != null) { StopMic(); return; }
            micRoutine = StartCoroutine(StartMic());
        }
        private IEnumerator StartMic()
        {
            using (var r = JsonRequest(ServerUrl.TrimEnd('/') + "/speech/start", "{}"))
            { yield return r.SendWebRequest(); if (r.result != UnityWebRequest.Result.Success) { Say("Speech service unavailable: " + r.error); micRoutine = null; yield break; } }
            for (int i = 0; i < 90; i++)
            {
                using var r = UnityWebRequest.Get(ServerUrl.TrimEnd('/') + "/speech/status"); r.timeout = 3;
                yield return r.SendWebRequest();
                if (r.result != UnityWebRequest.Result.Success) { Say("Speech status unavailable."); break; }
                SpeechStatus value = null;
                try { value = JsonUtility.FromJson<SpeechStatus>(r.downloadHandler.text); } catch (Exception) { }
                if (value?.state == "ready") { speech.StartListening(); micRoutine = null; yield break; }
                if (value == null || value.state == "error") { Say("Speech unavailable: " + value?.error); break; }
                speechLabel.text = "Loading ASR"; yield return new WaitForSecondsRealtime(1);
            }
            speechLabel.text = "Live mic"; micRoutine = null;
        }
        private void StopMic()
        { if (micRoutine != null) StopCoroutine(micRoutine); micRoutine = null; speech?.StopListeningImmediately(); }

        private void BuildUi()
        {
            if (Camera.main == null)
            {
                var camera = new GameObject("VisionLanguageProtocol UI Camera", typeof(Camera));
                camera.transform.SetParent(transform); camera.tag = "MainCamera";
                camera.GetComponent<Camera>().clearFlags = CameraClearFlags.SolidColor;
                camera.GetComponent<Camera>().backgroundColor = Color.black;
            }
            font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            var root = new GameObject("VisionLanguageProtocol Camera Canvas", typeof(Canvas), typeof(CanvasScaler), typeof(GraphicRaycaster));
            root.transform.SetParent(transform, false); canvas = root.GetComponent<Canvas>(); canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            var scaler = root.GetComponent<CanvasScaler>(); scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1280, 800); scaler.matchWidthOrHeight = .5f;
            if (FindAnyObjectByType<EventSystem>() == null) new GameObject("VisionLanguageProtocol Input", typeof(EventSystem), typeof(InputSystemUIInputModule)).transform.SetParent(transform);
            var bg = Rect("Background", root.transform); Stretch(bg); bg.gameObject.AddComponent<Image>().color = new Color(.025f, .045f, .06f);
            TextAt("VisionLanguageProtocol / ONLINE CAMERA", 24, 18, 780, 42, 28);
            ButtonAt("Assembly",980,18,130,()=>SelectMode("assemble"));
            ButtonAt("Removal",1118,18,130,()=>SelectMode("remove"));
            sourceLabel = TextAt("Starting camera...", 24, 62, 1200, 30, 15);
            viewport = Rect("Camera viewport", root.transform); Position(viewport, 20, 105, 940, 500);
            picture = ImageAt("Camera image", viewport);
            for (int i = 0; i < detectionGraphics.Length; i++)
            {
                var detectionRect = Rect("SAM inspection " + i, picture.transform); Stretch(detectionRect);
                detectionGraphics[i] = detectionRect.gameObject.AddComponent<GuidancePolygonGraphic>();
                var label = MakeText("Candidate label " + i, picture.transform, 16);
                label.rectTransform.anchorMin = label.rectTransform.anchorMax = new Vector2(.5f,.5f);
                label.rectTransform.sizeDelta = new Vector2(100,28); label.alignment = TextAnchor.MiddleCenter;
                label.color = new Color(.28f,.83f,.94f); label.gameObject.AddComponent<Outline>().effectColor = Color.black;
                detectionLabels[i] = label; label.enabled = false;
            }
            overlay = picture.gameObject.AddComponent<ScreenGuidancePresenter>(); overlay.Initialize(font);
            steps = TextAt("Connecting...", 980, 110, 276, 430, 16);
            var liveRoot = Rect("Live preview", root.transform); Position(liveRoot, 980, 550, 260, 160);
            live = ImageAt("Live camera inset", liveRoot);
            status = TextAt("", 24, 610, 930, 76, 16);
            ButtonAt("Connect", 24, 690, 115, Connect);
            ButtonAt("Next protocol", 147, 690, 145, NextProtocol);
            ButtonAt("Start guidance", 300, 690, 150, StartGuidance);
            ButtonAt("Stop guidance", 458, 690, 145, StopGuidance);
            ButtonAt("Next camera", 611, 690, 130, NextCamera);
            ButtonAt("Camera off", 749, 690, 130, () => { StopGuidance(); FrameSource.PauseWebcam(); });
            var mic = ButtonAt("Live mic", 887, 690, 115, ToggleMic); speechLabel = mic.GetComponentInChildren<Text>();
            ButtonAt("Confirm region", 1010, 690, 145, RequestCalibration);
            var field = Rect("Voice or text command", root.transform); Position(field, 24, 742, 810, 40);
            field.gameObject.AddComponent<Image>().color = new Color(.10f, .16f, .20f);
            command = field.gameObject.AddComponent<InputField>();
            var inputText = MakeText("Text", field, 17); Stretch(inputText.rectTransform); inputText.rectTransform.offsetMin = new Vector2(10, 3); inputText.rectTransform.offsetMax = new Vector2(-10, -3);
            command.textComponent = inputText;
            var placeholder = MakeText("Placeholder", field, 16); Stretch(placeholder.rectTransform); placeholder.text = "  start guidance / stop guidance / switch protocol"; placeholder.color = Color.gray; command.placeholder = placeholder;
            sendButton=ButtonAt("Send", 850, 742, 100, () => ExecuteCommand(command.text));
            speech = gameObject.AddComponent<LocalSpeechInput>(); speech.EndpointUrl = ServerUrl;
            speech.DispatchToAgent = false; speech.AutoSubmit = true; speech.Input = command; speech.Label = speechLabel;
            speech.TranscriptText = TextAt("Microphone off", 980, 742, 276, 40, 14); speech.FinalCommand += ExecuteCommand;
            for(int i=0;i<calibrationButtons.Length;i++)
            {
                int index=i;
                calibrationButtons[i]=ButtonAt("Use region "+(i+1),24+i*116,742,108,()=>ChooseCalibration(index));
                calibrationButtons[i].gameObject.SetActive(false);
            }
        }
        private RectTransform Rect(string name, Transform parent)
        { var r = new GameObject(name, typeof(RectTransform)).GetComponent<RectTransform>(); r.SetParent(parent, false); return r; }
        private static void Stretch(RectTransform r) { r.anchorMin = Vector2.zero; r.anchorMax = Vector2.one; r.offsetMin = r.offsetMax = Vector2.zero; }
        private static void Position(RectTransform r, float x, float y, float w, float h)
        { r.anchorMin = r.anchorMax = new Vector2(0, 1); r.pivot = new Vector2(0, 1); r.anchoredPosition = new Vector2(x, -y); r.sizeDelta = new Vector2(w, h); }
        private Text MakeText(string name, Transform parent, int size)
        { var t = Rect(name, parent).gameObject.AddComponent<Text>(); t.font = font; t.fontSize = size; t.color = new Color(.88f,.94f,.96f); t.raycastTarget = false; t.horizontalOverflow = HorizontalWrapMode.Wrap; t.verticalOverflow = VerticalWrapMode.Truncate; return t; }
        private Text TextAt(string value, float x, float y, float w, float h, int size)
        { var t = MakeText(value, canvas.transform, size); Position(t.rectTransform, x, y, w, h); t.text = value; return t; }
        private RawImage ImageAt(string name, Transform parent)
        { var r = Rect(name, parent); r.anchorMin = r.anchorMax = r.pivot = new Vector2(.5f,.5f); var image = r.gameObject.AddComponent<RawImage>(); image.raycastTarget = false; return image; }
        private Button ButtonAt(string title, float x, float y, float width, UnityEngine.Events.UnityAction action)
        {
            var r = Rect(title, canvas.transform); Position(r, x, y, width, 38);
            var image = r.gameObject.AddComponent<Image>(); image.color = new Color(.10f,.29f,.32f);
            var button = r.gameObject.AddComponent<Button>(); button.targetGraphic = image; button.onClick.AddListener(action);
            var text = MakeText("Label", r, 15); Stretch(text.rectTransform); text.alignment = TextAnchor.MiddleCenter; text.text = title; return button;
        }
        private void OnDisable() { StopGuidance(); StopMic(); FrameSource?.PauseWebcam(); }
        private void OnDestroy() { if (speech != null) speech.FinalCommand -= ExecuteCommand; if (analyzed != null) Destroy(analyzed); }
    }
}
