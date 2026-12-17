using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using ARStarter.Playground.Client;
using ARStarter.Playground.Indicators;
using ARStarter.Playground.Perception;

namespace ARStarter.Playground.Editor
{
    public static class LegoOnlineBootstrap
    {
        [Serializable] private class CameraCheck
        {
            public string scope = "Actual Unity webcam chain; metadata only, no screen capture or recording";
            public string status, scene, source, clientStatus;
            public bool playing, cameraReady, cueVisible;
            public int observedFrames, presentedFrames;
            public LegoOnlineReply lastReply;
        }
        private static int cameraPhase, previousFrame = -1;
        private static double cameraDeadline, nextCameraPoll;
        private static CameraCheck cameraCheck;

        [InitializeOnLoadMethod] private static void ResumeCameraCheck()
        {
            if (!SessionState.GetBool("LegoOnlineCameraCheck", false)) return;
            cameraPhase=0; previousFrame=-1;
            cameraDeadline=EditorApplication.timeSinceStartup+60;
            cameraCheck=new CameraCheck();
            EditorApplication.update-=PollCameraCheck;
            EditorApplication.update+=PollCameraCheck;
        }

        [MenuItem("VisionLanguageProtocol/Online Camera/Test Live Camera Chain")]
        public static void TestLiveCamera()
        {
            if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().path != ScenePath)
            { Debug.LogWarning("Open LegoOnlineCamera before testing. No other scene was changed."); return; }
            SessionState.SetBool("LegoOnlineCameraCheck",true);
            ResumeCameraCheck();
            if (!EditorApplication.isPlaying) EditorApplication.isPlaying=true;
        }

        private static void PollCameraCheck()
        {
            if (EditorApplication.isCompiling || EditorApplication.timeSinceStartup<nextCameraPoll) return;
            nextCameraPoll=EditorApplication.timeSinceStartup+.25;
            cameraCheck.scene=UnityEngine.SceneManagement.SceneManager.GetActiveScene().path;
            cameraCheck.playing=EditorApplication.isPlaying;
            var client=UnityEngine.Object.FindAnyObjectByType<LegoOnlineClient>();
            if (EditorApplication.isPlaying && client!=null && client.FrameSource!=null)
            {
                Application.runInBackground=true;
                cameraCheck.source=client.FrameSource.ActiveSourceLabel;
                cameraCheck.cameraReady=client.FrameSource.IsReady;
                if (cameraPhase==0) { client.Connect(); cameraPhase=1; }
                else if (cameraPhase==1 && client.CatalogReady)
                { client.StartGuidance(); cameraPhase=2; cameraDeadline=EditorApplication.timeSinceStartup+30; }
                cameraCheck.clientStatus=client.LastStatus;
                cameraCheck.cueVisible=client.IsCueVisible;
                cameraCheck.lastReply=client.LastReply;
                if (client.LastReply!=null && client.LastReply.sourceFrameId!=previousFrame)
                {
                    previousFrame=client.LastReply.sourceFrameId;
                    cameraCheck.observedFrames++;
                    if (client.IsCueVisible) cameraCheck.presentedFrames++;
                }
            }
            bool finished=EditorApplication.timeSinceStartup>=cameraDeadline;
            cameraCheck.status=finished ? (cameraCheck.observedFrames>0 ? "completed_metadata_check" : "no_camera_response") : "running";
            Directory.CreateDirectory("Logs");
            File.WriteAllText("Logs/lego-online-camera-check.json",JsonUtility.ToJson(cameraCheck,true));
            if (finished)
            {
                SessionState.SetBool("LegoOnlineCameraCheck",false);
                EditorApplication.update-=PollCameraCheck;
                Debug.Log("VisionLanguageProtocol CAMERA CHECK: "+cameraCheck.observedFrames+" replies / "+cameraCheck.presentedFrames+" presented cues. Guidance remains under user control.");
            }
        }
        public const string ScenePath = "Assets/ARPlayground/Scenes/LegoOnlineCamera.unity";
        [MenuItem("VisionLanguageProtocol/Online Camera/Open Camera Scene")]
        public static void Open()
        {
            if (EditorApplication.isPlaying) { Debug.LogWarning("Exit Play mode before switching scenes."); return; }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            EditorSceneManager.OpenScene(ScenePath);
        }

        [MenuItem("VisionLanguageProtocol/Online Camera/Validate Contracts")]
        public static void Validate()
        {
            var input = new Color32[6]; for (int i = 0; i < 6; i++) input[i] = new Color32((byte)i, 0, 0, 255);
            int[][] expected = { new[] {0,1,2,3,4,5}, new[] {2,5,1,4,0,3}, new[] {5,4,3,2,1,0}, new[] {3,0,4,1,5,2} };
            int checks = 0;
            for (int rotation = 0; rotation < 4; rotation++)
            {
                var output = PerceptionFrameSampler.CanonicalPixels(input, 3, 2, rotation * 90, false, 640, out var size);
                for (int i = 0; i < 6; i++) Require(output[i].r == expected[rotation][i], "Rotation mismatch");
                Require(size.x == (rotation % 2 == 0 ? 3 : 2), "Rotated dimensions"); checks++;
            }
            var flipped = PerceptionFrameSampler.CanonicalPixels(input, 3, 2, 0, true, 640, out _);
            Require(flipped[0].r == 3 && flipped[5].r == 2, "Mirror correction"); checks++;
            PerceptionFrameSampler.CanonicalPixels(new Color32[1920*1080], 1920, 1080, 90, false, 640, out var scaled);
            Require(scaled.x == 360 && scaled.y == 640, "640 pixel limit"); checks++;
            var p = new GuidancePacket { streamId = "live", protocolId = "protocol", frameId = 4, imageSha256 = "hash" };
            var r = new LegoOnlineReply { sessionId = "live", protocolId = "protocol", sourceFrameId = 4, sourceSha256 = "hash", width = 640, height = 360, ttlSeconds = .8, guidance = p };
            Require(LegoOnlineClient.Bound(r,"live","protocol",4,"hash",640,360), "Correct binding rejected"); checks++;
            Require(!LegoOnlineClient.Bound(r,"replay","protocol",4,"hash",640,360), "Wrong stream"); checks++;
            Require(!LegoOnlineClient.Bound(r,"live","protocol",5,"hash",640,360), "Wrong frame"); checks++;
            Require(!LegoOnlineClient.Bound(r,"live","protocol",4,"other",640,360), "Wrong image"); checks++;
            r.completionAllowed = true; Require(!LegoOnlineClient.Bound(r,"live","protocol",4,"hash",640,360), "Completion authority"); checks++;
            r.completionAllowed = false; r.ttlSeconds = double.NaN; Require(!LegoOnlineClient.Bound(r,"live","protocol",4,"hash",640,360), "Nonfinite TTL"); checks++;
            Debug.Log("VisionLanguageProtocol ONLINE VALIDATION: " + checks + " checks passed.");
        }
        private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    }
}
