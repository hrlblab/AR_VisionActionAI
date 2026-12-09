using System;
using Unity.Collections;
using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;

namespace ARStarter.Playground.Perception
{
    [Serializable]
    public class PerceptionSnapshot
    {
        public string source;
        public string mimeType;
        public string timestampUtc;
        public int width;
        public int height;
        public string imageBase64;
        public int captureFrameId;
        [NonSerialized] public float[] localSignature;
        [NonSerialized] public Color32[] localPixels;
    }

    public class PerceptionFrameSampler : MonoBehaviour
    {
        public enum CapturePreferenceMode
        {
            Auto,
            DesktopWebcamOnly,
            ARFoundationPreferred
        }

        public ARCameraManager CameraManager;
        // Opt-in for frame-bound online guidance; legacy scenes keep their behavior.
        public bool CanonicalWebcamFrames;
        private bool webcamPaused;
        private string preferredWebcam;

        [SerializeField] private CapturePreferenceMode capturePreference = CapturePreferenceMode.Auto;
        [SerializeField] private bool autoStartDesktopWebcam = true;
        [SerializeField] private int maxLongEdge = 640;
        [SerializeField] private int jpegQuality = 70;

        private WebCamTexture webcamTexture;
        private Texture2D reusableTexture;
        private int webcamFrameNumber;
        private int lastWebcamUnityFrame = -1;
        private float lastWebcamFrameAt = -1f;
        private string lastWebcamTimestamp;

        public string ActiveSourceLabel { get; private set; } = "Unavailable";
        public string ReadinessLabel { get; private set; } = "Waiting";
        public string[] AvailableWebcamNames { get; private set; } = Array.Empty<string>();
        public Texture PreviewTexture => CanonicalWebcamFrames ? reusableTexture : webcamTexture != null && webcamTexture.isPlaying ? webcamTexture : reusableTexture;
        public bool IsReady => (webcamTexture != null && webcamTexture.width > 16) || ArCaptureAvailable();
        public double LastWebcamCaptureSeconds => lastWebcamFrameAt;

        private void Start()
        {
            RefreshWebcamList();
            if (autoStartDesktopWebcam)
            {
                EnsureDesktopWebcam();
            }
        }

        private void Update()
        {
            TrackWebcamFrame();
            RefreshRuntimeLabels();
        }

        private void TrackWebcamFrame()
        {
            if (webcamTexture == null || !webcamTexture.isPlaying || !webcamTexture.didUpdateThisFrame
                || lastWebcamUnityFrame == Time.frameCount) return;
            lastWebcamUnityFrame = Time.frameCount;
            webcamFrameNumber++;
            lastWebcamFrameAt = Time.realtimeSinceStartup;
            lastWebcamTimestamp = DateTime.UtcNow.ToString("o");
            if (CanonicalWebcamFrames && webcamTexture.width > 16 && webcamTexture.height > 16)
            {
                var pixels = CanonicalPixels(webcamTexture.GetPixels32(), webcamTexture.width, webcamTexture.height,
                    webcamTexture.videoRotationAngle, webcamTexture.videoVerticallyMirrored, maxLongEdge, out var size);
                var texture = EnsureReusableTexture(size.x, size.y);
                texture.SetPixels32(pixels);
                texture.Apply(false);
            }
        }

        public void SelectWebcam(string name)
        {
            PauseWebcam(); preferredWebcam = name; webcamPaused = false;
            EnsureDesktopWebcam();
        }

        public void PauseWebcam()
        {
            webcamPaused = true;
            if (webcamTexture != null) { webcamTexture.Stop(); Destroy(webcamTexture); webcamTexture = null; }
            if (reusableTexture != null) { Destroy(reusableTexture); reusableTexture = null; }
            lastWebcamFrameAt = -1f; lastWebcamUnityFrame = -1;
            ReadinessLabel = "Camera stopped";
        }

        public static Color32[] CanonicalPixels(Color32[] input, int width, int height, int rotation,
            bool mirror, int limit, out Vector2Int size)
        {
            if (width < 1 || height < 1 || input == null || input.Length != width * height || limit < 1 ||
                (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270))
                throw new ArgumentException("Invalid webcam geometry");
            int rw = rotation % 180 == 0 ? width : height, rh = rotation % 180 == 0 ? height : width;
            float scale = Mathf.Min(1f, (float)limit / Mathf.Max(rw, rh));
            size = new Vector2Int(Mathf.Max(1, Mathf.RoundToInt(rw * scale)), Mathf.Max(1, Mathf.RoundToInt(rh * scale)));
            var result = new Color32[size.x * size.y];
            for (int y = 0; y < size.y; y++) for (int x = 0; x < size.x; x++)
            {
                int dx = Mathf.Min(rw - 1, x * rw / size.x), dy = Mathf.Min(rh - 1, y * rh / size.y);
                int sx = dx, sy = dy;
                if (rotation == 90) { sx = width - 1 - dy; sy = dx; }
                if (rotation == 180) { sx = width - 1 - dx; sy = height - 1 - dy; }
                if (rotation == 270) { sx = dy; sy = height - 1 - dx; }
                if (mirror) sy = height - 1 - sy;
                result[y * size.x + x] = input[sy * width + sx];
            }
            return result;
        }

        private void OnDestroy()
        {
            if (webcamTexture != null && webcamTexture.isPlaying)
            {
                webcamTexture.Stop();
            }

            if (reusableTexture != null)
            {
                Destroy(reusableTexture);
            }
        }

        public bool TryCaptureSnapshot(out PerceptionSnapshot snapshot)
        {
            RefreshWebcamList();

            if (ShouldUseArCapture() && TryCaptureFromArCamera(out snapshot))
            {
                return true;
            }

            if (EnsureDesktopWebcam() && TryCaptureFromDesktopWebcam(out snapshot))
            {
                return true;
            }

            snapshot = null;
            ActiveSourceLabel = "Unavailable";
            ReadinessLabel = "No AR frame or desktop webcam available";
            return false;
        }

        public bool TryGetPreviewPixels(out Color32[] pixels, out int width, out int height)
        {
            var sourceTexture = PreviewTexture;
            if (sourceTexture == null || sourceTexture.width <= 16 || sourceTexture.height <= 16)
            {
                pixels = null;
                width = 0;
                height = 0;
                return false;
            }

            if (sourceTexture is WebCamTexture webcam)
            {
                pixels = webcam.GetPixels32();
                width = webcam.width;
                height = webcam.height;
                return pixels != null && pixels.Length > 0;
            }

            if (sourceTexture is Texture2D texture)
            {
                pixels = texture.GetPixels32();
                width = texture.width;
                height = texture.height;
                return pixels != null && pixels.Length > 0;
            }

            pixels = null;
            width = 0;
            height = 0;
            return false;
        }

        private bool ShouldUseArCapture()
        {
            return capturePreference != CapturePreferenceMode.DesktopWebcamOnly && ArCaptureAvailable();
        }

        private bool ArCaptureAvailable()
        {
            return CameraManager != null && CameraManager.subsystem != null;
        }

        private bool TryCaptureFromArCamera(out PerceptionSnapshot snapshot)
        {
            if (CameraManager == null || !CameraManager.TryAcquireLatestCpuImage(out var cpuImage))
            {
                snapshot = null;
                return false;
            }

            using (cpuImage)
            {
                var outputSize = GetScaledDimensions(cpuImage.width, cpuImage.height);
                var conversionParams = new XRCpuImage.ConversionParams
                {
                    inputRect = new RectInt(0, 0, cpuImage.width, cpuImage.height),
                    outputDimensions = outputSize,
                    outputFormat = TextureFormat.RGBA32,
                    transformation = XRCpuImage.Transformation.MirrorY
                };

                var targetTexture = EnsureReusableTexture(outputSize.x, outputSize.y);
                var rawData = targetTexture.GetRawTextureData<byte>();
                cpuImage.Convert(conversionParams, new NativeSlice<byte>(rawData));
                targetTexture.Apply();

                var jpgBytes = targetTexture.EncodeToJPG(jpegQuality);
                snapshot = new PerceptionSnapshot
                {
                    source = "ar_camera_cpu_image",
                    localPixels = targetTexture.GetPixels32(),
                    localSignature = BuildSignature(targetTexture.GetPixels32(), targetTexture.width, targetTexture.height),
                    mimeType = "image/jpeg",
                    timestampUtc = DateTime.UtcNow.ToString("o"),
                    width = targetTexture.width,
                    height = targetTexture.height,
                    imageBase64 = Convert.ToBase64String(jpgBytes)
                };

                ActiveSourceLabel = "AR CPU Image";
                ReadinessLabel = $"{targetTexture.width}x{targetTexture.height}";
                return true;
            }
        }

        private bool EnsureDesktopWebcam()
        {
            if (webcamPaused) return false;
            if (capturePreference == CapturePreferenceMode.ARFoundationPreferred && ArCaptureAvailable())
            {
                return false;
            }

            if (webcamTexture != null)
            {
                if (!webcamTexture.isPlaying)
                {
                    webcamTexture.Play();
                }

                ActiveSourceLabel = "Desktop Webcam";
                ReadinessLabel = webcamTexture.width > 16
                    ? $"{webcamTexture.deviceName} {webcamTexture.width}x{webcamTexture.height}"
                    : "Starting webcam...";
                return true;
            }

            if (WebCamTexture.devices.Length == 0)
            {
                return false;
            }

            var device = WebCamTexture.devices[0];
            if (!string.IsNullOrEmpty(preferredWebcam))
            {
                bool found = false;
                foreach (var candidate in WebCamTexture.devices)
                    if (candidate.name == preferredWebcam) { device = candidate; found = true; break; }
                if (!found) { ReadinessLabel = "Selected webcam disconnected"; return false; }
            }
            webcamTexture = new WebCamTexture(device.name, 640, 480, 15);
            webcamTexture.Play();
            ActiveSourceLabel = "Desktop Webcam";
            ReadinessLabel = "Starting webcam...";
            return true;
        }

        private void RefreshRuntimeLabels()
        {
            if (ShouldUseArCapture())
            {
                ActiveSourceLabel = "AR Camera";
                if (CameraManager != null && CameraManager.subsystem != null)
                {
                    ReadinessLabel = "AR camera available";
                    return;
                }
            }

            if (webcamTexture == null)
            {
                if (WebCamTexture.devices.Length == 0)
                {
                    ActiveSourceLabel = "Unavailable";
                    ReadinessLabel = "No webcam detected";
                }

                return;
            }

            ActiveSourceLabel = "Desktop Webcam";

            if (!webcamTexture.isPlaying)
            {
                ReadinessLabel = "Webcam stopped";
                return;
            }

            if (webcamTexture.width > 16 && webcamTexture.height > 16)
            {
                if (lastWebcamFrameAt < 0f || Time.realtimeSinceStartup - lastWebcamFrameAt > 1.5f)
                {
                    ReadinessLabel = "Waiting for a fresh webcam frame";
                    return;
                }
                ReadinessLabel = $"{webcamTexture.deviceName} {webcamTexture.width}x{webcamTexture.height}";
                return;
            }

            ReadinessLabel = webcamTexture.didUpdateThisFrame
                ? "Webcam warming up..."
                : "Starting webcam...";
        }

        private bool TryCaptureFromDesktopWebcam(out PerceptionSnapshot snapshot)
        {
            TrackWebcamFrame();
            if (webcamTexture == null || webcamTexture.width <= 16)
            {
                snapshot = null;
                ReadinessLabel = "Webcam not ready yet";
                return false;
            }

            if (lastWebcamFrameAt < 0f || Time.realtimeSinceStartup - lastWebcamFrameAt > 1.5f)
            {
                snapshot = null;
                ReadinessLabel = "Webcam frame is stale. Check the camera connection.";
                return false;
            }

            var targetTexture = CanonicalWebcamFrames ? reusableTexture : EnsureReusableTexture(webcamTexture.width, webcamTexture.height);
            if (targetTexture == null) { snapshot = null; return false; }
            if (!CanonicalWebcamFrames)
            {
                targetTexture.SetPixels32(webcamTexture.GetPixels32());
                targetTexture.Apply();
            }

            var jpgBytes = targetTexture.EncodeToJPG(jpegQuality);
            snapshot = new PerceptionSnapshot
            {
                source = "desktop_webcam",
                localPixels = targetTexture.GetPixels32(),
                localSignature = BuildSignature(targetTexture.GetPixels32(), targetTexture.width, targetTexture.height),
                mimeType = "image/jpeg",
                timestampUtc = lastWebcamTimestamp,
                captureFrameId = webcamFrameNumber,
                width = targetTexture.width,
                height = targetTexture.height,
                imageBase64 = Convert.ToBase64String(jpgBytes)
            };

            ActiveSourceLabel = "Desktop Webcam";
            ReadinessLabel = $"{webcamTexture.deviceName} {targetTexture.width}x{targetTexture.height}";
            return true;
        }

        private void RefreshWebcamList()
        {
            var devices = WebCamTexture.devices;
            AvailableWebcamNames = new string[devices.Length];
            for (var index = 0; index < devices.Length; index++)
            {
                AvailableWebcamNames[index] = devices[index].name;
            }
        }

        private Texture2D EnsureReusableTexture(int width, int height)
        {
            if (reusableTexture != null && reusableTexture.width == width && reusableTexture.height == height)
            {
                return reusableTexture;
            }

            if (reusableTexture != null)
            {
                Destroy(reusableTexture);
            }

            reusableTexture = new Texture2D(width, height, TextureFormat.RGBA32, false);
            return reusableTexture;
        }

        public float[] CapturePreviewSignature()
        {
            return TryGetPreviewPixels(out var pixels, out var width, out var height)
                ? BuildSignature(pixels, width, height) : null;
        }

        public static float[] BuildSignature(Color32[] pixels, int width, int height)
        {
            var result = new float[16 * 12 * 3];
            for (int y = 0; y < 12; y++)
                for (int x = 0; x < 16; x++)
                {
                    var pixel = pixels[Mathf.Min(height - 1, (2 * y + 1) * height / 24) * width + Mathf.Min(width - 1, (2 * x + 1) * width / 32)];
                    int i = (y * 16 + x) * 3;
                    result[i] = pixel.r / 255f; result[i + 1] = pixel.g / 255f; result[i + 2] = pixel.b / 255f;
                }
            return result;
        }

        public static float[] BuildRegionSignature(Color32[] pixels, int width, int height, Vector2 center, Vector2 size)
        {
            if (pixels == null || pixels.Length != width * height) return null;
            var region = new Indicators.AnnotationGeometry.Box(center.x-size.x/2, center.y-size.y/2, size.x, size.y);
            var indices = Indicators.AnnotationGeometry.RegionSampleIndices(width, height, region);
            if (indices == null) return null;
            var result = new float[indices.Length*3];
            for (int i = 0; i < indices.Length; i++)
            {
                var pixel = pixels[indices[i]];
                result[i*3] = pixel.r/255f; result[i*3+1] = pixel.g/255f; result[i*3+2] = pixel.b/255f;
            }
            return result;
        }

        public static bool SignaturesMatch(float[] before, float[] after)
        {
            return Indicators.AnnotationGeometry.SignaturesMatch(before, after);
        }

        private Vector2Int GetScaledDimensions(int width, int height)
        {
            var longestEdge = Mathf.Max(width, height);
            if (longestEdge <= maxLongEdge)
            {
                return new Vector2Int(width, height);
            }

            var scale = maxLongEdge / (float)longestEdge;
            return new Vector2Int(
                Mathf.Max(1, Mathf.RoundToInt(width * scale)),
                Mathf.Max(1, Mathf.RoundToInt(height * scale)));
        }
    }
}
