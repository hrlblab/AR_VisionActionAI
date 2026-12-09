using System;
using UnityEngine;

namespace ARStarter.Playground.Indicators
{
    [Serializable] public struct GuidancePoint { public float x, y; }

    [Serializable] public sealed class GuidancePacket
    {
        public int schemaVersion, frameId, evidenceFrameId, state;
        public string streamId, protocolId, imageSha256, coordinateSpace;
        public string instruction, kind, label, reason;
        public string purpose;
        public string projectionType;
        public string geometrySource;
        public int semanticFrameId;
        public bool taskTargetVerified;
        public bool requiresUserConfirmation, canAdvanceStep;
        public bool visible, physicalCompletion;
        public GuidancePoint[] polygon;
        public GuidancePoint[] studCenters;
    }

    // Context is supplied by the image transport, not taken on trust from the
    // indicator. Deadline has already been mapped into Unity's monotonic clock.
    public struct GuidanceFrame
    {
        public string StreamId, ProtocolId, ImageSha256;
        public int FrameId;
        public double Deadline;
    }

    public interface IGuidancePresenter
    {
        bool Present(GuidancePacket packet, GuidanceFrame frame);
        void Clear();
    }

    // Device adapter extension point only. Implementations must look up capture
    // pose/calibration and tracked depth for this stream/frame, never use a
    // guessed constant depth or raycast an old image against a new camera pose.
    public interface IWorldGuidanceResolver
    {
        bool TryResolve(GuidancePacket packet, out Pose worldPose);
    }

    public static class GuidanceGeometry
    {
        public static Vector2 ToLocal(GuidancePoint point, Rect imageRect)
        {
            return new Vector2(imageRect.xMin + point.x * imageRect.width,
                imageRect.yMax - point.y * imageRect.height);
        }

        public static bool Matches(GuidancePacket p, GuidanceFrame frame, double now)
        {
            return p != null && p.schemaVersion == 1
                && p.coordinateSpace == "image-normalized-top-left"
                && !string.IsNullOrEmpty(frame.StreamId) && p.streamId == frame.StreamId
                && !string.IsNullOrEmpty(frame.ProtocolId) && p.protocolId == frame.ProtocolId
                && !string.IsNullOrEmpty(frame.ImageSha256) && p.imageSha256 == frame.ImageSha256
                && p.frameId == frame.FrameId && p.frameId >= 0
                && p.evidenceFrameId >= -1 && p.evidenceFrameId <= p.frameId
                && !double.IsNaN(now) && !double.IsInfinity(now)
                && !double.IsInfinity(frame.Deadline) && frame.Deadline > now
                && (string.IsNullOrEmpty(p.purpose) || p.purpose == "operation" || p.purpose == "inspection" || p.purpose == "proposal")
                && !((p.purpose == "inspection" || p.purpose == "proposal") && (p.taskTargetVerified || p.canAdvanceStep))
                && !p.physicalCompletion;
        }

        public static bool ValidTarget(GuidancePacket p)
        {
            return p != null && (string.IsNullOrEmpty(p.purpose) || p.purpose == "operation")
                && (p.kind == "remove_object" || p.kind == "contact_surface") && ValidPolygon(p);
        }

        public static bool ValidCue(GuidancePacket p)
        {
            if (ValidTarget(p)) return true;
            if (p != null && p.purpose == "proposal")
                return !p.taskTargetVerified && !p.canAdvanceStep && p.requiresUserConfirmation
                    && p.evidenceFrameId == p.frameId
                    && (p.kind == "propose_remove" || p.kind == "propose_pickup"
                        || p.kind == "propose_place" && (p.projectionType == "reference_silhouette_2d"
                            || p.projectionType == "observed_stud_contact" && ValidStuds(p))) && ValidPolygon(p);
            return p != null && p.purpose == "inspection" && !p.taskTargetVerified
                && p.evidenceFrameId == p.frameId
                && (p.kind == "inspect_identity" || p.kind == "clear_view"
                    || p.kind == "hold_still" || p.kind == "inspect_connection") && ValidPolygon(p);
        }

        private static bool ValidStuds(GuidancePacket p)
        {
            if (!ValidPolygon(p) || p.studCenters == null || p.studCenters.Length != 4) return false;
            for (int k = 0; k < p.studCenters.Length; k++)
            {
                var c = p.studCenters[k];
                if (!(c.x >= 0 && c.x <= 1 && c.y >= 0 && c.y <= 1)) return false;
                for (int j = 0; j < k; j++)
                    if (new Vector2(c.x-p.studCenters[j].x,c.y-p.studCenters[j].y).sqrMagnitude < 1e-10f) return false;
                float sign = 0;
                for (int i = 0; i < p.polygon.Length; i++)
                {
                    var a = p.polygon[i]; var b = p.polygon[(i+1)%p.polygon.Length];
                    float cross = (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
                    if (Mathf.Abs(cross) < 1e-7f) continue;
                    if (sign != 0 && sign != Mathf.Sign(cross)) return false;
                    sign = Mathf.Sign(cross);
                }
            }
            return true;
        }

        private static bool ValidPolygon(GuidancePacket p)
        {
            if (p == null || !p.visible || p.evidenceFrameId < 0
                || p.polygon == null || p.polygon.Length < 3 || p.polygon.Length > 128) return false;
            foreach (var v in p.polygon)
                if (!(v.x >= 0 && v.x <= 1 && v.y >= 0 && v.y <= 1)) return false;
            // Convex hulls only: fan fill must not silently fill a self-intersection.
            float area = 0, sign = 0;
            for (int i = 0; i < p.polygon.Length; i++)
            {
                Vector2 a = new Vector2(p.polygon[i].x, p.polygon[i].y);
                var next = p.polygon[(i + 1) % p.polygon.Length];
                Vector2 b = new Vector2(next.x, next.y);
                if ((b-a).sqrMagnitude < 1e-12f) return false;
                area += a.x*b.y-b.x*a.y;
                for (int j = 0; j < p.polygon.Length; j++)
                {
                    var c = p.polygon[j];
                    float cross = (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
                    if (Mathf.Abs(cross) < 1e-7f) continue;
                    if (sign != 0 && Mathf.Sign(cross) != sign) return false;
                    sign = Mathf.Sign(cross);
                }
            }
            return Mathf.Abs(area) > 1e-6f;
        }
    }
}
