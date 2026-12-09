using System;
using System.Collections.Generic;

namespace ARStarter.Playground.Indicators
{
    // Pure geometry shared by the renderer and deterministic regression tests.
    public static class AnnotationGeometry
    {
        public readonly struct Box
        {
            public readonly float X, Y, Width, Height;
            public Box(float x, float y, float width, float height) { X = x; Y = y; Width = width; Height = height; }
            public float Right => X + Width;
            public float Top => Y + Height;
        }

        public static float Intersection(Box a, Box b) =>
            Math.Max(0, Math.Min(a.Right, b.Right) - Math.Max(a.X, b.X)) *
            Math.Max(0, Math.Min(a.Top, b.Top) - Math.Max(a.Y, b.Y));

        public static Box PlaceLabel(Box target, Box bounds, IList<Box> occupied)
        {
            float w = Math.Max(1, Math.Min(260, bounds.Width - 16)), h = Math.Max(1, Math.Min(56, bounds.Height - 16));
            var candidates = new[] {
                new Box(target.X + (target.Width-w)/2, target.Top+12, w, h),
                new Box(target.X + (target.Width-w)/2, target.Y-h-12, w, h),
                new Box(target.Right+12, target.Y + (target.Height-h)/2, w, h),
                new Box(target.X-w-12, target.Y + (target.Height-h)/2, w, h),
                new Box(target.X + (target.Width-w)/2, target.Top+h+24, w, h),
                new Box(target.X + (target.Width-w)/2, target.Y-2*h-24, w, h)
            };
            Box best = default; float bestScore = float.MaxValue;
            for (int i = 0; i < candidates.Length; i++)
            {
                var c = candidates[i];
                var clamped = new Box(Math.Max(bounds.X+8, Math.Min(bounds.Right-w-8, c.X)),
                    Math.Max(bounds.Y+8, Math.Min(bounds.Top-h-8, c.Y)), w, h);
                float score = Intersection(clamped, target) + i;
                foreach (var other in occupied) score += Intersection(clamped, other) * 4;
                if (score < bestScore) { best = clamped; bestScore = score; }
            }
            return best;
        }

        public static int[] RegionSampleIndices(int width, int height, Box region)
        {
            if (width <= 0 || height <= 0 || !Finite(region.X) || !Finite(region.Y) ||
                !Finite(region.Width) || !Finite(region.Height) || region.Width <= 0 || region.Height <= 0) return null;
            var result = new int[24*24];
            for (int y = 0; y < 24; y++) for (int x = 0; x < 24; x++)
            {
                int px = (int)Math.Floor((region.X + (x+.5f)*region.Width/24)*width);
                int py = (int)Math.Floor((region.Y + (y+.5f)*region.Height/24)*height);
                result[y*24+x] = Math.Max(0, Math.Min(height-1, py))*width + Math.Max(0, Math.Min(width-1, px));
            }
            return result;
        }

        public static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

        public static Box[] FrameEdges(float width, float height, float thickness)
        {
            if (!Finite(width) || !Finite(height) || !Finite(thickness) || width <= 0 || height <= 0 || thickness <= 0)
                return Array.Empty<Box>();
            float t = Math.Min(thickness, Math.Min(width, height) / 2);
            return new[] {
                new Box(-width/2, height/2-t, width, t),
                new Box(-width/2, -height/2, width, t),
                new Box(-width/2, -height/2+t, t, height-2*t),
                new Box(width/2-t, -height/2+t, t, height-2*t)
            };
        }

        // Compensate only a small, shared brightness shift, never independent channel/color changes.
        public static bool SignaturesMatch(float[] before, float[] after)
        {
            if (before == null || after == null || before.Length == 0 || before.Length != after.Length) return false;
            double shift = 0;
            for (int i = 0; i < before.Length; i++)
            {
                if (!Finite(before[i]) || !Finite(after[i])) return false;
                shift += after[i] - before[i];
            }
            shift = Math.Max(-.08, Math.Min(.08, shift / before.Length));
            double sum = 0;
            int changed = 0;
            for (int i = 0; i < before.Length; i++)
            {
                double delta = Math.Abs(after[i] - before[i] - shift);
                sum += delta;
                if (delta > .25) changed++;
            }
            return sum / before.Length < .055 && changed < before.Length / 20;
        }
    }
}
