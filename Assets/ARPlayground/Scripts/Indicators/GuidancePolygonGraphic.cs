using UnityEngine;
using UnityEngine.UI;

namespace ARStarter.Playground.Indicators
{
    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class GuidancePolygonGraphic : MaskableGraphic
    {
        private GuidancePacket packet;
        private Vector2 labelAnchor;
        public void SetLabelAnchor(Vector2 value)
        { if (labelAnchor == value) return; labelAnchor = value; SetVerticesDirty(); }
        public void Display(GuidancePacket value)
        { packet = GuidanceGeometry.ValidCue(value) ? value : null; raycastTarget = false; SetVerticesDirty(); }

        protected override void OnPopulateMesh(VertexHelper vh)
        {
            vh.Clear();
            if (packet == null) return;
            var points = new Vector2[packet.polygon.Length];
            Vector2 center = Vector2.zero;
            for (int i = 0; i < points.Length; i++)
            { points[i] = GuidanceGeometry.ToLocal(packet.polygon[i],rectTransform.rect); center += points[i]; }
            center /= points.Length;
            bool inspection = packet.purpose == "inspection";
            bool proposal = packet.purpose == "proposal";
            bool placement = packet.kind == "propose_place" || packet.kind == "contact_surface";
            bool removal = packet.kind == "propose_remove" || packet.kind == "remove_object";
            Color yellow = inspection ? new Color(.28f,.83f,.94f,1) : placement ? new Color(.28f,1,.65f,1)
                : removal ? new Color(1,.35f,.20f,1) : proposal ? new Color(1,.57f,.33f,1) : new Color(1,.83f,.16f,1);
            Color fill = yellow; fill.a = inspection ? .07f : placement ? .16f : .24f;
            for (int i = 0; i < points.Length; i++)
                vh.AddVert(points[i],fill,Vector2.zero);
            for (int i = 1; i < points.Length-1; i++) vh.AddTriangle(0,i,i+1);
            for (int i = 0; i < points.Length; i++)
            {
                var a = points[i]; var b = points[(i+1)%points.Length];
                Line(vh,a,b,7,new Color(0,0,0,.9f)); Line(vh,a,b,3,yellow);
            }
            if (placement)
            {
                // Clipped hatch distinguishes a destination ghost from a solid
                // detected object; it does not imply recovered 3D depth.
                float lo = float.MaxValue, hi = float.MinValue;
                foreach (var p in points) { lo = Mathf.Min(lo,p.x+p.y); hi = Mathf.Max(hi,p.x+p.y); }
                float spacing = Mathf.Max(16,(hi-lo)/35);
                for (float level = lo+spacing; level < hi; level += spacing)
                {
                    Vector2 first = Vector2.zero, last = Vector2.zero; int hits = 0;
                    for (int i = 0; i < points.Length; i++)
                    {
                        var a = points[i]; var b = points[(i+1)%points.Length];
                        float delta = b.x+b.y-a.x-a.y;
                        if (Mathf.Abs(delta)<.0001f) continue;
                        float t = (level-a.x-a.y)/delta;
                        if (t < 0 || t >= 1) continue;
                        if (hits++ == 0) first = Vector2.Lerp(a,b,t); else last = Vector2.Lerp(a,b,t);
                    }
                    if (hits >= 2) Line(vh,first,last,1,new Color(yellow.r,yellow.g,yellow.b,.5f));
                }
                Line(vh,center-new Vector2(9,0),center+new Vector2(9,0),3,yellow);
                Line(vh,center-new Vector2(0,9),center+new Vector2(0,9),3,yellow);
                if (packet.projectionType == "observed_stud_contact")
                {
                    float pitch = float.MaxValue;
                    for (int i = 0; i < packet.studCenters.Length; i++)
                        for (int j = i+1; j < packet.studCenters.Length; j++)
                            pitch = Mathf.Min(pitch,Vector2.Distance(GuidanceGeometry.ToLocal(packet.studCenters[i],rectTransform.rect),
                                GuidanceGeometry.ToLocal(packet.studCenters[j],rectTransform.rect)));
                    float radius = Mathf.Clamp(pitch*.23f,3,18);
                    foreach (var stud in packet.studCenters)
                    {
                        var c = GuidanceGeometry.ToLocal(stud,rectTransform.rect);
                        for (int i = 0; i < 24; i++)
                        {
                            float a = i*Mathf.PI/12, b = (i+1)*Mathf.PI/12;
                            var rimStart = c+new Vector2(Mathf.Cos(a),Mathf.Sin(a))*radius;
                            var rimEnd = c+new Vector2(Mathf.Cos(b),Mathf.Sin(b))*radius;
                            Line(vh,rimStart,rimEnd,5,Color.black); Line(vh,rimStart,rimEnd,2,yellow);
                        }
                    }
                }
            }
            if (inspection || proposal || removal || placement)
            {
                Vector2 edge = points[0];
                foreach (var point in points)
                    if ((point-labelAnchor).sqrMagnitude < (edge-labelAnchor).sqrMagnitude) edge = point;
                Line(vh,labelAnchor,edge,6,Color.black);
                Line(vh,labelAnchor,edge,2,yellow);
                // A leader, not a removal arrow or a physical motion vector.
                return;
            }
            var rect = rectTransform.rect;
            // Screen-space cue, NOT an inferred physical removal direction.
            Vector2 end = center;
            Vector2 start = new Vector2(center.x,Mathf.Min(rect.yMax-18,center.y+65));
            if (start.y-end.y < 25) start = new Vector2(center.x,Mathf.Max(rect.yMin+18,center.y-65));
            Vector2 direction = (end-start).normalized;
            Vector2 normal = new Vector2(-direction.y,direction.x);
            foreach (float thickness in new[] { 8f, 3f })
            {
                Color tint = thickness > 4 ? Color.black : yellow;
                Line(vh,start,end,thickness,tint);
                Line(vh,end,end-direction*14+normal*8,thickness,tint);
                Line(vh,end,end-direction*14-normal*8,thickness,tint);
            }
        }

        private static void Line(VertexHelper vh,Vector2 a,Vector2 b,float width,Color tint)
        {
            Vector2 d = (b-a).normalized;
            Vector2 n = new Vector2(-d.y,d.x)*width*.5f;
            int k = vh.currentVertCount;
            vh.AddVert(a-n,tint,Vector2.zero); vh.AddVert(a+n,tint,Vector2.zero);
            vh.AddVert(b+n,tint,Vector2.zero); vh.AddVert(b-n,tint,Vector2.zero);
            vh.AddTriangle(k,k+1,k+2); vh.AddTriangle(k,k+2,k+3);
        }
    }
}
