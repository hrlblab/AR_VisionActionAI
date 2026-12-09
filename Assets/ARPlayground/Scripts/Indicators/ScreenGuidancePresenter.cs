using UnityEngine;
using UnityEngine.UI;

namespace ARStarter.Playground.Indicators
{
    // Attach to the actual fitted camera image, not the full Canvas. No file,
    // HTTP, webcam, VideoPlayer or ARFoundation dependency in this presenter.
    public sealed class ScreenGuidancePresenter : MonoBehaviour, IGuidancePresenter
    {
        private GuidancePolygonGraphic graphic;
        private Text caption, targetLabel;
        private RectTransform labelRect;
        private double deadline;
        private GuidancePacket active;
        public bool TargetVisible { get; private set; }
        public bool CueVisible { get; private set; }

        public void Initialize(Font font)
        {
            var overlay = new GameObject("Native Guidance Geometry",typeof(RectTransform),typeof(GuidancePolygonGraphic));
            overlay.transform.SetParent(transform,false);
            graphic = overlay.GetComponent<GuidancePolygonGraphic>();
            Stretch(graphic.rectTransform);
            caption = MakeText("Guidance Status",font,18);
            caption.rectTransform.anchorMin = new Vector2(0,1);
            caption.rectTransform.anchorMax = Vector2.one;
            caption.rectTransform.offsetMin = new Vector2(14,-100);
            caption.rectTransform.offsetMax = new Vector2(-14,-12);
            targetLabel = MakeText("Target Label",font,16);
            labelRect = targetLabel.rectTransform;
            labelRect.anchorMin = labelRect.anchorMax = new Vector2(.5f,.5f);
            labelRect.sizeDelta = new Vector2(280,32);
            targetLabel.alignment = TextAnchor.MiddleCenter;
            Clear();
        }

        public bool Present(GuidancePacket packet, GuidanceFrame frame)
        {
            Clear();
            if (graphic == null || !GuidanceGeometry.Matches(packet,frame,Time.realtimeSinceStartupAsDouble)) return false;
            deadline = frame.Deadline;
            active = packet;
            TargetVisible = GuidanceGeometry.ValidTarget(packet);
            CueVisible = GuidanceGeometry.ValidCue(packet);
            bool inspection = packet.purpose == "inspection";
            bool proposal = packet.purpose == "proposal";
            bool placement = packet.kind == "propose_place" || packet.kind == "contact_surface";
            bool removal = packet.kind == "propose_remove" || packet.kind == "remove_object";
            caption.color = inspection ? new Color(.28f,.83f,.94f) : placement ? new Color(.28f,1,.65f)
                : removal ? new Color(1,.35f,.20f) : proposal ? new Color(1,.57f,.33f) : new Color(1,.94f,.65f);
            caption.text = (placement ? (packet.projectionType == "observed_stud_contact" ? "ALIGN VISIBLE STUDS / REFERENCE TARGET / CONFIRM\n"
                : packet.kind == "propose_place" ? "PLACE / 2D REFERENCE GHOST / CHECK ALIGNMENT\n" : "PLACE / CONTACT REGION\n") + packet.instruction
                : removal ? "REMOVE HIGHLIGHTED PIECE / CONFIRM FIRST\n" + packet.instruction
                : proposal ? "PICKUP ONLY / NOT INSTALLATION POSITION\n" + packet.instruction
                : inspection ? "INSPECTION ONLY / NOT A TASK TARGET\n" + packet.instruction
                : "STATE " + (packet.state < 0 ? "?" : "S" + packet.state)
                + (TargetVisible ? (packet.requiresUserConfirmation ? " / VISUAL CANDIDATE" : " / TRACKED TARGET") : " / HOLD") + "\n" + packet.instruction
                + (TargetVisible ? "" : "\n" + packet.reason));
            if (packet.geometrySource == "current_camera_local_tracking")
                caption.text = "2D TRACK / RECENT PERCEPTION / NOT STEP CONFIRMATION\n" + caption.text;
            caption.enabled = true;
            if (!CueVisible) return false;
            graphic.Display(packet);
            targetLabel.color = caption.color;
            targetLabel.text = packet.label;
            targetLabel.enabled = true;
            PositionLabel();
            // Inspection can be rendered without counting as an admitted task target.
            return TargetVisible;
        }

        private void PositionLabel()
        {
            var rect = graphic.rectTransform.rect;
            float x = 0, y = rect.yMin;
            foreach (var p in active.polygon)
            { var local = GuidanceGeometry.ToLocal(p,rect); x += local.x; y = Mathf.Max(y,local.y); }
            float half = Mathf.Min(140,rect.width*.5f);
            labelRect.sizeDelta = new Vector2(half*2,32);
            labelRect.anchoredPosition = new Vector2(Mathf.Clamp(x/active.polygon.Length,rect.xMin+half,rect.xMax-half),
                Mathf.Clamp(y+28,rect.yMin+16,rect.yMax-16));
            graphic.SetLabelAnchor(labelRect.anchoredPosition-new Vector2(0,16));
        }

        private void LateUpdate()
        {
            if (active == null) return;
            if (Time.realtimeSinceStartupAsDouble >= deadline) Clear();
            else if (CueVisible) PositionLabel();
        }

        public void Clear()
        {
            active = null; TargetVisible = false; CueVisible = false;
            if (graphic != null) graphic.Display(null);
            if (caption != null) caption.enabled = false;
            if (targetLabel != null) targetLabel.enabled = false;
        }
        private void OnDisable() { Clear(); }

        private Text MakeText(string name,Font font,int size)
        {
            var go = new GameObject(name,typeof(RectTransform),typeof(Text),typeof(Outline));
            go.transform.SetParent(transform,false);
            var text = go.GetComponent<Text>();
            text.font = font; text.fontSize = size; text.color = new Color(1,.94f,.65f);
            text.supportRichText = false; text.raycastTarget = false;
            text.horizontalOverflow = HorizontalWrapMode.Wrap;
            text.verticalOverflow = VerticalWrapMode.Truncate;
            var outline = go.GetComponent<Outline>();
            outline.effectColor = Color.black; outline.effectDistance = new Vector2(2,-2);
            return text;
        }
        private static void Stretch(RectTransform rect)
        { rect.anchorMin = Vector2.zero; rect.anchorMax = Vector2.one; rect.offsetMin = rect.offsetMax = Vector2.zero; }
    }
}
