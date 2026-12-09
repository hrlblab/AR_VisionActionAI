using System.Text;

namespace ARStarter.Playground.Client
{
    public enum LegoVoiceAction { Unknown, Start, Stop, Reference, Status, Hint, Hide, Show, MicOff }

    // Deliberately bounded local controls, not a free-form planner. Matching the
    // entire finalized utterance avoids executing negations or compound requests.
    public static class LegoVoiceCommands
    {
        public static LegoVoiceAction Parse(string text)
        {
            var normalized = new StringBuilder();
            foreach (char c in (text ?? "").ToLowerInvariant())
                if (!char.IsPunctuation(c) && !char.IsWhiteSpace(c)) normalized.Append(c);
            switch (normalized.ToString())
            {
                case "开始指导": case "开始乐高指导": case "开始拆解":
                case "startguidance": case "startlegoguidance": case "startdeconstruction": return LegoVoiceAction.Start;
                case "停止指导": case "停止乐高指导": case "停止拆解":
                case "stopguidance": case "stoplegoguidance": case "stopdeconstruction": return LegoVoiceAction.Stop;
                case "播放示范": case "播放演示": case "播放参考视频":
                case "playreference": case "playdemo": case "showdemo": return LegoVoiceAction.Reference;
                case "当前状态": case "查询状态": case "现在什么状态":
                case "currentstatus": case "whatisthestatus": case "status": return LegoVoiceAction.Status;
                case "下一步": case "下一步是什么": case "下一步怎么做":
                case "whatisnext": case "whatisthenextstep": case "nextstep": return LegoVoiceAction.Hint;
                case "隐藏指示": case "隐藏提示": case "hideindicators": return LegoVoiceAction.Hide;
                case "显示指示": case "显示提示": case "showindicators": return LegoVoiceAction.Show;
                case "关闭麦克风": case "停止监听":
                case "microphoneoff": case "stoplistening": case "turnoffmicrophone": return LegoVoiceAction.MicOff;
                default: return LegoVoiceAction.Unknown;
            }
        }
    }
}
