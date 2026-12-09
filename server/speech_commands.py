"""Conservative dispatch of finalized speech, never partial hypotheses."""
import re
import time


def command_for(text: str) -> str:
    normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if re.search(r"\b(dont|not|never|cancel)\b", normalized) or any(
        x in normalized for x in ("不要", "别", "不", "取消")
    ):
        return ""
    if any(x in normalized for x in ("停止跟踪", "停止追踪", "暂停跟踪", "stop tracking", "pause tracking")):
        return "stop tracking"
    matches = []
    for command, aliases in (
        ("clear indicators", ("清除指示", "清空提示", "clear indicators")),
        ("show target box", ("显示目标框", "显示框", "show target box", "show box")),
        ("show warning", ("显示警告", "显示告警", "show warning", "show alert")),
        ("show hint", ("显示提示", "下一步怎么", "show hint", "what is next")),
        ("start pour over", ("开始手冲", "做手冲", "start pour over", "make pour over")),
        ("start drip machine", ("开始咖啡机", "用咖啡机", "start drip machine", "use a coffee maker")),
        ("report completion", ("已经", "完成了", "放好了", "i have", "finished", "done")),
    ):
        if any(alias in normalized for alias in aliases):
            matches.append(command)
    return matches[0] if len(matches) == 1 else ""


class CommandGate:
    def __init__(self):
        self.previous = ""
        self.previous_at = -100.0

    def accept(self, text, now=None):
        command = command_for(text)
        now = time.monotonic() if now is None else now
        if command and command == self.previous and now - self.previous_at < 2.5:
            return ""
        if command:
            self.previous, self.previous_at = command, now
        return command

    def accept_text(self, text, now=None):
        """Preserve negations and arbitrary utterances for the model, deduplicate finals."""
        text = text.strip()
        normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
        now = time.monotonic() if now is None else now
        if not normalized or (normalized == self.previous and now - self.previous_at < 2.5):
            return ""
        self.previous, self.previous_at = normalized, now
        return text
