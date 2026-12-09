"""Speech control routing without importing the unrelated legacy agent server."""
import re
from agent.command_text import normalize


def quick_control(text):
    text = normalize(text)
    clean = re.sub(r"[.!?。！？,，]", "", text.lower()).strip()
    if re.fullmatch(r"(?:please )?(?:what should i do in the current step|what is the current step|show (?:the )?current step)(?: do not change the task)?", clean):
        return 'hint'
    groups = {
        "stop": ("stop tracking", "pause tracking", "停止跟踪", "停止追踪", "暂停跟踪", "暂停指导", "停止指导", "pause guidance", "stop guidance"),
        "clear": ("clear indicators", "清除指示器", "清除指示", "清空提示"),
        "confirm": ("confirm step", "确认完成", "确认这一步完成"),
        "hint": ("show hint", "显示提示", "当前步骤", "这一步怎么做", "当前步骤是什么"),
        "box": ("show target box", "show box", "显示目标框"),
        "warning": ("show warning", "显示警告"),
    }
    for key, aliases in groups.items():
        if clean in aliases or clean.removeprefix("请") in aliases:
            return key
    return ""
