"""Fold common ASR traditional characters for control routing, not translation."""
_FOLD = str.maketrans(dict(zip(
    '開啟錄製預覽協議結範儲換選擇確認檢當暫繼續顯計劃驟銷刪錯誤綠藍紅個語幫為這請觀畫識別對點與進後將從復導說稱狀態單視訊',
    '开启录制预览协议结范储换选择确认检当暂继续显计划骤销删错误绿蓝红个语帮为这请观画识别对点与进后将从复导说称状态单视讯')))


def normalize(text):
    return text.translate(_FOLD)
