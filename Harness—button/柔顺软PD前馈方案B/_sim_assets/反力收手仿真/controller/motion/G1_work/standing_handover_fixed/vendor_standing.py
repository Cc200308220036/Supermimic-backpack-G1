"""现场人员确认支撑后，把控制交还给宇树官方运控。"""

from time import monotonic_ns

from .robot_standing import MAX_AGE_NS


VENDOR_MODE = "ai"


def restore_vendor_control(observer, switcher, package, record):
    code, status = switcher.CheckMode()
    if code != 0 or status is None:
        raise RuntimeError(f"查询官方运控模式返回 {code}，请现场核对。")
    mode = status["name"]
    if mode == VENDOR_MODE:
        record(event="official_service_already_selected", mode=mode)
        return "当前官方运控模式为 ai。请用官方遥控器完成锁定站立。"
    if mode:
        raise RuntimeError(f"当前官方运控模式为 {mode}，请现场核对。")

    state, _, publishers = observer.latest()
    package.validate_stationary(state, require_enabled=False)
    if any(monotonic_ns() - received < MAX_AGE_NS for received in publishers.values()):
        raise RuntimeError("仍有发布者控制电机，请先结束前一次实验。")
    if observer.damping_requested():
        raise RuntimeError("收到遥控器阻尼请求，请现场接手。")

    code, _ = switcher.SelectMode(VENDOR_MODE)
    record(event="restore_service_result", code=code, mode=VENDOR_MODE)
    if code == 0:
        return "已收到官方运控切换应答。请用官方遥控器完成锁定站立。"
    if code == 3104:
        return "已发送官方运控切换请求，应答超时（3104）。请用遥控器确认控制已恢复，再完成锁定站立。"
    raise RuntimeError(f"恢复官方运控返回 {code}，请现场核对。")
