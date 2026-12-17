"""现场人员确认支撑后，把控制交还给宇树官方运控。"""

from time import monotonic_ns, sleep

from .robot_standing import MAX_AGE_NS


VENDOR_MODE = "ai"


def _read_mode(switcher):
    code, status = switcher.CheckMode()
    mode = status.get("name") if code == 0 and isinstance(status, dict) else None
    if not isinstance(mode, str):
        mode = None
    return code, mode


def restore_vendor_control(observer, switcher):
    code, mode = _read_mode(switcher)
    if code in (3102, 3104):
        code, mode = _read_mode(switcher)
    if code != 0:
        raise RuntimeError(f"查询官方运控模式返回 {code}，请现场核对。")
    if mode is None:
        raise RuntimeError("官方运控查询应答缺少有效的模式名，请现场核对。")
    if mode == VENDOR_MODE:
        return "当前官方运控模式为 ai。"
    if mode:
        raise RuntimeError(f"当前官方运控模式为 {mode}，请现场核对。")

    # 留出一段时间接收关节反馈、遥控器状态和残留的电机指令。
    sleep(MAX_AGE_NS / 1e9)
    state, _, publishers = observer.latest()
    now = monotonic_ns()
    if state is None or now - state.freshness_ns >= MAX_AGE_NS:
        raise RuntimeError("最近 40 毫秒未收到有效的 G1 反馈，请检查通信。")
    if any(now - received < MAX_AGE_NS for received in publishers.values()):
        raise RuntimeError("仍有发布者控制电机，请先结束前一次实验。")
    if observer.damping_requested():
        raise RuntimeError("收到遥控器阻尼请求，请现场接手。")

    select_code, _ = switcher.SelectMode(VENDOR_MODE)
    for attempt in range(3):
        if attempt:
            sleep(1.0)
        code, mode = _read_mode(switcher)
        if mode == VENDOR_MODE:
            return "已确认官方运控模式恢复为 ai。"
        if mode:
            break
    raise RuntimeError(
        f"未确认官方运控恢复为 ai，切换返回 {select_code}，"
        f"最后查询返回 {code}，模式为 {mode!r}。请现场核对。"
    )
