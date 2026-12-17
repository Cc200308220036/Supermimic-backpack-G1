"""从工作区根目录运行，用正式坐标入口和闭环仿真测量高位 A480。"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from importlib import import_module
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import io
import json

from button_deployment import __main__ as button

SIM = import_module("runs.a483-first-frame-20261206.align_sim")
from evaluation import wall_buttons  # 在创建计算进程前载入接触判定模块

OUT = Path(__file__).resolve().parent
POSE = button.read_standing_pose(OUT / "measured-pose.json")
CENTER = (.430, -.060, .5498)
XS = (.35, .39, .43, .47, .51)
YS = (-.18, -.12, -.06, 0., .06)
ZS = (.50, .5498, .60)


def attempt(point):
    package = button.a483.A483Package(button.BUNDLE, button.LIMITS)
    row = dict(xyz=list(point))
    stage = "坐标解算"
    try:
        source, clip, aim = button.prepare(package, point, measurement_pose=POSE)
        row.update(reference=source.stem, ik_error_mm=aim["maximum_press_error_m"] * 1000)
        if source != button.HIGH_A480:
            return dict(row, status="选中其他动作")
        if not aim["within_tilt_limit"]:
            return dict(row, status="参考倾角超限")
        stage = "闭环仿真"
        with redirect_stdout(io.StringIO()):
            report = SIM.run(model_path=button.MODEL, prepared=(package, source, clip, aim),
                             measurement_pose=POSE)
        b = report["button"]
        stand = report["end_result"]["continuous_standing_s"]
        if b["wrong_contact"]:
            status = "接触位置或时段错误"
        elif b["trigger_s"] is None:
            status = "按压未触发"
        elif not b["released"]:
            status = "未回弹"
        elif stand < 3:
            status = "站稳时间不足"
        else:
            status = "通过"
        assert (status == "通过") == bool(b["success"] and stand >= 3)
        return dict(row, status=status, peak_mm=b["peak_travel_mm"], wall_N=b["peak_wall_force_n"],
                    right_force_N=b["peak_right_force_n"], trigger_s=b["trigger_s"],
                    released=b["released"], stand_s=stand)
    except (ValueError, RuntimeError) as error:
        return dict(row, status=stage+"未通过", reason=str(error))


def run(points):
    dest = OUT / "samples.jsonl"
    known = {tuple(r["xyz"]):r for r in map(json.loads,dest.open())} if dest.exists() else {}
    todo = sorted(set(points) - known.keys())
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context("fork")) as pool, dest.open("a") as stream:
        for job in as_completed([pool.submit(attempt, p) for p in todo]):
            row = job.result()
            stream.write(json.dumps(row, ensure_ascii=False,allow_nan=False)+"\n")
            stream.flush()
            known[tuple(row["xyz"])] = row
    return known


def coordinate(axis, value):
    point=list(CENTER)
    point[axis]=round(float(value),5)
    return tuple(point)


def classification(row):
    if row["status"] != "通过":
        return "未通过"
    if row["wall_N"] > 0:
        return "通过且碰墙"
    return "通过且墙板接触力为零"


if __name__ == "__main__":
    points = list(product(XS,YS,ZS))
    for axis,values in enumerate(((.23,.27,.31,.55,.59),(-.30,-.24,.12,.18,.24),(.44,.46,.48,.52,.54,.56,.58,.62,.64,.68,.72))):
        points.extend(coordinate(axis,v) for v in values)
    # 在常用坐标附近补三轴同时变化的点，并在三个高度补测较密的水平坐标。
    points.extend(product((.42, .43, .44), (-.08, -.06, -.04), (.5398, .5498, .5598)))
    points.extend(product((.41, .45), (-.09, -.03), ZS))
    points.extend(product((.40, .43, .47), (-.06, .06, .15), (.46, .68)))
    rows = run(points)
    for _ in range(6):
        extra = set()
        for axis in range(3):
            line = sorted((p[axis], r) for p, r in rows.items() if p == coordinate(axis, p[axis]))
            for (a, left), (b, right) in zip(line, line[1:]):
                if b - a <= .00501:
                    continue
                if classification(left) != classification(right):
                    extra.add(coordinate(axis, (a+b)/2))
        if not extra:
            break
        rows = run(extra)
    # 将三个单轴无墙板接触通过端点组成八个角，检查三轴同时接近边缘的情况。
    endpoints = []
    for axis in range(3):
        values = [p[axis] for p, row in rows.items()
                  if p == coordinate(axis, p[axis]) and classification(row) == "通过且墙板接触力为零"]
        endpoints.append((min(values), max(values)))
    rows = run(product(*endpoints))
    print("已测坐标数量", len(rows))
