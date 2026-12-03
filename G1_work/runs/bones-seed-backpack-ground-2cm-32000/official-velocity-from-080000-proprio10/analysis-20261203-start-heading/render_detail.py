"""将已有逐帧姿态重绘为正面、侧面四分之一速度录像。"""
import json
import subprocess
import numpy as np
import mujoco
from PIL import Image, ImageDraw
from analyze_assets import OUT, EXPERIMENT, gait, heading
import record


class View:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=430, width=480)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0
        self.option.geomgroup[3:] = 0
        self.cam = mujoco.MjvCamera()

    def frame(self, q, front):
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        self.cam.lookat[:] = [q[0], q[1], .82]
        self.cam.azimuth = np.degrees(heading(q[3:7])) + (180 if front else 90)
        self.cam.elevation = -4
        self.cam.distance = 2.15
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.option)
        return Image.fromarray(self.renderer.render())


def canvas(view, rows, elapsed, label):
    img = Image.new("RGB", (960, 1040), "#14242d")
    dr = ImageDraw.Draw(img)
    dr.text((16,8), label, font=record.font(24,True), fill="white")
    dr.text((944,12), f"相对指令 {elapsed:.2f} 秒 · ¼ 速度", anchor="rt", font=record.font(19), fill="#becdd3")
    for j, (name, q, info) in enumerate(rows):
        y = 48+j*490
        dr.text((16,y), name, font=record.font(21,True), fill="#ffc68e" if j==0 else "#b8e5cf")
        dr.text((16,y+29), info, font=record.font(18), fill="white")
        img.paste(view.frame(q,True),(0,y+57))
        img.paste(view.frame(q,False),(480,y+57))
        dr.text((18,y+64),"正面",font=record.font(17),fill="white")
        dr.text((498,y+64),"侧面",font=record.font(17),fill="white")
    return img


def main():
    model, c, _ = gait.scene()
    view = View(model)
    raw = np.load(EXPERIMENT / "navigation-heading-10000/evaluation/step-010000-replay.npz")
    demo = np.load(OUT / "matched-demonstrations.npz")
    meta = json.loads((OUT / "matched-demonstrations.json").read_text())
    goals, _ = gait.navigation()
    previous = np.load(EXPERIMENT / "navigation-mixed-50000/evaluation-20261203/step-050000-replay.npz")
    cases = [("standing_start",75,"静止起步：0 → 0.30 米/秒"),
             ("walking_acceleration",275,"行走变速：0.30 → 0.75 米/秒"),
             ("fast_acceleration",725,"行走变速：1.25 → 2.00 米/秒")]
    try:
        for label,start,title in cases:
            path = OUT / (label+"-front-side.mp4")
            proc = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                "-s","960x1040","-r","25","-i","-","-an","-c:v","libx264","-preset","veryfast",
                "-threads","2","-crf","18","-pix_fmt","yuv420p",str(path)],stdin=subprocess.PIPE)
            frames = []
            for i in range(51):
                k = start+i
                actual = raw["velocity"][max(0,k-10):k].mean(0)
                command = goals[max(0,k-1),0]
                rows = [("最新 1 万轮",raw["qpos"][k],f"录像时间 {k*.02:.2f}s　指令 {command:.2f}　实速 {actual[0]:.2f} m/s")]
                if label == "fast_acceleration":
                    v=previous["velocity"][max(0,k-10):k,0].mean()
                    rows.append(("上轮 5 万轮，同站姿与指令",previous["qpos"][k],f"录像时间 {k*.02:.2f}s　指令 {command:.2f}　实速 {v:.2f} m/s"))
                else:
                    row = next(r for r in meta if r["case"]==label and r["rank"]==0)
                    v=np.interp(i*.02,row["sampled_time_s"],np.array(row["reference_twist"])[:,0])
                    rows.append(("相近实速的动作示范",demo[label+"_0_qpos"][i],f"示范实速约 {v:.2f} m/s　速度曲线误差 {row['speed_rmse']:.3f} m/s"))
                img = canvas(view,rows,i*.02,title)
                # 50 Hz 的每帧写两次，以 25 fps 播放。
                proc.stdin.write(img.tobytes());proc.stdin.write(img.tobytes())
                if i in [0,10,25,50]:
                    img.save(OUT / f"{label}-{i:02}.jpg")
                    frames.append(img.resize((480,520)))
            proc.stdin.close()
            assert proc.wait()==0
            sheet=Image.new("RGB",(1920,520))
            for i,img in enumerate(frames): sheet.paste(img,(i*480,0))
            sheet.save(OUT/(label+"-sheet.jpg"))
            print(path.name,flush=True)
    finally:
        view.renderer.close()


if __name__ == "__main__":
    main()
