"""Sped-up demo video from Gazebo camera recordings (gz_rmf_episode.sh RECORD=dir), minimal text.

python scripts/demo3d/compose_gazebo.py out.mp4 --ep frames_dir:episode.npz:label [--ep ...]
    [--speed 8] [--fps 30] [--width 1920] [--legend] [--tmax 150] [--intro "one line" --intro-s 3]

One --ep: full frame. Two: stacked (top, bottom), each at --width. Per panel: its label and a
live "k/N on goal" counter (robots within 0.3 m of their goals at that moment; green with a
tick once all are parked together = the episode's success time, red "stuck" if it ended
without). Speed badge bottom right; optional legend for the other vendor's robot.
Intro (--intro): the first frame held for --intro-s seconds, dimmed, with the one-line setup and
each other-vendor robot circled and labelled (its pose projected through the recorded camera).
"""
import json
import math
import argparse
import glob
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
WHITE, GREY, GREEN, RED, ORANGE = (245, 247, 250), (200, 205, 212), (87, 210, 140), (240, 90, 110), (255, 120, 20)


class Ep:
    def __init__(self, spec, tol):
        d, npz, self.label = spec.split(":", 2)
        self.files = sorted(glob.glob(os.path.join(d, "f_*.jpg")))
        st = np.load(os.path.join(d, "stamps.npy"))
        z = np.load(npz, allow_pickle=True)
        self.stamps = st - float(z["t0_abs"])                  # episode time of each frame
        self.t = z["t"]
        self.on = np.linalg.norm(z["pos"] - z["goals"][None, :, :2], axis=-1) < tol   # (T, N)
        self.N = self.on.shape[1]
        ts = float(z["t_success"]) if "t_success" in z else np.nan
        self.t_success = None if np.isnan(ts) else ts
        self.t_end = float(self.t[-1])
        self.cam = json.load(open(d.rstrip("/") + ".cam.json"))
        self.foreign = json.loads(str(z["meta"])).get("foreign", [])
        self.pos0 = z["pos"][0]

    def project(self, p, W=1920, H=1080):
        """World (x, y, 0.1) -> pixel in the camera image (Gazebo camera: looks along +x,
        pose = Rz(yaw) Ry(pitch))."""
        c = self.cam
        d = np.array([p[0] - c["x"], p[1] - c["y"], 0.1 - c["z"]])
        cy, sy, cp, sp = math.cos(c["yaw"]), math.sin(c["yaw"]), math.cos(c["pitch"]), math.sin(c["pitch"])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        q = (Rz @ Ry).T @ d
        f = (W / 2) / math.tan(c["hfov"] / 2)
        return W / 2 - f * q[1] / q[0], H / 2 - f * q[2] / q[0]

    def frame(self, t):
        k = int(np.clip(np.searchsorted(self.stamps, min(t, self.t_end)), 0, len(self.files) - 1))
        return Image.open(self.files[k]).convert("RGB")

    def count(self, t):
        k = int(np.clip(np.searchsorted(self.t, min(t, self.t_end)), 0, len(self.t) - 1))
        return int(self.on[k].sum())


def pill(dr, xy, text, font, fg, pad, r):
    x, y = xy
    w = dr.textlength(text, font=font)
    h = font.size
    dr.rounded_rectangle((x, y, x + w + 2 * pad, y + h + 1.4 * pad), radius=r, fill=(10, 12, 16, 170))
    dr.text((x + pad, y + 0.55 * pad), text, font=font, fill=fg)
    return x + w + 2 * pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ep", action="append", required=True)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--tmax", type=float, default=0.0)
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--intro", default="")
    ap.add_argument("--intro-s", type=float, default=3.0)
    a = ap.parse_args()
    eps = [Ep(s, a.tol) for s in a.ep]
    T = max(e.t_end for e in eps)
    if a.tmax:
        T = min(T, a.tmax)
    W = a.width
    H1 = round(W * 9 / 16 / 2) * 2
    H = H1 * len(eps)
    u = W / 1920
    f_big = ImageFont.truetype(FONT, int(46 * u))
    f_mid = ImageFont.truetype(FONT, int(36 * u))
    f_small = ImageFont.truetype(FONT_R, int(26 * u))
    f_lab = ImageFont.truetype(FONT, int(32 * u))
    n = int(T * a.fps / a.speed) + 1
    hold = int(a.hold * a.fps)
    tmp = tempfile.mkdtemp(prefix="compose_", dir=os.path.dirname(os.path.abspath(a.out)))
    n_intro = int(a.intro_s * a.fps) if a.intro else 0
    for k in range(n_intro):
        canvas = Image.new("RGB", (W, H))
        dr = ImageDraw.Draw(canvas, "RGBA")
        for p, e in enumerate(eps):
            canvas.paste(e.frame(0.0).resize((W, H1), Image.LANCZOS), (0, p * H1))
        dr.rectangle((0, 0, W, H), fill=(0, 0, 0, 90))
        sc = W / 1920
        for p, e in enumerate(eps):
            if len(eps) > 1 and e.label:
                pill(dr, (28 * u, p * H1 + 26 * u), e.label, f_big, WHITE, 18 * u, 12 * u)
            for j in e.foreign:
                x, y = e.project(e.pos0[j])
                x, y = x * sc, y * sc + p * H1
                pulse = 1 + 0.12 * math.sin(k / a.fps * 2 * math.pi * 1.2)
                r = 46 * u * pulse
                dr.ellipse((x - r, y - r, x + r, y + r), outline=ORANGE, width=max(3, int(6 * u)))
                if p == 0:
                    lab = "other vendor's robot – never yields"
                    tw = dr.textlength(lab, font=f_lab)
                    lx = min(max(x - tw / 2 - 16 * u, 10 * u), W - tw - 40 * u)
                    ly = y + r + 12 * u if y + r + 70 * u < H1 else y - r - 60 * u
                    pill(dr, (lx, ly), lab, f_lab, ORANGE, 16 * u, 10 * u)
        tw = dr.textlength(a.intro, font=f_mid)
        pill(dr, ((W - tw) / 2 - 18 * u, H / 2 - 30 * u if len(eps) > 1 else H - 120 * u), a.intro, f_mid, WHITE, 18 * u, 12 * u)
        if k < 10:
            canvas = Image.blend(Image.new("RGB", canvas.size), canvas, (k + 1) / 11)
        canvas.save(os.path.join(tmp, f"c_{k:05d}.jpg"), quality=93)
    for k0 in range(n + hold):
        k = k0 + n_intro
        t = min(k0, n - 1) * a.speed / a.fps
        last = k0 >= n - 1
        canvas = Image.new("RGB", (W, H))
        dr = ImageDraw.Draw(canvas, "RGBA")
        for p, e in enumerate(eps):
            canvas.paste(e.frame(t).resize((W, H1), Image.LANCZOS), (0, p * H1))
            y = p * H1 + 26 * u
            x = 28 * u
            if len(eps) > 1 or e.label:
                x = pill(dr, (x, y), e.label, f_big, WHITE, 18 * u, 12 * u) + 14 * u
            c = e.count(t)
            ok = e.t_success is not None and t >= e.t_success
            ended = t >= e.t_end
            if ok:
                txt, col = f"{e.N}/{e.N} on goal  ✓", GREEN
            elif ended or (last and not ok):
                txt, col = f"{c}/{e.N} on goal  – stuck", RED
            else:
                txt, col = f"{c}/{e.N} on goal", WHITE
            pill(dr, (x, y + 5 * u), txt, f_mid, col, 16 * u, 12 * u)
            if len(eps) > 1 and p > 0:
                dr.rectangle((0, p * H1 - 2 * u, W, p * H1 + 2 * u), fill=(10, 12, 16, 255))
        sp = f"{a.speed:g}×"
        tw = dr.textlength(sp, font=f_mid)
        pill(dr, (W - tw - 70 * u, H - 80 * u), sp, f_mid, GREY, 16 * u, 12 * u)
        if a.legend:
            yy = H - 78 * u
            dr.rounded_rectangle((28 * u, yy, W * 0 + 640 * u, yy + 52 * u), radius=12 * u, fill=(10, 12, 16, 170))
            dr.rounded_rectangle((44 * u, yy + 13 * u, 70 * u, yy + 39 * u), radius=5 * u, fill=ORANGE)
            dr.text((84 * u, yy + 11 * u), "other vendor's robot – never yields", font=f_small, fill=GREY)
        if k < 10:
            canvas = Image.blend(Image.new("RGB", canvas.size), canvas, (k + 1) / 11)
        canvas.save(os.path.join(tmp, f"c_{k:05d}.jpg"), quality=93)
    n += n_intro
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                    os.path.join(tmp, "c_%05d.jpg"), "-c:v", "libx264", "-crf", "19", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], check=True)
    for f in glob.glob(os.path.join(tmp, "*.jpg")):
        os.remove(f)
    os.rmdir(tmp)
    print(a.out, n + hold, "frames,", round((n + hold) / a.fps, 1), "s")


if __name__ == "__main__":
    main()
