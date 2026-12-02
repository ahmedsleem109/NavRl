"""Overlay minimal text on rendered frames (render_blender.py) and encode an mp4.

python scripts/demo3d/compose_video.py scene.json frames_dir out.mp4 [--caption "..."] [--legend]
    [--labels]
Per map: its label (episode label) and a live "arrived k/N" counter (green when all arrived,
red if not all arrived at the end); a speed badge; optional one-line caption and a legend for
the other-vendor robot. The last frame is held 1.5 s.
"""
import argparse
import glob
import json
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
WHITE, GREY, GREEN, RED, ORANGE = (240, 243, 247), (150, 158, 170), (87, 199, 133), (229, 86, 107), (255, 138, 31)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--caption", default="")
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--hold", type=float, default=1.5)
    a = ap.parse_args()
    S = json.load(open(a.scene))
    A = json.load(open(os.path.join(a.frames, "anchors.json")))
    files = sorted(glob.glob(os.path.join(a.frames, "f_*.png")))
    W, H = A["width"], A["height"]
    u = min(W, H) / 1080                                   # scale unit
    f_big = ImageFont.truetype(FONT, int(44 * u))
    f_mid = ImageFont.truetype(FONT, int(30 * u))
    f_small = ImageFont.truetype(FONT_R, int(24 * u))
    tmp = a.out + ".frames"
    os.makedirs(tmp, exist_ok=True)
    fps = S["fps"]
    n = len(files)
    hold = int(a.hold * fps)
    for k in range(n + hold):
        f = min(k, n - 1)
        im = Image.open(files[f]).convert("RGB")
        dr = ImageDraw.Draw(im, "RGBA")
        t = S["t"][f]
        last = k >= n - 1
        for ei, e in enumerate(S["episodes"]):
            N = len(e["goals"])
            got = sum(1 for ta in e["t_arrive"] if ta is not None and ta <= t)
            done = got == N
            col = GREEN if done else (RED if last else WHITE)
            ax, ay = A["anchors"][f][ei]
            x, y = ax * W + 6 * u, ay * H - 64 * u
            if a.labels:
                dr.text((x, y), e["label"], font=f_big, fill=WHITE)
                lw = dr.textlength(e["label"], font=f_big)
                cx = x + lw + 24 * u
            else:
                cx = x
            txt = f"{got}/{N} arrived" + ("  ✓" if done else ("  stuck" if last else ""))
            dr.text((cx, y + 10 * u), txt, font=f_mid, fill=col)
        # speed badge, bottom right
        sp = f"{S['speed']:g}× speed"
        tw = dr.textlength(sp, font=f_small)
        dr.rounded_rectangle((W - tw - 46 * u, H - 62 * u, W - 18 * u, H - 20 * u), radius=10 * u,
                             fill=(0, 0, 0, 140))
        dr.text((W - tw - 32 * u, H - 56 * u), sp, font=f_small, fill=GREY)
        if a.caption:
            dr.text((28 * u, 24 * u), a.caption, font=f_mid, fill=WHITE)
        if a.legend:
            yy = H - 56 * u
            dr.rounded_rectangle((24 * u, yy + 2 * u, 48 * u, yy + 26 * u), radius=4 * u, fill=ORANGE)
            dr.text((58 * u, yy), "other vendor's robot: not in navRl, never yields", font=f_small, fill=GREY)
        if k < 9:                                          # short fade-in
            im = Image.blend(Image.new("RGB", im.size, (0, 0, 0)), im, (k + 1) / 10)
        im.save(os.path.join(tmp, f"c_{k:05d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "c_%05d.png"), "-c:v", "libx264", "-crf", "18", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], check=True)
    for p in glob.glob(os.path.join(tmp, "*.png")):
        os.remove(p)
    os.rmdir(tmp)
    print(a.out, n + hold, "frames")


if __name__ == "__main__":
    main()
