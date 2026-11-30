"""Annotate a raw Gazebo demo recording (gz_policy_episode.sh with RECORD=...) from its episode
file: goal markers, a coloured ring per robot, the policy's current action, time and arrivals.

python scripts/overlay_video.py raw.mp4 episode.npz out.mp4 --title "Learned policy + Nav2"

Positions are projected into the image with the demo camera's pose (raw.cam.json) and a pinhole
model (Gazebo camera: horizontal FOV, square pixels).
"""
import argparse
import json

import cv2
import numpy as np

COLORS = [(214, 119, 31), (14, 127, 255), (44, 160, 44), (40, 39, 214), (189, 103, 148),
          (75, 86, 140), (194, 119, 227), (207, 190, 23)]          # BGR, matplotlib tab10
ACT = {0: ("go", (60, 170, 60)), 1: ("yield", (0, 190, 255)), 2: ("back off", (40, 40, 220)),
       3: ("make way", (200, 120, 0))}


class Cam:
    def __init__(self, c, W, H):
        self.C = np.array([c["x"], c["y"], c["z"]])
        cp, sp, cy, sy = np.cos(c["pitch"]), np.sin(c["pitch"]), np.cos(c["yaw"]), np.sin(c["yaw"])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        self.R = Rz @ Ry
        self.W, self.H = W, H
        self.f = (W / 2) / np.tan(c["hfov"] / 2)

    def px(self, p, z=0.0):
        d = self.R.T @ (np.array([p[0], p[1], z]) - self.C)      # x forward, y left, z up
        return int(round(self.W / 2 - self.f * d[1] / d[0])), int(round(self.H / 2 - self.f * d[2] / d[0]))

    def ellipse(self, img, p, r, color, th):
        pts = np.array([self.px((p[0] + r * np.cos(a), p[1] + r * np.sin(a)), 0.02)
                        for a in np.linspace(0, 2 * np.pi, 40)], np.int32)
        cv2.polylines(img, [pts], True, color, th, cv2.LINE_AA)


def text(img, s, org, scale=0.8, color=(255, 255, 255), th=2, bg=(0, 0, 0)):
    (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + b + 2), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("episode"); ap.add_argument("out")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    cam_cfg = json.load(open(a.raw[:-4] + ".cam.json"))
    stamps = np.load(a.raw[:-4] + ".stamps.npy")
    ep = dict(np.load(a.episode, allow_pickle=True))
    t, pos, goals = ep["t"], ep["pos"], ep["goals"]
    act = ep["action"] if "action" in ep else None
    t0 = float(ep["t0_abs"])
    done_t = {int(i): float(tt) for tt, i in ep["goal_events"]}
    N = pos.shape[1]
    cap = cv2.VideoCapture(a.raw)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam = Cam(cam_cfg, W, H)
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    k = 0
    while True:
        ok, img = cap.read()
        if not ok or k >= len(stamps):
            break
        ts = stamps[k] - t0
        k += 1
        if ts < -1.0:
            continue
        j = int(np.clip(np.searchsorted(t, ts), 0, len(t) - 1))
        for i in range(N):
            c = COLORS[i % len(COLORS)]
            g = goals[i]
            p1, p2 = cam.px((g[0] - 0.15, g[1] - 0.15)), cam.px((g[0] + 0.15, g[1] + 0.15))
            q1, q2 = cam.px((g[0] - 0.15, g[1] + 0.15)), cam.px((g[0] + 0.15, g[1] - 0.15))
            cv2.line(img, p1, p2, c, 3, cv2.LINE_AA); cv2.line(img, q1, q2, c, 3, cv2.LINE_AA)
            arrived = i in done_t and done_t[i] <= ts
            cam.ellipse(img, pos[j, i], 0.3, c, 4)
            if act is not None and not arrived and ts >= 0:
                name, ac = ACT[int(act[j, i])]
                u, v = cam.px(pos[j, i], 0.5)
                text(img, name, (u - 30, v - 8), 0.55, (255, 255, 255), 1, ac)
            elif arrived:
                u, v = cam.px(pos[j, i], 0.5)
                text(img, "arrived", (u - 30, v - 8), 0.55, (255, 255, 255), 1, (90, 90, 90))
        n_done = sum(1 for i in range(N) if i in done_t and done_t[i] <= ts)
        text(img, a.title, (20, 40), 1.0)
        text(img, f"t = {max(ts, 0):5.1f} s   arrived {n_done}/{N}", (20, 85), 0.8)
        out.write(img)
    out.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
