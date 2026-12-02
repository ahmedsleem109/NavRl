"""Record the demo camera (/video_cam/cam/image_raw) to an mp4 + sim-time stamps (.npy).

ros2 run fleet_scenarios record_video --out raw.mp4    (stop with SIGINT / SIGTERM)
Annotations (goals, actions) are drawn afterwards by scripts/overlay_video.py from the episode file.
"""
import argparse
import os
import signal

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class Recorder(Node):
    def __init__(self, out, fps):
        super().__init__("video_recorder", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.out, self.fps, self.writer, self.stamps = out, fps, None, []
        self.bridge = CvBridge()
        self.create_subscription(Image, "/video_cam/cam/image_raw", self._img, 10)

    def _img(self, m):
        img = self.bridge.imgmsg_to_cv2(m, "bgr8")
        if not self.out.endswith(".mp4"):     # a directory: high-quality JPEG frames
            os.makedirs(self.out, exist_ok=True)
            cv2.imwrite(os.path.join(self.out, f"f_{len(self.stamps):05d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            return
        if self.writer is None:
            h, w = img.shape[:2]
            self.writer = cv2.VideoWriter(self.out, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.writer.write(img)
        self.stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)

    def close(self):
        if self.writer is not None:
            self.writer.release()
        stamps = self.out[:-4] + ".stamps.npy" if self.out.endswith(".mp4") else \
            os.path.join(self.out, "stamps.npy")
        np.save(stamps, np.array(self.stamps))
        self.get_logger().info(f"saved {len(self.stamps)} frames to {self.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Recorder(a.out, a.fps)
    stop = {"flag": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(flag=True))
    while rclpy.ok() and not stop["flag"]:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
