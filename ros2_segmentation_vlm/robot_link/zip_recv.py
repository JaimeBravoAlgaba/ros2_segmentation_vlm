#!/usr/bin/env python3
"""PC side: turn /zip/color and /zip/depth (from zip_send.py on the robot) back into raw images that
RTAB-Map and the mapper read like a local camera, and republish the robot's odometry.

    ros2 run ros2_segmentation_vlm zip_recv

publishes /cam/color/image_raw (bgr8), /cam/depth/image_raw (16UC1), /cam/color/camera_info, and, when the robot
sends odometry, /cam/odom (nav_msgs/Odometry) + the TF odom -> base_link.

Clocks (restamp): the robot's clock is not this PC's (Cesar's resets to 1970 on boot), so everything is moved
onto this PC's clock.
  offset  (default) one shift for every message: offset = smallest (arrival time - stamp) seen over the last
          `window` s (the fastest message, usually the small odometry ones, sets it). Images and odometry stay
          exactly aligned with each other. Re-locks by itself if the robot's clock jumps (reboot).
  arrival each colour/depth pair gets its arrival time (no odometry alignment; the old behaviour).
  none    keep the robot's stamps (only if the clocks are synced).
"""
from collections import OrderedDict, deque
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class Recv(Node):
    def __init__(self):
        super().__init__("zip_recv")
        inq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pc = self.create_publisher(Image, "/cam/color/image_raw", qos_profile_sensor_data)
        self.pd = self.create_publisher(Image, "/cam/depth/image_raw", qos_profile_sensor_data)
        self.pi = self.create_publisher(CameraInfo, "/cam/color/camera_info", qos_profile_sensor_data)
        self.po = self.create_publisher(Odometry, "/cam/odom", 10)
        self.tfb = TransformBroadcaster(self)
        r = str(self.declare_parameter("restamp", "offset").value).lower()
        self.restamp = {"true": "offset", "false": "none"}.get(r, r)
        self.window = float(self.declare_parameter("window", 10.0).value)
        self.publish_tf = bool(self.declare_parameter("publish_tf", True).value)
        info = self.declare_parameter("info_topic", "/camera/color/camera_info").value
        self.info = None
        self.create_subscription(CameraInfo, info, self.on_info, qos_profile_sensor_data)
        self.new_stamp = OrderedDict()     # arrival mode: camera stamp -> this PC's stamp
        self.delays = deque()              # offset mode: (arrival s, arrival - stamp s)
        self.offset, self.n_far = None, 0
        self.create_subscription(CompressedImage, "/zip/color", self.on_color, inq)
        self.create_subscription(CompressedImage, "/zip/depth", self.on_depth, inq)
        self.create_subscription(Odometry, "/zip/odom", self.on_odom, qos_profile_sensor_data)
        self.n = [0, 0, 0]
        self.create_timer(5.0, self.report)
        self.get_logger().info("decompressing /zip/color, /zip/depth -> /cam/color/image_raw, /cam/depth/image_raw, "
                               f"/cam/color/camera_info; /zip/odom -> /cam/odom + TF; clocks: {self.restamp}")

    # ---- clocks
    def observe(self, stamp):
        """offset mode: track the smallest arrival - stamp over the window (= clock offset + fastest latency)."""
        now = self.get_clock().now().nanoseconds * 1e-9
        d = now - (stamp.sec + stamp.nanosec * 1e-9)
        if self.offset is not None and d > self.offset + 5.0:       # robot clock jumped back (reboot)?
            self.n_far += 1
            if self.n_far > 20:
                self.delays.clear(); self.offset = None; self.n_far = 0
                self.get_logger().warn("robot clock jumped, re-locking the clock offset")
        else:
            self.n_far = 0
        self.delays.append((now, d))
        while self.delays and now - self.delays[0][0] > self.window:
            self.delays.popleft()
        self.offset = min(x for _, x in self.delays)

    def header(self, h):
        """the header to publish, on this PC's clock."""
        if self.restamp == "none":
            return h
        out = type(h)()
        out.frame_id = h.frame_id
        if self.restamp == "arrival":
            key = (h.stamp.sec, h.stamp.nanosec)
            if key not in self.new_stamp:
                self.new_stamp[key] = self.get_clock().now().to_msg()
                while len(self.new_stamp) > 50:
                    self.new_stamp.popitem(last=False)
            out.stamp = self.new_stamp[key]
            return out
        self.observe(h.stamp)
        t = Time.from_msg(h.stamp) + Duration(nanoseconds=int(round(self.offset * 1e9)))
        out.stamp = t.to_msg()
        return out

    # ---- inputs
    def on_info(self, msg):
        self.info = msg

    def on_color(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            h = self.header(msg.header)
            self.publish(self.pc, h, img, "bgr8", 3)
            if self.info is not None:
                i = self.info
                i.header = h
                self.pi.publish(i)
            self.n[0] += 1

    def on_depth(self, msg):
        d = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED)
        if d is not None and d.dtype == np.uint16:
            self.publish(self.pd, self.header(msg.header), d, "16UC1", 2)
            self.n[1] += 1

    def on_odom(self, msg):
        msg.header = self.header(msg.header)
        if not any(msg.pose.covariance):                 # Unitree sends zeros; RTAB-Map wants something
            cov = [0.0] * 36
            for i in range(6):
                cov[i * 7] = 1e-3
            msg.pose.covariance = cov
            msg.twist.covariance = list(cov)
        self.po.publish(msg)
        if self.publish_tf:
            t = TransformStamped()
            t.header = msg.header
            t.child_frame_id = msg.child_frame_id
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
            t.transform.rotation = q
            self.tfb.sendTransform(t)
        self.n[2] += 1

    def publish(self, pub, header, a, enc, bpp):
        m = Image()
        m.header, m.height, m.width, m.encoding = header, a.shape[0], a.shape[1], enc
        m.is_bigendian, m.step = 0, a.shape[1] * bpp
        m.data = np.ascontiguousarray(a).tobytes()
        pub.publish(m)

    def report(self):
        c, d, o = (x / 5 for x in self.n)
        if c or d or o:
            off = "" if self.offset is None or self.restamp != "offset" else f", clock offset {self.offset:+.3f} s"
            self.get_logger().info(f"color {c:.1f} Hz, depth {d:.1f} Hz, odom {o:.0f} Hz{off}"
                                   + ("" if self.info is not None else ", NO camera_info yet"))
        else:
            self.get_logger().warn("nothing on /zip/color, /zip/depth or /zip/odom yet (is zip_send.py running on the robot?)")
        self.n = [0, 0, 0]


def main():
    rclpy.init()
    node = Recv()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
