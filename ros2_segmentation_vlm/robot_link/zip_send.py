#!/usr/bin/env python3
"""Robot side (e.g. the Jetson on Cesar): compress the RealSense colour (JPEG) and aligned depth (16-bit PNG,
lossless) so they fit over Wi-Fi, and forward the robot's own odometry. Needs only numpy + OpenCV, no
image_transport plugins. Pair with zip_recv.py on the receiving PC, which turns them back into raw images.

    python3 zip_send.py              # on the robot: copy the file over, no colcon build needed there
    python3 zip_send.py --ros-args -p jpeg_quality:=70 -p odom_rate:=50.0

publishes /zip/color and /zip/depth (sensor_msgs/CompressedImage, same header as the raw image) and /zip/odom
(nav_msgs/Odometry from odom_topic, thinned to odom_rate Hz). The odometry is re-stamped with THIS computer's
clock on arrival (on a Go2 it comes from the motion board, which has its own clock), so images and odometry
share one clock. odom_topic:="" turns the forwarding off.

On a Go2, the odometry is on the robot's wired network (eth0) while this talks to the PC over wlan0. Run
odom_udp.py (DDS on eth0) next to this: it passes the odometry over a local UDP socket (odom_udp_port, default
9870), so this process stays on wlan0 only. odom_topic (default off) instead reads it directly over DDS.
"""
import socket
import struct
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage
from nav_msgs.msg import Odometry
from builtin_interfaces.msg import Time as TimeMsg


def to_np(msg):
    """sensor_msgs/Image -> numpy (handles row padding)."""
    if msg.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        return a.reshape(msg.height, msg.width, 3)
    if msg.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a
    raise ValueError("unsupported encoding " + msg.encoding)


class Send(Node):
    def __init__(self):
        super().__init__("zip_send")
        self.q = int(self.declare_parameter("jpeg_quality", 80).value)
        rgb = self.declare_parameter("rgb_topic", "/camera/color/image_raw").value
        dep = self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw").value
        odom = self.declare_parameter("odom_topic", "").value
        udp = int(self.declare_parameter("odom_udp_port", 9870).value)
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value
        self.base_frame = self.declare_parameter("base_frame", "base_link").value
        self.odom_dt = 1.0 / float(self.declare_parameter("odom_rate", 50.0).value)
        out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pc = self.create_publisher(CompressedImage, "/zip/color", out)
        self.pd = self.create_publisher(CompressedImage, "/zip/depth", out)
        self.po = self.create_publisher(Odometry, "/zip/odom", qos_profile_sensor_data)
        self.create_subscription(Image, rgb, self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, dep, self.on_depth, qos_profile_sensor_data)
        if odom:
            self.create_subscription(Odometry, odom, self.on_odom, qos_profile_sensor_data)
        self.sock = None
        if udp > 0:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("127.0.0.1", udp))
            self.sock.setblocking(False)
            self.create_timer(0.005, self.poll_udp)
            odom = (odom + " + " if odom else "") + "udp:%d (odom_udp.py)" % udp
        self.n, self.bytes, self.n_odom, self.last_odom = 0, 0, 0, 0.0
        self.create_timer(5.0, self.report)
        self.get_logger().info("compressing %s (jpeg q=%d) and %s (png) -> /zip/color, /zip/depth; odometry %s -> /zip/odom"
                               % (rgb, self.q, dep, odom or "off"))

    def on_rgb(self, msg):
        img = to_np(msg)
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q])
        if ok:
            self.publish(self.pc, msg.header, "bgr8; jpeg", buf)

    def on_depth(self, msg):
        ok, buf = cv2.imencode(".png", to_np(msg), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if ok:
            self.publish(self.pd, msg.header, "16UC1; png", buf)

    def on_odom(self, msg):
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        if t - self.last_odom < self.odom_dt:
            return
        self.last_odom = t
        msg.header.stamp = now.to_msg()                 # this computer's clock, same as the camera's
        self.po.publish(msg)
        self.n_odom += 1

    def poll_udp(self):
        """odometry packets from odom_udp.py: [t, p(3), q(4), v(3), w(3)], t already on this computer's clock"""
        while True:
            try:
                data = self.sock.recv(1024)
            except (BlockingIOError, socket.error):
                return
            if len(data) != struct.calcsize("<14d"):
                continue
            x = struct.unpack("<14d", data)
            m = Odometry()
            sec = int(x[0])
            m.header.stamp = TimeMsg(sec=sec, nanosec=int((x[0] - sec) * 1e9))
            m.header.frame_id, m.child_frame_id = self.odom_frame, self.base_frame
            p, q = m.pose.pose.position, m.pose.pose.orientation
            p.x, p.y, p.z = x[1:4]
            q.x, q.y, q.z, q.w = x[4:8]
            v, w = m.twist.twist.linear, m.twist.twist.angular
            v.x, v.y, v.z = x[8:11]
            w.x, w.y, w.z = x[11:14]
            self.po.publish(m)
            self.n_odom += 1

    def publish(self, pub, header, fmt, buf):
        m = CompressedImage()
        m.header, m.format, m.data = header, fmt, buf.tobytes()
        pub.publish(m)
        self.n += 1
        self.bytes += len(m.data)

    def report(self):
        odom = ", odom %.0f Hz" % (self.n_odom / 5) if self.n_odom else ", no odometry"
        if self.n:
            self.get_logger().info("%.1f msg/s, %.2f MB/s%s" % (self.n / 5, self.bytes / 5 / 1e6, odom))
        else:
            self.get_logger().warn("no camera images yet" + odom)
        self.n, self.bytes, self.n_odom = 0, 0, 0


def main():
    rclpy.init()
    node = Send()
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
