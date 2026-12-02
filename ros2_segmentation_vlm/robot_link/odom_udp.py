#!/usr/bin/env python3
"""Robot side helper (Go2): read the robot's odometry on its wired network and hand it to zip_send.py on the
same computer over a local UDP socket, so zip_send can stay on Wi-Fi only (one DDS network per process).

    export CYCLONEDDS_URI=file://$HOME/cyclonedds_eth0.xml     # DDS on the robot's wired network (eth0)
    python3 odom_udp.py              # on the robot, next to zip_send.py

Each packet: 14 float64 = [t (this computer's clock), px, py, pz, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz],
sent to 127.0.0.1:port (default 9870) at most `rate` Hz (default 50).
"""
import socket
import struct
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry

FMT = "<14d"


class OdomUDP(Node):
    def __init__(self):
        super().__init__("odom_udp")
        topic = self.declare_parameter("odom_topic", "/utlidar/robot_odom").value
        self.port = int(self.declare_parameter("port", 9870).value)
        self.dt = 1.0 / float(self.declare_parameter("rate", 50.0).value)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last, self.n = 0.0, 0
        self.create_subscription(Odometry, topic, self.on_odom, qos_profile_sensor_data)
        self.create_timer(5.0, self.report)
        self.get_logger().info("%s -> udp 127.0.0.1:%d" % (topic, self.port))

    def on_odom(self, m):
        t = self.get_clock().now().nanoseconds * 1e-9
        if t - self.last < self.dt:
            return
        self.last = t
        p, q = m.pose.pose.position, m.pose.pose.orientation
        v, w = m.twist.twist.linear, m.twist.twist.angular
        self.sock.sendto(struct.pack(FMT, t, p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z, w.x, w.y, w.z),
                         ("127.0.0.1", self.port))
        self.n += 1

    def report(self):
        if self.n:
            self.get_logger().info("odom %.0f Hz" % (self.n / 5))
        else:
            self.get_logger().warn("no odometry yet (is DDS on eth0? export CYCLONEDDS_URI=file://$HOME/cyclonedds_eth0.xml)")
        self.n = 0


def main():
    rclpy.init()
    node = OdomUDP()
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
