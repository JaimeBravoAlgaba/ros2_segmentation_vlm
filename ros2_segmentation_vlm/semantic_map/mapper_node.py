#!/usr/bin/env python3
"""
Live semantic map over ROS 2: camera (RGB + aligned depth + camera_info) + pose -> PE-B embedding map,
published as a PointCloud2 whose `intensity` is how well each point matches the current prompt.
Works with a simulator or a real RealSense (realsense2_camera + any odometry/SLAM giving TF map -> camera).

    ros2 launch ros2_segmentation_vlm semantic_map.launch.py          # robot link + RTAB-Map + this node + RViz
    python -m ros2_segmentation_vlm.semantic_map.mapper_node --ros-args -p rgb_topic:=/cam/color/image_raw \\
        -p depth_topic:=/cam/depth/image_raw -p info_topic:=/cam/color/camera_info
    (needs torch + open_clip for PE, so run it with the Python that has them; the launch file does that)

Change what it looks for, any time (RViz updates within a second):
    ros2 topic pub --once /semantic_map/prompt std_msgs/String "data: 'guy with a red hat'"
    ros2 param set /semantic_mapper threshold 0.6                     # or: ros2 topic pub ... /semantic_map/threshold std_msgs/Float32 "data: 0.6"
    ros2 service call /semantic_map/save std_srvs/srv/Trigger         # -> <out_dir>/embedded_map.npz
    ros2 service call /semantic_map/clear std_srvs/srv/Trigger
    ros2 service call /semantic_map/snapshot std_srvs/srv/Trigger      # fast copy of the map now

Publishes
  /semantic_map/cloud      PointCloud2 (x y z intensity rgb), whole map, intensity = prompt score (0 with no prompt)
  /semantic_map/blocks     PointCloud2, one cube per grid cell (render:=blocks): rgb = its class colour (cosine matrix
                           blocks x classes, -p classes:="floor, wall, chair, mug"), intensity = confidence
  /semantic_map/legend     std_msgs/String JSON: class -> colour, number of blocks
  /semantic_map/matches    PointCloud2, only points with score >= threshold
  /semantic_map/keyframes  PoseArray, where each keyframe was taken (the "track")
Pose
  pose_source = tf     map_frame <- the depth image's frame_id (RealSense optical frame; Unity: see RGBDPublisher)
  pose_source = topic  geometry_msgs/PoseStamped of the camera (OpenCV optical axes) in the map frame
Keyframes: only when the camera moved >= kf_dist m or turned >= kf_angle deg (and at most every kf_period s).
Ground truth (optional, e.g. from a simulator): -p labels_topic:=<class-id image>. Each voxel then also keeps a
vote of the true class and save writes gt_classes.json.
Every keyframe that goes into the map is also recorded to <out_dir>/keyframes/ (rgb, depth, K, pose; param
record:=false to turn off), so the map can be rebuilt offline with other settings.
Block classes: -p classes:="floor, wall, chair" or -p semantic_classes_path:=<a semantic_classes JSON> (the names).
The log line per keyframe says how much of the depth image was used and why the rest wasn't.
"""
import math, queue, sys, threading, time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from geometry_msgs.msg import PoseStamped, PoseArray, Pose
from std_msgs.msg import String, Float32
from std_srvs.srv import Trigger
import message_filters
from tf2_ros import Buffer, TransformListener

from ros2_segmentation_vlm.semantic_map.online_map import OnlineEmbeddingMap, to_np   # noqa: E402
import torch                                                                          # noqa: E402


# ---------------------------------------------------------------- message helpers (no cv_bridge needed)

def image_to_numpy(msg):
    enc = msg.encoding.lower()
    if enc in ("rgb8", "bgr8", "rgba8", "bgra8"):
        ch = 4 if "a" in enc[3:] else 3
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
        a = a[..., :3]
        return a[..., ::-1].copy() if enc.startswith("bgr") else a.copy()
    if enc in ("16uc1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a.astype(np.float32) * 0.001                  # RealSense: millimetres
    if enc == "32fc1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width].copy()
    if enc in ("mono8", "8uc1"):
        return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width].copy()
    raise ValueError(f"unsupported image encoding {msg.encoding}")


def labels_to_numpy(msg):
    """class-id image (mono16 / 16UC1 / mono8) -> HxW int, raw ids (no millimetre scaling)"""
    enc = msg.encoding.lower()
    dt = np.uint8 if enc in ("mono8", "8uc1") else np.uint16
    a = np.frombuffer(msg.data, dt).reshape(msg.height, msg.step // np.dtype(dt).itemsize)[:, :msg.width]
    return a.astype(np.int64)


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


def make_cloud(points, intensity, colors, frame, stamp=None):
    n = len(points)
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("rgb", "<f4")])
    if n:
        rec["x"], rec["y"], rec["z"] = points[:, 0], points[:, 1], points[:, 2]
        rec["intensity"] = intensity
        c = colors.astype(np.uint32)
        rec["rgb"] = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
    msg = PointCloud2()
    msg.header.frame_id = frame
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height, msg.width = 1, n
    msg.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, k in enumerate(["x", "y", "z", "intensity", "rgb"])]
    msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 20, 20 * n, True
    msg.data = rec.tobytes()
    return msg


# ---------------------------------------------------------------- node

class SemanticMapper(Node):
    def __init__(self):
        super().__init__("semantic_mapper")
        from rcl_interfaces.msg import ParameterDescriptor

        def P(n, d):
            """declare a parameter; numbers accept int or float (max_depth:=4 and :=4.0 both work)"""
            if isinstance(d, (int, float)) and not isinstance(d, bool):
                v = self.declare_parameter(n, d, ParameterDescriptor(dynamic_typing=True)).value
                return type(d)(v)
            return self.declare_parameter(n, d).value
        self.rgb_topic = P("rgb_topic", "/camera/color/image_raw")
        self.depth_topic = P("depth_topic", "/camera/depth/image_raw")
        self.info_topic = P("info_topic", "/camera/color/camera_info")
        self.pose_source = P("pose_source", "tf")             # tf | topic
        self.pose_topic = P("pose_topic", "/camera_pose_unity")
        self.map_frame = P("map_frame", "map")
        self.backbone = P("backbone", "pe-b")
        self.voxel = P("voxel", 0.1)
        self.max_depth = P("max_depth", 5.0)                   # D435i: ~4-6 m usable outdoors; Unity: 20+
        self.stride = P("stride", 2)                           # every stride-th pixel. Point spacing at depth z is
                                                               # stride*z/fx: stride 4 at 320x240 = 19 cm at 10 m
        self.record = P("record", True)                        # keyframes -> <out_dir>/keyframes/ for offline rebuilds
        self.tf_timeout = P("tf_timeout", 0.3)                # s to wait for the pose at the image time
        self.tf_latest = P("tf_latest", False)                 # use the latest pose, not the image's (smears while moving)
        self.max_lag = P("max_lag", 8.0)                        # s: how long a frame may wait for its SLAM pose
        self.buffer_period = P("buffer_period", 0.2)           # s between frames held for their pose
        self.max_pending = int(P("max_pending", 60))
        self.max_rot_speed = P("max_rot_speed", 60.0)          # deg/s: skip frames taken while turning faster (blur)
        self.edge = P("edge", 0.05)                            # drop depth pixels at object edges (relative jump), 0 = off
        self.occupancy = P("occupancy", True)                  # log-odds occupancy filter (noise + things that left)
        self.l_hit = P("l_hit", 0.85)                          # log-odds added when a view sees a surface in a block
        self.l_miss = P("l_miss", -0.6)                        # ... added when a view sees through it
        self.l_min = P("l_min", -2.0)                          # clamp: lowest log-odds
        self.l_max = P("l_max", 2.0)                           # clamp: highest (lower = forgets faster)
        self.l_show = P("l_show", 1.0)                         # shown above this (1.0: needs 2 views)
        self.l_drop = P("l_drop", -0.5)                        # deleted below this
        self.carve = P("carve", False)                         # old rule (see-through streak), when occupancy is off
        self.carve_margin = P("carve_margin", 0.10)            # m (+2% of range) the depth must land behind a block
        self.carve_min = P("carve_min", 3)                     # see-through views in a row before a block goes
        self.exclude = P("exclude", "")                        # classes never mapped at all, "" = off
        self.transient = P("transient", "")                    # classes mapped only while seen (needs PE per frame)
        self.transient_ttl = P("transient_ttl", 10)            # keyframes without a view before a transient block goes
        self.exclude_margin = P("exclude_margin", 0.0)         # cosine lead the excluded class needs over the next
        self.labels_topic = P("labels_topic", "")              # Unity GT: /camera/labels/image_raw (RGBDPublisher + GTLabels)
        self.classes_topic = P("classes_topic", "/camera/labels/classes")
        self.kf_dist = P("kf_dist", 0.3)
        self.kf_angle = P("kf_angle", 15.0)
        self.kf_period = P("kf_period", 0.5)
        self.kf_still = P("kf_still", 0.0)                     # s: also take a keyframe when NOT moving, this often (0 = off)
        self.weight = P("weight", "pixel")                     # pixel | view | view_depth (see online_map.py)
        self.max_weight = P("max_weight", 0.0)                 # forget beyond ~this many views per voxel (0 = never)
        self.prompt = P("prompt", "")
        self.threshold = P("threshold", 0.5)                   # detection gate: a cluster's own P must reach this
        self.det_block = P("det_block", 0.3)                   # candidate blocks: P >= this (lenient)
        self.det_min = P("det_min", 5)                         # clusters smaller than this (blocks) = noise
        self.det_rank_T = P("det_rank_T", 100.0)               # temperature of the softmax ACROSS clusters (ranking)
        self.mode = P("mode", "prob")                          # prob | cosine
        self.render = P("render", "blocks")                    # blocks: clouds at grid-cell centres (cubes) | points
        self.classes = parse_classes(P("classes", ""))         # block classes, comma-separated ("" = ontology)
        self.semantic_classes_path = P("semantic_classes_path", "")   # or the names from a semantic_classes JSON
        if not self.classes and self.semantic_classes_path:
            from ros2_segmentation_vlm.semantic_classes import load_semantic_classes
            self.classes = [c.name for c in load_semantic_classes(self.semantic_classes_path).classes]
        self.min_conf = P("min_conf", 0.0)                     # blocks less sure than this are drawn grey
        self.publish_rate = P("publish_rate", 1.0)
        self.out_dir = P("out_dir", str(Path.home() / "semantic_map_runs" / time.strftime("live_%Y%m%d_%H%M%S")))
        self.add_on_set_parameters_callback(self.on_params)

        self.get_logger().info(f"loading {self.backbone} ...")
        from ros2_segmentation_vlm.semantic_map.features import make_extractor
        self.map = OnlineEmbeddingMap(make_extractor(self.backbone), backbone=self.backbone, voxel=self.voxel,
                                      max_depth=self.max_depth, stride=self.stride,
                                      weight=self.weight, max_weight=self.max_weight, edge=self.edge,
                                      carve=self.carve, carve_margin=self.carve_margin, carve_min=int(self.carve_min),
                                      exclude=parse_classes(self.exclude),
                                      exclude_vocab=self.classes or None, exclude_margin=self.exclude_margin,
                                      transient=parse_classes(self.transient), transient_ttl=int(self.transient_ttl),
                                      occupancy=self.occupancy, l_hit=self.l_hit, l_miss=self.l_miss, l_min=self.l_min,
                                      l_max=self.l_max, l_show=self.l_show, l_drop=self.l_drop)
        self.lock = threading.Lock()
        self.jobs = queue.Queue(maxsize=1)                     # newest keyframe only; PE-B runs in a worker
        self.last_kf, self.t_last_kf, self.cam_pose = None, 0.0, None
        self.dirty, self.score_key, self.scores, self.msgs = True, None, None, None
        self.warned = set()
        self.n_rec = 0                                         # recorded keyframes (keeps counting across clear)
        import collections
        self.pending, self.t_last_buf, self.n_dropped, self.lag = collections.deque(), 0.0, 0, None
        self.gt_classes = None                                 # {id: name} from /camera/labels/classes

        self.tf = Buffer(); self._tfl = TransformListener(self.tf, self, spin_thread=True)
        if self.pose_source == "topic":
            self.create_subscription(PoseStamped, self.pose_topic, self.on_pose, qos_profile_sensor_data)
        subs = [message_filters.Subscriber(self, Image, self.rgb_topic, qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, Image, self.depth_topic, qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, CameraInfo, self.info_topic, qos_profile=qos_profile_sensor_data)]
        if self.labels_topic:
            subs.append(message_filters.Subscriber(self, Image, self.labels_topic, qos_profile=qos_profile_sensor_data))
            self.create_subscription(String, self.classes_topic, self.on_classes, 10)
        message_filters.ApproximateTimeSynchronizer(subs, 10, 0.1).registerCallback(self.on_frame)
        self.create_subscription(String, "/semantic_map/prompt", lambda m: self.set_prompt(m.data), 10)
        self.create_subscription(Float32, "/semantic_map/threshold", lambda m: self.set_threshold(m.data), 10)
        self.pub_cloud = self.create_publisher(PointCloud2, "/semantic_map/cloud", 1)
        self.pub_match = self.create_publisher(PointCloud2, "/semantic_map/matches", 1)
        self.pub_heat = self.create_publisher(PointCloud2, "/semantic_map/heat", 1)
        self.pub_info = self.create_publisher(String, "/semantic_map/score_info", 1)   # which prompt the clouds show
        self.pub_dets = self.create_publisher(String, "/semantic_map/detections", 1)   # ranked detections, JSON
        from visualization_msgs.msg import MarkerArray
        self.pub_det_mk = self.create_publisher(MarkerArray, "/semantic_map/detection_markers", 1)
        self.dets, self.dets_msg, self.det_markers = [], None, None
        self.score_info = None
        self.pub_kf = self.create_publisher(PoseArray, "/semantic_map/keyframes", 1)
        self.pub_blocks = self.create_publisher(PointCloud2, "/semantic_map/blocks", 1)
        self.pub_legend = self.create_publisher(String, "/semantic_map/legend", 1)
        self.blocks_msg = self.legend_msg = None
        self.create_service(Trigger, "/semantic_map/save", self.srv_save)
        self.create_service(Trigger, "/semantic_map/clear", self.srv_clear)
        self.create_service(Trigger, "/semantic_map/snapshot", self.srv_snapshot)
        self.create_timer(1.0 / max(self.publish_rate, 0.1), self.publish)
        self.create_timer(0.05, self.drain)
        threading.Thread(target=self.worker, daemon=True).start()
        self.get_logger().info(f"waiting for {self.rgb_topic} + {self.depth_topic} + {self.info_topic}, "
                               f"pose from {'TF (' + self.map_frame + ' <- camera frame)' if self.pose_source == 'tf' else self.pose_topic}")

    # ---- parameters / prompt
    def on_params(self, params):
        for p in params:
            if p.name == "prompt":
                self.set_prompt(p.value, from_param=True)
            elif p.name == "threshold":
                self.set_threshold(p.value, from_param=True)
            elif p.name in ("det_block", "det_min", "det_rank_T"):
                setattr(self, p.name, float(p.value)); self.dirty = True
            elif p.name == "mode":
                self.mode, self.dirty = p.value, True
            elif p.name == "classes":
                self.classes, self.dirty = parse_classes(p.value), True
                self.map.exclude_vocab = self.classes or None
                self.get_logger().info(f"block classes: {', '.join(self.classes) or 'ontology'}")
            elif p.name == "min_conf":
                self.min_conf, self.dirty = float(p.value), True
            elif p.name == "render":
                self.render, self.dirty = p.value, True
        return SetParametersResult(successful=True)

    def set_prompt(self, text, from_param=False):
        self.prompt, self.dirty = text.strip(), True
        self.dets, self.dets_msg = [], None
        self.det_markers = self.detection_markers([])           # clears the boxes in RViz
        self.get_logger().info(f'prompt: "{self.prompt}"' if self.prompt else "prompt cleared")

    def set_threshold(self, t, from_param=False):
        self.threshold, self.dirty = float(t), True
        self.get_logger().info(f"threshold: {self.threshold:.2f}")

    # ---- pose
    def on_pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        T = np.eye(4); T[:3, :3] = quat_to_R(o.x, o.y, o.z, o.w); T[:3, 3] = [p.x, p.y, p.z]
        self.cam_pose = T

    def pose_at(self, frame, stamp):
        if self.pose_source == "topic":
            return self.cam_pose
        from rclpy.time import Time
        from rclpy.duration import Duration
        # the pose AT the image's time: a pose from another moment smears the map while the camera turns.
        # "latest" only if tf_latest:=true (e.g. a pose source without history)
        for t in ((Time.from_msg(stamp), Time()) if self.tf_latest else (Time.from_msg(stamp),)):
            try:
                tr = self.tf.lookup_transform(self.map_frame, frame, t, timeout=Duration(seconds=self.tf_timeout))
                q, v = tr.transform.rotation, tr.transform.translation
                T = np.eye(4); T[:3, :3] = quat_to_R(q.x, q.y, q.z, q.w); T[:3, 3] = [v.x, v.y, v.z]
                return T
            except Exception as e:
                err = e
        self.tf_misses = getattr(self, "tf_misses", 0) + 1
        if "tf" not in self.warned or self.tf_misses % 50 == 0:
            self.warned.add("tf")
            self.get_logger().warn(f"no TF {self.map_frame} <- {frame} at the image time ({self.tf_misses} frames "
                                   f"skipped): {str(err).splitlines()[0][:160]}")
        return None

    def on_classes(self, msg):
        import json
        try:
            c = {int(k): v for k, v in json.loads(msg.data).items()}
        except Exception as e:
            self.get_logger().warn(f"bad classes JSON: {e}"); return
        if c != self.gt_classes:
            self.gt_classes = c
            self.get_logger().info(f"GT classes: {len(c)} ({', '.join(list(c.values())[:8])}...)")

    # ---- frames -> keyframes
    def on_frame(self, rgb_msg, depth_msg, info_msg, labels_msg=None):
        frame = depth_msg.header.frame_id or info_msg.header.frame_id
        st = depth_msg.header.stamp
        t_img = st.sec + st.nanosec * 1e-9
        if self.pose_source == "topic" or self.tf_latest:          # pose available now (Unity), or "latest" mode
            T = self.pose_at(frame, st)
            if T is not None:
                self.process(rgb_msg, depth_msg, info_msg, labels_msg, T, t_img)
            return
        # TF from SLAM (RTAB-Map) can lag the images by seconds: hold the frame until its pose exists.
        # Only a few frames per second are held (keyframes are rarer than that anyway).
        if t_img - self.t_last_buf < self.buffer_period:
            return
        self.t_last_buf = t_img
        self.pending.append((rgb_msg, depth_msg, info_msg, labels_msg, frame, st, t_img, time.time()))
        while len(self.pending) > self.max_pending:
            self.pending.popleft(); self.n_dropped += 1

    def drain(self):
        """process held frames in order as soon as SLAM has a pose for their time"""
        from rclpy.time import Time
        while self.pending:
            rgb_msg, depth_msg, info_msg, labels_msg, frame, st, t_img, t_in = self.pending[0]
            if self.tf.can_transform(self.map_frame, frame, Time.from_msg(st)):
                self.pending.popleft()
                T = self.pose_at(frame, st)
                if T is not None:
                    lag = time.time() - t_in
                    self.lag = lag if self.lag is None else 0.9 * self.lag + 0.1 * lag
                    self.process(rgb_msg, depth_msg, info_msg, labels_msg, T, t_img)
                continue
            if time.time() - t_in > self.max_lag:                  # its pose never came (tracking lost there)
                self.pending.popleft(); self.n_dropped += 1
                if self.n_dropped in (1, 10) or self.n_dropped % 100 == 0:
                    self.get_logger().warn(f"no pose within {self.max_lag:.0f} s for {self.n_dropped} frames "
                                           f"(is {self.map_frame} <- {frame} published? SLAM lost?)")
                continue
            break                                                  # newer frames can't be ready before this one

    def process(self, rgb_msg, depth_msg, info_msg, labels_msg, T, t_img):
        prev, self.prev_pose = getattr(self, "prev_pose", None), (T, t_img)
        if prev is not None and self.max_rot_speed > 0 and t_img - prev[1] > 1e-3:
            ang = math.degrees(math.acos(np.clip((np.trace(prev[0][:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
            if ang / (t_img - prev[1]) > self.max_rot_speed:
                return                                           # turning too fast: blurry image, shaky pose
        if t_img - self.t_last_kf < self.kf_period:
            return
        if self.last_kf is not None:
            d = np.linalg.norm(T[:3, 3] - self.last_kf[:3, 3])
            ang = math.degrees(math.acos(np.clip((np.trace(self.last_kf[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
            if d < self.kf_dist and ang < self.kf_angle and not (self.kf_still > 0 and t_img - self.t_last_kf >= self.kf_still):
                return
        try:
            rgb, depth = image_to_numpy(rgb_msg), image_to_numpy(depth_msg)
            labels = labels_to_numpy(labels_msg) if labels_msg is not None else None
        except ValueError as e:
            self.get_logger().error(str(e)); return
        if labels is not None and labels.shape != depth.shape:
            if "lsize" not in self.warned:
                self.warned.add("lsize"); self.get_logger().warn(f"labels {labels.shape} != depth {depth.shape}: ignoring labels")
            labels = None
        K = np.array(info_msg.k, float).reshape(3, 3)
        if depth.shape != rgb.shape[:2]:
            if "size" not in self.warned:
                self.warned.add("size")
                self.get_logger().warn(f"depth {depth.shape} != rgb {rgb.shape[:2]}: use ALIGNED depth "
                                       "(RealSense: align_depth.enable:=true). Resizing depth for now.")
            ys = (np.arange(rgb.shape[0]) * depth.shape[0] / rgb.shape[0]).astype(int)
            xs = (np.arange(rgb.shape[1]) * depth.shape[1] / rgb.shape[1]).astype(int)
            depth = depth[ys][:, xs]
        if self.jobs.full():
            try:
                self.jobs.get_nowait()                         # drop the older pending keyframe
            except queue.Empty:
                pass
        self.jobs.put((rgb, depth, K, T, labels))
        self.last_kf, self.t_last_kf = T, t_img

    def worker(self):
        while True:
            rgb, depth, K, T, labels = self.jobs.get()
            t0 = time.time()
            with torch.inference_mode():
                feats = self.map.ex.image_features(rgb)        # GPU, outside the lock
            feats = to_np(feats)
            with self.lock:
                n = self.map.insert(rgb, depth, K, T, features=feats, labels=labels,
                                    n_labels=None if labels is None else N_LABELS)
                self.dirty = True
                k = len(self.map.keyframes)
            if self.record:
                try:
                    save_keyframe(Path(self.out_dir) / "keyframes", self.n_rec, rgb, depth, K, T, labels, self.gt_classes)
                    self.n_rec += 1
                except Exception as e:
                    if "rec" not in self.warned:
                        self.warned.add("rec"); self.get_logger().warn(f"could not record keyframes: {e}")
            lag = "" if self.lag is None else f", pose lag {self.lag:.1f} s"
            carved = f", -{self.map.last_carved} dropped" if self.map.last_carved else ""
            if self.map.last_expired:
                carved += f", -{self.map.last_expired} expired ({', '.join(self.map.transient)})"
            if self.map.last_excluded >= 0.01:
                carved += f", {100 * self.map.last_excluded:.0f}% of pixels excluded ({', '.join(self.map.exclude)})"
            self.get_logger().info(f"keyframe {k}: +{n} pts, {self.map.n_visible}/{self.map.n} blocks shown{carved}, {time.time() - t0:.2f} s{lag} | "
                                   + depth_report(depth, self.map.min_depth, self.max_depth))

    # ---- output
    def publish(self):
        """rebuild the clouds only when something changed; republish every tick so late RViz windows see them"""
        if self.map.n == 0:
            # empty map (just started or cleared): publish empty clouds so RViz drops the previous run's points
            z3, z = np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
            empty = make_cloud(z3, z, np.zeros((0, 3), np.uint8), self.map_frame, self.get_clock().now().to_msg())
            self.pub_cloud.publish(empty); self.pub_match.publish(empty); self.pub_heat.publish(empty)
            self.pub_kf.publish(self.keyframe_msg([]))
            self.pub_blocks.publish(empty)
            return
        if self.dirty:
            with self.lock:
                pts = self.map.centers if self.render == "blocks" else self.map.points
                cols = self.map.colors
                blocks = None
                if self.pub_blocks.get_subscription_count() > 0 or self.pub_legend.get_subscription_count() > 0:
                    blocks = self.map.classify_blocks(self.classes or None)
                key = (self.prompt, self.mode, tuple(self.classes), self.map.n, len(self.map.keyframes),
                       self.threshold, self.det_block, self.det_min, self.det_rank_T)
                if self.prompt and key != self.score_key:
                    self.scores, dropped = self.map.score(self.prompt, self.mode, self.classes or None)
                    self.dets, _ = self.map.detect(self.prompt, self.classes or None, t_block=self.det_block,
                                                   min_blocks=int(self.det_min), gate=self.threshold,
                                                   rank_T=self.det_rank_T)
                    self.score_key = key
                    hit = sum(d["size"] for d in self.dets)
                    import json
                    self.score_info = String(data=json.dumps({"prompt": self.prompt, "mode": self.mode,
                                                              "threshold": self.threshold, "blocks": int(len(pts)),
                                                              "matches": int(hit), "detections": len(self.dets),
                                                              "keyframes": len(self.map.keyframes)}))
                    self.dets_msg = String(data=json.dumps({"prompt": self.prompt, "frame": self.map_frame, "detections": [
                        {"rank": i + 1, "size": d["size"], "centroid": [round(float(x), 3) for x in d["centroid"]],
                         "lo": [round(float(x), 3) for x in d["lo"]], "hi": [round(float(x), 3) for x in d["hi"]],
                         "p_gate": round(d["p_gate"], 3), "p_rank": round(d["p_rank"], 3), "cos": round(d["cos"], 4)}
                        for i, d in enumerate(self.dets)]}))
                    self.det_markers = self.detection_markers(self.dets)
                    if self.dets:
                        self.get_logger().info(f'"{self.prompt}": {len(self.dets)} detection(s): ' + ", ".join(
                            f"#{i + 1} p {d['p_rank']:.2f} (gate {d['p_gate']:.2f}, {d['size']} blocks)"
                            for i, d in enumerate(self.dets[:5])))
                    else:
                        self.get_logger().info(f'"{self.prompt}": no detections (no cluster of {int(self.det_min)}+ '
                                               f"blocks reaches {self.threshold:.2f})")
                    lo, med, hi = np.percentile(self.scores, [2, 50, 98]) if len(self.scores) else (0, 0, 0)
                    self.get_logger().info(f'"{self.prompt}" ({self.mode}): {hit} / {len(pts)} points >= {self.threshold:.2f}; '
                                           f"score p2 {lo:.3f} | median {med:.3f} | p98 {hi:.3f} | max {self.scores.max():.3f}"
                                           + (f"; not competing: {dropped}" if dropped else ""))
                kfs = list(self.map.keyframes)
                self.dirty = False
            s = self.scores if (self.prompt and self.scores is not None and len(self.scores) == len(pts)) \
                else np.zeros(len(pts), np.float32)
            # red matches = the blocks of the detections, coloured by rank (#1 red, #2 orange, #3 yellow, rest pink),
            # intensity = rank (1, 2, ...) so the planner can tell the clusters apart
            m = np.zeros(len(pts), bool)
            rank = np.zeros(len(pts), np.float32)
            if self.prompt and self.dets and len(s):
                for i, d in enumerate(self.dets):
                    r = d["rows"][d["rows"] < len(pts)]
                    m[r] = True; rank[r] = i + 1
            rank_col = np.array([(0, 0, 0), (255, 30, 30), (255, 150, 0), (255, 230, 0), (255, 120, 200)], np.uint8)
            mcol = rank_col[np.minimum(rank, 4).astype(int)]
            # heatmap: every block coloured by its score, stretched to this prompt's own 2nd-98th percentile
            # (blue = low, red = high); intensity keeps the raw score
            if self.prompt and len(s):
                lo, hi = np.percentile(s, [2, 98])
                heat = make_cloud(pts, s, turbo((s - lo) / max(hi - lo, 1e-6)), self.map_frame, None)
            else:
                heat = make_cloud(pts[:0], s[:0], cols[:0], self.map_frame, None)
            self.msgs = (make_cloud(pts, s, cols, self.map_frame, None), make_cloud(pts[m], rank[m], mcol[m], self.map_frame, None),
                         self.keyframe_msg(kfs), heat)
            if blocks is not None:
                names, label, conf, margin, _ = blocks
                pal = class_palette(len(names))
                bcol = pal[label].copy()
                bcol[conf < self.min_conf] = (110, 110, 110)
                self.blocks_msg = make_cloud(pts, conf, bcol,            # pts: read under the lock, same length as conf
                                             self.map_frame, None)
                counts = np.bincount(label[conf >= self.min_conf], minlength=len(names))
                import json
                self.legend_msg = String(data=json.dumps({
                    "classes": [{"name": n, "rgb": pal[k].tolist(), "blocks": int(counts[k])} for k, n in enumerate(names)],
                    "min_conf": self.min_conf, "voxel": self.map.voxel}))
        stamp = self.get_clock().now().to_msg()
        for msg, pub in zip(self.msgs, (self.pub_cloud, self.pub_match, self.pub_kf, self.pub_heat)):
            msg.header.stamp = stamp
            pub.publish(msg)
        if self.score_info is not None and self.prompt:
            self.pub_info.publish(self.score_info)
        if self.dets_msg is not None and self.prompt:
            self.pub_dets.publish(self.dets_msg)
        if self.det_markers is not None:
            for mk in self.det_markers.markers:
                mk.header.stamp = stamp
            self.pub_det_mk.publish(self.det_markers)
        if self.blocks_msg is not None:
            self.blocks_msg.header.stamp = stamp
            self.pub_blocks.publish(self.blocks_msg)
        if self.legend_msg is not None:
            self.pub_legend.publish(self.legend_msg)

    def detection_markers(self, dets):
        """a see-through box + a label "#1 chair 0.82" per detection (deletes the previous ones first)"""
        from visualization_msgs.msg import Marker, MarkerArray
        ma = MarkerArray()
        clear = Marker(); clear.header.frame_id = self.map_frame; clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        cols = [(1.0, 0.12, 0.12), (1.0, 0.6, 0.0), (1.0, 0.9, 0.0), (1.0, 0.47, 0.78)]
        for i, d in enumerate(dets[:10]):
            c = cols[min(i, 3)]
            box = Marker(); box.header.frame_id = self.map_frame; box.ns, box.id = "detections", 2 * i
            box.type, box.action = Marker.CUBE, Marker.ADD
            ctr, size = (d["lo"] + d["hi"]) / 2, d["hi"] - d["lo"]
            box.pose.position.x, box.pose.position.y, box.pose.position.z = map(float, ctr)
            box.pose.orientation.w = 1.0
            box.scale.x, box.scale.y, box.scale.z = map(float, np.maximum(size, 0.05))
            box.color.r, box.color.g, box.color.b, box.color.a = (*c, 0.25)
            txt = Marker(); txt.header.frame_id = self.map_frame; txt.ns, txt.id = "detections", 2 * i + 1
            txt.type, txt.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            txt.pose.position.x, txt.pose.position.y = float(ctr[0]), float(ctr[1])
            txt.pose.position.z = float(d["hi"][2] + 0.15)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.15
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = (*c, 1.0)
            txt.text = f"#{i + 1} {self.prompt} {d['p_rank']:.2f}"
            ma.markers.append(box); ma.markers.append(txt)
        return ma

    def keyframe_msg(self, kfs):
        pa = PoseArray(); pa.header.frame_id = self.map_frame
        for T in kfs:
            ps = Pose(); ps.position.x, ps.position.y, ps.position.z = map(float, T[:3, 3])
            # PoseArray arrows point along +x: show the camera's viewing direction (optical +z)
            R = T[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]).T
            ps.orientation.x, ps.orientation.y, ps.orientation.z, ps.orientation.w = R_to_quat(R)
            pa.poses.append(ps)
        return pa

    def srv_save(self, req, res):
        if self.map.n == 0:
            res.success, res.message = False, "map is empty: nothing saved (no keyframes yet: camera + pose running?)"
            self.get_logger().warn(res.message)
            return res
        with self.lock:
            out = self.map.save(self.out_dir)
            if self.gt_classes:
                import json
                (Path(self.out_dir) / "gt_classes.json").write_text(json.dumps({str(k): v for k, v in self.gt_classes.items()}))
        res.success, res.message = True, (f"saved {out} ({self.map.n} voxels, {len(self.map.keyframes)} keyframes"
                                          + (", recorded in keyframes/" if self.record else "")
                                          + ")")
        self.get_logger().info(res.message)
        return res

    def srv_snapshot(self, req, res):
        """quick uncompressed copy of the map as it is now, in <out_dir>/snapshot/ (prompt_drive.py --live).
        message = that folder"""
        with self.lock:
            if self.map.n == 0:
                res.success, res.message = False, "map is empty"
                return res
            out = self.map.save(Path(self.out_dir) / "snapshot", compress=False)
        res.success, res.message = True, str(Path(out).parent)
        return res

    def srv_clear(self, req, res):
        with self.lock:
            self.map = OnlineEmbeddingMap(self.map.ex, backbone=self.backbone, voxel=self.voxel,
                                          max_depth=self.max_depth, stride=self.stride,
                                      weight=self.weight, max_weight=self.max_weight, edge=self.edge,
                                      carve=self.carve, carve_margin=self.carve_margin, carve_min=int(self.carve_min),
                                      exclude=parse_classes(self.exclude),
                                      exclude_vocab=self.classes or None, exclude_margin=self.exclude_margin,
                                      transient=parse_classes(self.transient), transient_ttl=int(self.transient_ttl),
                                      occupancy=self.occupancy, l_hit=self.l_hit, l_miss=self.l_miss, l_min=self.l_min,
                                      l_max=self.l_max, l_show=self.l_show, l_drop=self.l_drop)
            self.last_kf, self.dirty = None, True
        res.success, res.message = True, "map cleared"
        return res


def turbo(t):
    """Turbo colour map (Google's polynomial fit): t in [0, 1] -> (N, 3) uint8, blue -> green -> red"""
    t = np.clip(np.asarray(t, np.float64), 0, 1)
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return (np.clip(np.stack([r, g, b], 1), 0, 1) * 255).astype(np.uint8)


def parse_classes(text):
    return [c.strip().lower() for c in str(text).replace(";", ",").split(",") if c.strip()]


# distinct, colourblind-friendly-ish colours for block classes (repeats after 20)
_PALETTE = np.array([
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120), (152, 223, 138), (255, 152, 150),
    (197, 176, 213), (196, 156, 148), (247, 182, 210), (219, 219, 141), (158, 218, 229), (57, 59, 121), (99, 121, 57)],
    np.uint8)


def class_palette(k):
    return _PALETTE[np.arange(k) % len(_PALETTE)]


def depth_report(depth, dmin, dmax):
    """one line: where the depth pixels went. 'no hit' = 0/NaN (Unity: ray hit no collider or past maxDistance)"""
    d = np.asarray(depth, float)
    n = d.size
    nohit = ~np.isfinite(d) | (d <= 0)
    near = ~nohit & (d <= dmin)
    far = ~nohit & (d >= dmax)
    used = ~nohit & ~near & ~far
    med = f"{np.median(d[used]):.1f}" if used.any() else "-"
    p95 = f"{np.percentile(d[~nohit], 95):.1f}" if (~nohit).any() else "-"
    return (f"depth used {used.sum() / n:.0%} (median {med} m), beyond max_depth {far.sum() / n:.0%}, "
            f"no hit {nohit.sum() / n:.0%}, too close {near.sum() / n:.0%}, 95th pct of hits {p95} m")


N_LABELS = 256          # GT class ids above this are ignored in the vote


def save_keyframe(folder, i, rgb, depth, K, T, labels=None, classes=None):
    import json
    folder.mkdir(parents=True, exist_ok=True)
    extra = {}
    if labels is not None:
        extra["labels"] = np.asarray(labels, np.uint16)
    if classes:
        extra["classes"] = np.array(json.dumps({str(k): v for k, v in classes.items()}))
    np.savez_compressed(folder / f"kf_{i:04d}.npz", rgb=rgb, depth=np.asarray(depth, np.float32),
                        K=np.asarray(K, float), T_world_cam=np.asarray(T, float), **extra)


def main():
    rclpy.init()
    node = SemanticMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
