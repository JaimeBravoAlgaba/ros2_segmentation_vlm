# Live open-vocabulary block map, one command:
#   robot link (zip_recv: compressed RGB-D + robot odometry from the robot, on this PC's clock)
#   + camera mount TF (base_link -> camera_link)
#   + RTAB-Map on the robot's odometry (loop closures, TF map -> odom)
#   + semantic map node (PE embeddings -> grid blocks, occupancy filter, prompts)
#   + RViz
#
#   ros2 launch ros2_segmentation_vlm semantic_map.launch.py
#   ros2 launch ros2_segmentation_vlm semantic_map.launch.py cam_x:=0.28 cam_pitch:=0.26 classes:="floor, wall, chair"
#   ros2 launch ros2_segmentation_vlm semantic_map.launch.py link:=false rgb_topic:=/camera/color/image_raw ...
#
# On the robot (Go2, see docs/semantic_map.md): camera node, robot_link/odom_udp.py, robot_link/zip_send.py.
# Then, each in its own terminal: ros2 run ros2_segmentation_vlm semantic_map_console | semantic_map_planner
#
# The semantic map node needs torch + open_clip (PE). `python` = the interpreter that has them (a conda env:
# its lib/ goes first on LD_LIBRARY_PATH, or it loads the system OpenSSL and fails).
import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = "ros2_segmentation_vlm"


def arg(name, context):
    return LaunchConfiguration(name).perform(context)


def on(name, context):
    return arg(name, context).lower() in ("true", "1")


def default_python():
    for env in ("nico_clip", "semantic_map"):
        for base in (Path.home() / "miniconda3", Path.home() / "anaconda3"):
            py = base / "envs" / env / "bin" / "python"
            if py.exists():
                return str(py)
    return "python3"


def setup(context):
    out = []
    share = get_package_share_directory(PKG)
    if on("link", context):
        out.append(Node(package=PKG, executable="zip_recv", name="zip_recv", output="screen",
                        additional_env={"PYTHONNOUSERSITE": "1"}))
    if on("mount_tf", context):
        out.append(Node(package="tf2_ros", executable="static_transform_publisher", name="camera_mount_tf",
                        arguments=["--x", arg("cam_x", context), "--y", arg("cam_y", context), "--z", arg("cam_z", context),
                                   "--roll", "0", "--pitch", arg("cam_pitch", context), "--yaw", "0",
                                   "--frame-id", arg("base_frame", context), "--child-frame-id", "camera_link"]))
    if on("rtabmap", context):
        ext = on("robot_odom", context)
        la = {"rtabmap_args": "--delete_db_on_start", "rgb_topic": arg("rgb_topic", context),
              "depth_topic": arg("depth_topic", context), "camera_info_topic": arg("info_topic", context),
              "frame_id": arg("base_frame", context) if ext else "camera_link",
              "approx_sync": "true" if ext else "false", "rgbd_sync": "true", "qos": "2",
              "topic_queue_size": "50", "sync_queue_size": "50",
              "rtabmap_viz": arg("rtabmap_viz", context), "rviz": "false"}
        if ext:
            la.update({"visual_odometry": "false", "odom_topic": arg("odom_topic", context)})
        else:
            la["odom_args"] = "--Vis/MaxFeatures 1000 --Vis/MinInliers 12 --OdomF2M/MaxSize 2000"
        out.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("rtabmap_launch"),
                                                       "launch", "rtabmap.launch.py")),
            launch_arguments=la.items()))
    py = arg("python", context) or default_python()
    env = dict(os.environ)
    if Path(py).is_absolute() and (Path(py).parent.parent / "conda-meta").exists():
        env["LD_LIBRARY_PATH"] = f"{Path(py).parent.parent / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
    site = next(Path(get_package_prefix(PKG)).glob("lib/python3*/site-packages"), None)
    if site is not None:
        env["PYTHONPATH"] = f"{site}:{env.get('PYTHONPATH', '')}"
    cmd = [py, "-m", f"{PKG}.semantic_map.mapper_node", "--ros-args",
           "-p", f"rgb_topic:={arg('rgb_topic', context)}", "-p", f"depth_topic:={arg('depth_topic', context)}",
           "-p", f"info_topic:={arg('info_topic', context)}", "-p", "pose_source:=tf",
           "-p", f"max_depth:={float(arg('max_depth', context))}", "-p", f"voxel:={float(arg('voxel', context))}",
           "-p", "weight:=view_depth", "-p", "max_weight:=20.0", "-p", "kf_angle:=10.0", "-p", "kf_still:=3.0",
           "-p", "max_rot_speed:=20.0"]
    if arg("classes", context):
        cmd += ["-p", f"classes:={arg('classes', context)}"]
    elif arg("semantic_classes_path", context):
        cmd += ["-p", f"semantic_classes_path:={arg('semantic_classes_path', context)}"]
    out.append(ExecuteProcess(cmd=cmd, env=env, output="screen", name="semantic_mapper"))
    if on("rviz", context):
        out.append(Node(package="rviz2", executable="rviz2", name="semantic_map_rviz", output="screen",
                        arguments=["-d", os.path.join(share, "rviz", "semantic_map.rviz")]))
    return out


def generate_launch_description():
    d = [("link", "true", "start zip_recv (images + robot odometry arrive compressed from the robot)"),
         ("rgb_topic", "/cam/color/image_raw", ""), ("depth_topic", "/cam/depth/image_raw", ""),
         ("info_topic", "/cam/color/camera_info", ""), ("odom_topic", "/cam/odom", ""),
         ("robot_odom", "true", "RTAB-Map uses the robot's odometry (false = visual odometry, handheld)"),
         ("base_frame", "base_link", ""),
         ("mount_tf", "true", "publish base_link -> camera_link from cam_x/y/z/pitch"),
         ("cam_x", "0.30", "camera forward of base_link (m), MEASURE"), ("cam_y", "0.0", ""),
         ("cam_z", "0.08", "camera above base_link (m), MEASURE"), ("cam_pitch", "0.0", "rad, + = tilted down"),
         ("rtabmap", "true", ""), ("rtabmap_viz", "true", "RTAB-Map's viewer (red = tracking lost)"),
         ("python", "", "interpreter with torch + open_clip for the semantic map node (default: conda env nico_clip)"),
         ("classes", "floor, wall, door, desk, chair, person, robot, cabinet, box, cable, ceiling", "block classes"),
         ("semantic_classes_path", "", "use the names of a semantic_classes JSON instead (set classes:=\"\")"),
         ("max_depth", "3.0", ""), ("voxel", "0.05", "block size (m)"), ("rviz", "true", "")]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=v, description=h) for n, v, h in d]
                             + [OpaqueFunction(function=setup)])
