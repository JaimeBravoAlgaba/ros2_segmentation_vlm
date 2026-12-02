#!/usr/bin/env python3
"""
Type prompts for the live semantic map, one per line, and see how many points match.
No conda needed (only ROS):

    source /opt/ros/humble/setup.bash
    ros2 run ros2_segmentation_vlm semantic_map_console

At the prompt:
    chair                 look for "chair" (RViz recolours the map, matches = red boxes)
    t 0.4                 detection gate: a cluster's own probability must reach this (default 0.5)
    set det_block 0.3     candidate blocks (lenient), set det_min 5 = smallest cluster, set det_rank_T 100
    mode cosine           score = raw cosine similarity (heatmap of the plain similarity)
    mode prob             score = probability the prompt beats the other classes (default)
    classes floor, wall, table, chair, mug     block classes (cosine matrix); "classes" alone = ontology
    legend                class colours + how many blocks each (block map)
    conf 0.3              blocks less confident than this go grey
    save                  save the map (embedded_map.npz in the run folder)
    clear                 start the map over
    quit
"""
import threading, time

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
import json


class Console(Node):
    def __init__(self):
        super().__init__("prompt_console")
        self.pub = self.create_publisher(String, "/semantic_map/prompt", 10)
        self.n_match = self.n_all = None
        self.t_match = self.t_all = 0.0
        self.create_subscription(PointCloud2, "/semantic_map/matches", self.on_match, 1)
        self.create_subscription(PointCloud2, "/semantic_map/cloud", self.on_all, 1)
        self.legend = None
        self.create_subscription(String, "/semantic_map/legend", lambda m: setattr(self, "legend", m.data), 1)
        self.dets, self.t_dets = None, 0.0
        self.create_subscription(String, "/semantic_map/detections", self.on_dets, 1)

    def on_dets(self, m):
        try:
            self.dets, self.t_dets = json.loads(m.data), time.time()
        except ValueError:
            pass

    def on_match(self, m):
        self.n_match, self.t_match = m.width * m.height, time.time()

    def on_all(self, m):
        self.n_all, self.t_all = m.width * m.height, time.time()

    def call(self, srv, typ, req):
        cli = self.create_client(typ, srv)
        if not cli.wait_for_service(timeout_sec=2.0):
            return None
        fut = cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 30:
            time.sleep(0.05)
        return fut.result()


def main():
    rclpy.init()
    node = Console()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(__doc__.split("At the prompt:")[1].rstrip())
    while True:
        try:
            line = input("prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("quit", "exit", "q"):
            break
        if line in ("save", "clear"):
            r = node.call(f"/semantic_map/{line}", Trigger, Trigger.Request())
            print("  " + (r.message if r else "mapper not running?"))
            continue
        head, _, rest = line.partition(" ")
        if head == "set" and len(rest.split()) == 2:
            name, val = rest.split()
            try:
                v = float(val)
            except ValueError:
                print("  set <param> <number>, e.g. set det_min 8"); continue
            req = SetParameters.Request()
            req.parameters = [Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=v))]
            r = node.call("/semantic_mapper/set_parameters", SetParameters, req)
            ok = r is not None and all(x.successful for x in r.results)
            print(f"  {name} = {v}" if ok else f"  couldn't set {name} (mapper running? int params: give e.g. 8.0)")
            continue
        if head == "mode":
            if rest.strip() not in ("cosine", "prob"):
                print("  mode cosine | mode prob"); continue
            req = SetParameters.Request()
            req.parameters = [Parameter(name="mode", value=ParameterValue(type=ParameterType.PARAMETER_STRING,
                                                                          string_value=rest.strip()))]
            r = node.call("/semantic_mapper/set_parameters", SetParameters, req)
            print(f"  mode {rest.strip()}" if r else "  mapper not running?")
            continue
        if head in ("classes", "conf"):
            name, typ = ("classes", ParameterType.PARAMETER_STRING) if head == "classes" else ("min_conf", ParameterType.PARAMETER_DOUBLE)
            if head == "conf":
                try:
                    val = ParameterValue(type=typ, double_value=float(rest))
                except ValueError:
                    print("  conf <number>, e.g. conf 0.3"); continue
            else:
                val = ParameterValue(type=typ, string_value=rest.strip())
            req = SetParameters.Request(); req.parameters = [Parameter(name=name, value=val)]
            r = node.call("/semantic_mapper/set_parameters", SetParameters, req)
            print(f"  {name} = {rest.strip() or 'ontology'}" if r else "  mapper not running?")
            continue
        if line == "legend":
            if not node.legend:
                print("  no legend yet (block map: add the 'blocks' display in RViz, or wait a second)"); continue
            import json
            d = json.loads(node.legend)
            for c in sorted(d["classes"], key=lambda c: -c["blocks"]):
                r, g, b = c["rgb"]
                print(f"  \033[48;2;{r};{g};{b}m    \033[0m {c['name']:<16} {c['blocks']} blocks")
            continue
        if line.split()[0] in ("t", "threshold") and len(line.split()) == 2:
            try:
                v = float(line.split()[1])
            except ValueError:
                print("  t <number>, e.g. t 0.4"); continue
            req = SetParameters.Request()
            req.parameters = [Parameter(name="threshold", value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE,
                                                                               double_value=v))]
            r = node.call("/semantic_mapper/set_parameters", SetParameters, req)
            print(f"  threshold {v}" if r else "  mapper not running?")
            continue
        t0 = time.time()
        node.pub.publish(String(data=line))
        while time.time() - t0 < 4 and not (node.t_dets > t0 + 0.05 and node.dets and node.dets.get("prompt") == line):
            time.sleep(0.05)
        d = node.dets if (node.t_dets > t0 and node.dets and node.dets.get("prompt") == line) else None
        if d is None:
            print("  sent (no answer from the mapper yet: is it running?)")
        elif not d["detections"]:
            print(f"  no detections of \"{line}\" (no cluster passes the gate; try t 0.4)")
        else:
            print(f"  {len(d['detections'])} detection(s) of \"{line}\":")
            for x in d["detections"][:8]:
                c = x["centroid"]
                print(f"   #{x['rank']}  p {x['p_rank']:.2f}  gate {x['p_gate']:.2f}  {x['size']} blocks  "
                      f"at ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
