#!/usr/bin/env python3
"""
Plan a path from the robot to whatever you type, on the live block map. PLANS ONLY: it never sends anything to
the robot (no /cmd_vel, no Nav2 goals). The path, goal and the grid it planned on are drawn in RViz.

    source /opt/ros/humble/setup.bash               # no conda needed: it reads what semantic_mapper publishes
    ros2 run ros2_segmentation_vlm semantic_map_planner
    ros2 run ros2_segmentation_vlm semantic_map_planner --ros-args -p standoff:=1.2 -p base_height:=0.30

At the prompt:
    chair                 plan to the nearest chair (sets the mapper's prompt too)
    next / prev           go for the next / previous detection in the mapper's ranking (default: #1)
    pick nearest          instead of the ranking: nearest (by path length) | biggest | farthest | rank
    standoff 1.2          stop this far (m) from objects (things you can walk on: the goal is ON them)
    unknown on            allow planning through space the camera hasn't seen yet (off by default;
                          when no path exists without it, the planner says so and tries once with it)
    replan                plan again now (it also replans every replan_period s while a prompt is set)
    clear                 forget the prompt and the path
    quit

How it plans (one map frame, metres):
  robot     TF map -> base_frame (base_link with the Go2 odometry setup; camera_link handheld)
  floor     z = robot z - base_height, refined to the densest block layer near it
  grid      cells of `cell` m from the shown blocks (/semantic_map/cloud): a block between step and
            clearance above the floor = obstacle; a block at floor height = walkable floor; nothing = unknown.
            The robot's own footprint (the camera can't see under it) counts as floor.
            Obstacles are inflated by `inflate` m (no-go) plus a `soft` m band that costs extra.
  target    the mapper's ranked detections (/semantic_map/matches, intensity = rank; see detect() in
            online_map.py: lenient candidate blocks -> clusters -> each cluster gated on its own probability ->
            softmax across clusters). Default: the best reachable one; `next` steps down the ranking. A blob at floor height (a rug, a floor patch) is walkable: the goal is on it.
            Anything else (chair, door, person): the goal is a free cell `standoff` m from it, facing it.
  path      Dijkstra from the robot over the grid, the reachable goal picked by `pick`, then shortcut where
            the straight line is clear.
Publishes /semantic_plan/path (nav_msgs/Path), /semantic_plan/goal (PoseStamped), /semantic_plan/grid
(OccupancyGrid: 0 floor, 50 near obstacles, 100 no-go, -1 unknown), /semantic_plan/target (Marker).
"""
import heapq
import json
import math
import sys
import threading
import time

import numpy as np

# ------------------------------------------------------------------ planning core (numpy only, testable offline)

FREE, UNKNOWN, OBST = 0, 1, 2


def disk(r_cells):
    r = int(math.ceil(r_cells))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    keep = dx * dx + dy * dy <= r_cells * r_cells + 1e-9
    return list(zip(dy[keep].tolist(), dx[keep].tolist()))


def dilate(mask, r_cells):
    """binary dilation by a disk (pure numpy, shifted ORs)"""
    if r_cells <= 0:
        return mask.copy()
    H, W = mask.shape
    out = np.zeros_like(mask)
    for dy, dx in disk(r_cells):
        ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
        xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
        out[yd, xd] |= mask[ys, xs]
    return out


def floor_height(points, z_guess, band=0.2, bin_=0.02):
    """densest layer of blocks within +-band of the guess (the floor), else the guess"""
    z = points[:, 2]
    near = z[np.abs(z - z_guess) < band]
    if len(near) < 20:
        return z_guess
    h, e = np.histogram(near, bins=np.arange(z_guess - band, z_guess + band + bin_, bin_))
    k = int(h.argmax())
    return float(0.5 * (e[k] + e[k + 1]))


class Grid:
    def __init__(self, points, robot_xy, floor_z, cell=0.1, step=0.12, clearance=0.55, floor_tol=0.08,
                 inflate=0.35, soft=0.3, footprint=0.4, margin=2.0):
        self.cell, self.floor_z = cell, floor_z
        xy = points[:, :2] if len(points) else np.zeros((0, 2))
        lo = np.minimum(xy.min(0) if len(xy) else robot_xy, robot_xy) - margin
        hi = np.maximum(xy.max(0) if len(xy) else robot_xy, robot_xy) + margin
        self.origin = lo
        self.W, self.H = (np.ceil((hi - lo) / cell).astype(int) + 1).tolist()
        h = points[:, 2] - floor_z if len(points) else np.zeros(0)
        ij = self.to_cell(xy) if len(xy) else np.zeros((0, 2), int)
        floor = np.zeros((self.H, self.W), bool)
        obst = np.zeros((self.H, self.W), bool)
        f = np.abs(h) <= floor_tol
        o = (h > step) & (h < clearance)
        floor[ij[f, 1], ij[f, 0]] = True
        obst[ij[o, 1], ij[o, 0]] = True
        r = self.to_cell(np.asarray(robot_xy)[None])[0]
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        under = (xx - r[0]) ** 2 + (yy - r[1]) ** 2 <= (footprint / cell) ** 2
        floor |= under & ~obst
        self.state = np.full((self.H, self.W), UNKNOWN, np.int8)
        self.state[floor] = FREE
        self.state[obst] = OBST
        self.obst = obst
        self.lethal = dilate(obst, inflate / cell)
        self.near = dilate(obst, (inflate + soft) / cell) & ~self.lethal

    def to_cell(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / self.cell).astype(int)

    def to_xy(self, ij):
        return self.origin + (np.asarray(ij, float) + 0.5) * self.cell

    def inside(self, i, j):
        return 0 <= i < self.W and 0 <= j < self.H

    def cost_grid(self, allow_unknown, unknown_cost=3.0, near_cost=3.0):
        """per-cell multiplier, inf = not allowed"""
        c = np.ones((self.H, self.W))
        c[self.near] += near_cost
        if allow_unknown:
            c[self.state == UNKNOWN] += unknown_cost
        else:
            c[self.state == UNKNOWN] = np.inf
        c[self.lethal] = np.inf
        return c

    def dijkstra(self, start_ij, cost):
        dist = np.full((self.H, self.W), np.inf)
        parent = np.full((self.H, self.W, 2), -1, np.int32)
        i0, j0 = start_ij
        dist[j0, i0] = 0.0
        pq = [(0.0, i0, j0)]
        nb = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
              (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        while pq:
            d, i, j = heapq.heappop(pq)
            if d > dist[j, i]:
                continue
            for di, dj, L in nb:
                a, b = i + di, j + dj
                if 0 <= a < self.W and 0 <= b < self.H:
                    c = cost[b, a]
                    if c == np.inf:
                        continue
                    nd = d + L * self.cell * 0.5 * (cost[j, i] + c)
                    if nd < dist[b, a]:
                        dist[b, a] = nd
                        parent[b, a] = (i, j)
                        heapq.heappush(pq, (nd, a, b))
        return dist, parent

    def line_clear(self, a, b, cost):
        """straight line a -> b allowed: never through no-go cells, and through costlier cells (near obstacles,
        unseen space) only if both ends are already that costly"""
        lim = max(cost[a[1], a[0]], cost[b[1], b[0]])
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
        for t in np.linspace(0, 1, n + 1):
            i = int(round(a[0] + (b[0] - a[0]) * t)); j = int(round(a[1] + (b[1] - a[1]) * t))
            if not cost[j, i] <= lim + 1e-9:
                return False
        return True


def blobs(points, cell, min_blocks=5):
    """group target blocks into blobs: connected 2D cells (8-neighbours). Returns list of index arrays."""
    if len(points) == 0:
        return []
    ij = np.floor(points[:, :2] / cell).astype(int)
    cells = {}
    for k, c in enumerate(map(tuple, ij)):
        cells.setdefault(c, []).append(k)
    seen, out = set(), []
    for c in cells:
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            x, y = stack.pop()
            comp.extend(cells[(x, y)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (x + dx, y + dy)
                    if n in cells and n not in seen:
                        seen.add(n); stack.append(n)
        if len(comp) >= min_blocks:
            out.append(np.array(comp))
    return out


def plan(all_points, target_points, robot_xyz, base_height=0.30, cell=0.1, standoff=1.0, pick="rank",
         allow_unknown=False, min_blocks=5, walk_tol=0.10, groups=None, rank_from=0, **grid_kw):
    """-> dict(ok, msg, path (N,2), goal (x, y, yaw), floor_z, grid, blob (points), rank, info)
    groups: index arrays into target_points, best first (the mapper's ranked detections); without them, the
    target blocks are grouped here. pick: rank (the best reachable detection from rank_from on) | nearest
    (by path) | biggest | farthest"""
    rxy = np.asarray(robot_xyz[:2], float)
    fz = floor_height(all_points, robot_xyz[2] - base_height) if len(all_points) else robot_xyz[2] - base_height
    g = Grid(all_points, rxy, fz, cell=cell, **grid_kw)
    out = {"ok": False, "grid": g, "floor_z": fz, "path": None, "goal": None, "blob": None}
    if groups is None:
        groups = blobs(target_points, cell, min_blocks)
        if pick == "rank":
            pick = "nearest"
    if not groups:
        out["msg"] = f"no matches big enough ({len(target_points)} matching blocks, need blobs of {min_blocks}+)"
        return out
    start = g.to_cell(rxy[None])[0]
    tries = [allow_unknown] if allow_unknown else [False, True]
    for unk in tries:
        cost = g.cost_grid(unk)
        cost[start[1], start[0]] = 1.0                       # where the robot stands is always allowed
        dist, parent = g.dijkstra(tuple(start), cost)
        cands, cands_rank = [], []
        for b in groups:
            P = target_points[b]
            walk = np.median(np.abs(P[:, 2] - fz)) <= walk_tol
            cen = P[:, :2].mean(0)
            if walk:                                         # on it: its own cells
                ij = np.unique(g.to_cell(P[:, :2]), axis=0)
                ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < g.W) & (ij[:, 1] >= 0) & (ij[:, 1] < g.H)]
                d = dist[ij[:, 1], ij[:, 0]]
            else:                                            # a ring `standoff` m around it
                lo, hi = g.to_cell(P[:, :2].min(0) - standoff - 0.3), g.to_cell(P[:, :2].max(0) + standoff + 0.3) + 1
                lo = np.maximum(lo, 0); hi = np.minimum(hi, [g.W, g.H])
                yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
                ij = np.stack([xx.ravel(), yy.ravel()], 1)
                if len(ij) == 0:
                    cands_rank.append(1)
                    continue
                c = g.to_xy(ij)
                S = P[:, :2][np.random.default_rng(0).choice(len(P), min(len(P), 400), replace=False)]
                dmin = np.min(np.linalg.norm(c[:, None, :] - S[None], axis=2), 1)
                ring = np.abs(dmin - standoff) <= max(0.15, cell)
                ij = ij[ring]
                d = dist[ij[:, 1], ij[:, 0]]
            ok = np.isfinite(d)
            if ok.any():
                k = int(np.argmin(np.where(ok, d, np.inf)))
                cands.append(dict(blob=b, walk=walk, cen=cen, goal=tuple(ij[k]), cost=float(d[k]), size=len(b),
                                  rank=len(cands_rank)))
            cands_rank.append(1)
        if cands:
            break
    if not cands:
        out["msg"] = (f"{len(groups)} blob(s) found but none reachable"
                      + ("" if allow_unknown else " (even through unseen space)"))
        return out
    if pick == "rank":
        later = [c for c in cands if c["rank"] >= rank_from]
        c = min(later or cands, key=lambda c: c["rank"])
    elif pick == "biggest":
        c = max(cands, key=lambda c: c["size"])
    elif pick == "farthest":
        c = max(cands, key=lambda c: c["cost"])
    else:
        c = min(cands, key=lambda c: c["cost"])
    cells = [c["goal"]]
    while tuple(cells[-1]) != tuple(start):
        p = parent[cells[-1][1], cells[-1][0]]
        if p[0] < 0:
            break
        cells.append((int(p[0]), int(p[1])))
    cells = cells[::-1]
    short = [cells[0]]                                       # shortcut where the straight line stays as cheap
    k = 0
    while k < len(cells) - 1:
        m = len(cells) - 1
        while m > k + 1 and not g.line_clear(cells[k], cells[m], cost):
            m -= 1
        short.append(cells[m]); k = m
    path = g.to_xy(np.array(short))
    gx, gy = path[-1]
    if c["walk"] or len(path) < 2:
        yaw = math.atan2(path[-1][1] - path[-2][1], path[-1][0] - path[-2][0]) if len(path) >= 2 else 0.0
    else:
        yaw = math.atan2(c["cen"][1] - gy, c["cen"][0] - gx)   # face the thing
    length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0
    used_unknown = bool(np.any(g.state[np.array(cells)[:, 1], np.array(cells)[:, 0]] == UNKNOWN))
    out.update(ok=True, path=path, goal=(gx, gy, yaw), blob=target_points[c["blob"]], rank=c["rank"],
               msg=(f"{len(groups)} candidate(s), chose " + (f"#{c['rank'] + 1}" if pick == "rank" else pick)
                    + f" ({c['size']} blocks, "
                    f"{'walkable: goal on it' if c['walk'] else f'goal {standoff:.1f} m off, facing it'}); "
                    f"path {length:.1f} m, {len(path)} waypoints"
                    + ("; CROSSES UNSEEN SPACE" if used_unknown else "")))
    return out


# ------------------------------------------------------------------ ROS node

def cloud_xyz(msg, with_intensity=False):
    off = {f.name: f.offset for f in msg.fields}
    if msg.width * msg.height == 0:
        z = np.zeros((0, 3), np.float32)
        return (z, np.zeros(0, np.float32)) if with_intensity else z
    a = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
    col = lambda k: a[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0]
    xyz = np.stack([col(k) for k in ("x", "y", "z")], 1)
    return (xyz, col("intensity")) if with_intensity else xyz


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
    from rclpy.duration import Duration
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from nav_msgs.msg import Path, OccupancyGrid
    from geometry_msgs.msg import PoseStamped
    from visualization_msgs.msg import Marker
    import tf2_ros

    class Planner(Node):
        def __init__(self):
            super().__init__("prompt_plan")
            P = lambda n, d: self.declare_parameter(n, d).value
            self.map_frame, self.base_frame = P("map_frame", "map"), P("base_frame", "base_link")
            self.kw = dict(base_height=float(P("base_height", 0.30)), cell=float(P("cell", 0.10)),
                           standoff=float(P("standoff", 1.0)), min_blocks=int(P("min_blocks", 5)),
                           step=float(P("step", 0.12)), clearance=float(P("clearance", 0.55)),
                           inflate=float(P("inflate", 0.35)), soft=float(P("soft", 0.30)))
            self.pick, self.allow_unknown = P("pick", "rank"), bool(P("unknown", False))
            self.rank_from = 0                                 # `next` / `prev` step through the ranking
            self.replan_period = float(P("replan_period", 2.0))
            self.all = self.match = None
            self.info, self.prompt, self.want_plan, self.last_msg = None, "", False, ""
            self.plan_at = None
            self.lock = threading.Lock()
            self.tf = tf2_ros.Buffer(); tf2_ros.TransformListener(self.tf, self, spin_thread=True)
            self.create_subscription(PointCloud2, "/semantic_map/cloud", lambda m: setattr(self, "all", m), 1)
            self.create_subscription(PointCloud2, "/semantic_map/matches", lambda m: setattr(self, "match", m), 1)
            self.create_subscription(String, "/semantic_map/score_info", self.on_info, 1)
            self.pub_prompt = self.create_publisher(String, "/semantic_map/prompt", 1)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
            self.pub_path = self.create_publisher(Path, "/semantic_plan/path", latched)
            self.pub_goal = self.create_publisher(PoseStamped, "/semantic_plan/goal", latched)
            self.pub_grid = self.create_publisher(OccupancyGrid, "/semantic_plan/grid", latched)
            self.pub_mark = self.create_publisher(Marker, "/semantic_plan/target", latched)
            self.last_plan = 0.0
            self.create_timer(0.2, self.tick)

        def on_info(self, m):
            try:
                d = json.loads(m.data)
            except ValueError:
                return
            if self.prompt and d.get("prompt") == self.prompt and (self.info is None or d != self.info):
                first = self.info is None
                self.info = d
                if first:                                    # let the matching clouds of this prompt arrive too
                    self.plan_at = time.time() + 0.4

        def robot(self):
            for f in (self.base_frame, "base_link", "camera_link"):
                try:
                    t = self.tf.lookup_transform(self.map_frame, f, Time(), timeout=Duration(seconds=0.2))
                    p = t.transform.translation
                    return np.array([p.x, p.y, p.z]), f
                except Exception:
                    continue
            return None, None

        def set_prompt(self, text):
            with self.lock:
                self.prompt, self.info, self.want_plan, self.plan_at = text, None, False, None
                self.rank_from = 0
                self.last_msg = ""
            self.pub_prompt.publish(String(data=text))

        def tick(self):
            now = time.time()
            due = self.plan_at is not None and now >= self.plan_at
            if self.want_plan or due or (self.prompt and self.info and self.plan_at is None and self.replan_period > 0
                                         and now - self.last_plan > self.replan_period):
                self.want_plan, self.plan_at = False, None
                self.last_plan = now
                self.run()

        def run(self):
            if not self.prompt or self.all is None or self.match is None:
                return
            r, frame = self.robot()
            if r is None:
                self.say(f"no pose: TF {self.map_frame} -> {self.base_frame} missing (is RTAB-Map tracking?)")
                return
            A = cloud_xyz(self.all)
            M, rank = cloud_xyz(self.match, with_intensity=True)
            # the mapper's matches = its ranked detections; intensity = rank (1 = best)
            ranks = sorted({int(x) for x in np.round(rank) if x >= 1})
            groups = [np.nonzero(np.round(rank) == k)[0] for k in ranks] if ranks else None
            res = plan(A, M, r, pick=self.pick, allow_unknown=self.allow_unknown, groups=groups,
                       rank_from=self.rank_from, **self.kw)
            self.publish(res)
            self.say(f'"{self.prompt}": ' + res["msg"])

        def say(self, text):
            if text != self.last_msg:
                self.last_msg = text
                print("\n  " + text + "\nplan> ", end="", flush=True)

        def publish(self, res):
            stamp = self.get_clock().now().to_msg()
            g = res["grid"]
            og = OccupancyGrid()
            og.header.frame_id, og.header.stamp = self.map_frame, stamp
            og.info.resolution, og.info.width, og.info.height = g.cell, g.W, g.H
            og.info.origin.position.x, og.info.origin.position.y = float(g.origin[0]), float(g.origin[1])
            og.info.origin.position.z = float(res["floor_z"])
            og.info.origin.orientation.w = 1.0
            d = np.full((g.H, g.W), -1, np.int8)
            d[g.state == FREE] = 0
            d[g.near] = 50
            d[g.lethal] = 100
            og.data = d.ravel().tolist()
            self.pub_grid.publish(og)
            path = Path(); path.header.frame_id, path.header.stamp = self.map_frame, stamp
            if res["ok"]:
                z = res["floor_z"] + 0.05
                for x, y in res["path"]:
                    ps = PoseStamped(); ps.header = path.header
                    ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), z
                    ps.pose.orientation.w = 1.0
                    path.poses.append(ps)
                gx, gy, yaw = res["goal"]
                goal = PoseStamped(); goal.header = path.header
                goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = float(gx), float(gy), z
                goal.pose.orientation.z, goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                self.pub_goal.publish(goal)
                c = res["blob"].mean(0)
                mk = Marker(); mk.header = path.header; mk.ns, mk.id = "target", 0
                mk.type, mk.action = Marker.SPHERE, Marker.ADD
                mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = map(float, c)
                mk.pose.orientation.w = 1.0
                mk.scale.x = mk.scale.y = mk.scale.z = 0.25
                mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.2, 0.8, 0.9
                self.pub_mark.publish(mk)
            self.pub_path.publish(path)

        def clear(self):
            with self.lock:
                self.prompt, self.info = "", None
            empty = Path(); empty.header.frame_id = self.map_frame
            self.pub_path.publish(empty)
            mk = Marker(); mk.header.frame_id = self.map_frame; mk.ns, mk.id, mk.action = "target", 0, Marker.DELETE
            self.pub_mark.publish(mk)

    rclpy.init()
    node = Planner()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(__doc__.split("At the prompt:")[1].split("How it plans")[0].rstrip())
    print("\n  plans only: nothing is sent to the robot\n")
    while True:
        try:
            line = input("plan> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        head, _, rest = line.partition(" ")
        if line in ("quit", "exit", "q"):
            break
        if line == "clear":
            node.clear(); print("  cleared"); continue
        if line == "replan":
            node.want_plan = True; continue
        if line in ("next", "prev"):
            node.rank_from = max(0, node.rank_from + (1 if line == "next" else -1)); node.pick = "rank"
            node.want_plan = True; print(f"  going for detection #{node.rank_from + 1}"); continue
        if head == "pick" and rest in ("rank", "nearest", "biggest", "farthest"):
            node.pick = rest; node.want_plan = True; print(f"  pick {rest}"); continue
        if head == "standoff":
            try:
                node.kw["standoff"] = float(rest); node.want_plan = True; print(f"  standoff {rest} m")
            except ValueError:
                print("  standoff <metres>")
            continue
        if head == "unknown" and rest in ("on", "off"):
            node.allow_unknown = rest == "on"; node.want_plan = True; print(f"  unknown space {rest}"); continue
        node.set_prompt(line)
        print(f'  looking for "{line}" (waiting for the mapper to score it)')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
