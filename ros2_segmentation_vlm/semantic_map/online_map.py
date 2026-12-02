"""
Online embedding map: posed RGB-D keyframes in, one 3D map of text-queryable features out, built
incrementally (keyframe by keyframe) so it can run live on a robot. No ROS in here:
semantic_map/mapper_node.py wraps it in a node, and the same class works on recorded data.

Per keyframe:
  rgb -> feature extractor (PE-B by default, clip_features.make_extractor) -> [C,h,w] patch features
  depth + K + T_world_cam -> 3D points (every `stride`-th pixel, within max_depth)
  each point takes the feature of the patch it falls in -> voxel hash (voxel m): weighted running sum of
  features, colour and position, plus a sample count.

How views are weighted (`weight`):
  pixel       every pixel sample counts 1 (original behaviour: close-up views, which cover a voxel with
              many pixels, dominate by sheer numbers)
  view        each keyframe counts 1 per voxel it sees (its samples in that voxel are averaged first)
  view_depth  like view, times min(1, 1 m / depth): a voxel seen from 5 m counts 0.2 of one seen from 1 m,
              since far away it's a couple of 16 px patches
Forgetting (`max_weight`, 0 = off): once a voxel's accumulated weight passes this, its sums are scaled down so
the total stays at max_weight, i.e. an exponential moving average over roughly the last max_weight views
(with view / view_depth). Lets the map catch up with things that moved, at the cost of a bit more noise.

Conventions (same as SceneCapture.cs / scene_io.py, and what a RealSense gives after alignment):
  depth[v,u] = metric z-depth along the camera axis, 0/NaN = no data
  K = [[fx,0,cx],[0,fy,cy],[0,0,1]], camera = OpenCV (x right, y down, z forward)
  T_world_cam = 4x4 camera -> world (world = map frame, ROS FLU)

Query: a prompt competes against the ontology classes (same rule as goal_from_prompt.target_probability):
P(prompt wins) per voxel = the "intensity" the ROS node publishes. Saved maps use feature_map.py's
embedded_map.npz format (points, feat, count, backbone), so prompt_drive.py --map ai reads them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

def default_ontology():
    """config/semantic_map_ontology.json: installed share dir, else the source tree"""
    try:
        from ament_index_python.packages import get_package_share_directory
        f = Path(get_package_share_directory("ros2_segmentation_vlm")) / "config" / "semantic_map_ontology.json"
        if f.exists():
            return f
    except Exception:
        pass
    return Path(__file__).resolve().parents[2] / "config" / "semantic_map_ontology.json"



def to_np(x):
    """torch tensor (any device, grad or not) or array -> numpy"""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)

class OnlineEmbeddingMap:
    def __init__(self, extractor=None, backbone="pe-b", voxel=0.1, max_depth=5.0, min_depth=0.2,
                 stride=4, ontology=None, temperature=100.0, synonym=0.85,
                 weight="pixel", max_weight=0.0, edge=0.0, carve=False, carve_margin=0.10, carve_min=3,
                 carve_ratio=None, exclude=(), exclude_vocab=None, exclude_margin=0.0, exclude_grow=1,
                 transient=(), transient_ttl=10, occupancy=False, l_hit=0.85, l_miss=-0.6, l_min=-2.0, l_max=2.0,
                 l_show=1.0, l_drop=-0.5):
        if weight not in ("pixel", "view", "view_depth"):
            raise ValueError(f"weight must be pixel, view or view_depth, not {weight!r}")
        self.weight, self.max_weight = weight, float(max_weight or 0.0)
        self.edge = float(edge or 0.0)       # drop depth pixels whose 3x3 neighbourhood jumps by > edge * depth
        self.backbone, self.voxel = backbone, voxel
        self.max_depth, self.min_depth, self.stride = max_depth, min_depth, stride
        self.T, self.synonym = temperature, synonym
        self.ex = extractor
        self.onto = {c["name"]: c for c in json.load(open(ontology or default_ontology()))["classes"]}
        self.index = {}                       # voxel key -> row
        self.fsum = None                      # (N, C) float32
        self.csum = np.zeros((0, 3), np.float32)
        self.psum = np.zeros((0, 3), np.float64)
        self.count = np.zeros(0, np.int32)
        self.wsum = np.zeros(0, np.float64)  # accumulated weight (= count in pixel mode without forgetting)
        self.ijk = np.zeros((0, 3), np.int32)  # grid cell of each voxel (block map: cube at (ijk + 0.5) * voxel)
        # free-space carving: a block seen THROUGH (depth lands clearly behind it) in carve_min views in a row,
        # with no view seeing it as a surface in between, is deleted (things that left, ghost walls in front)
        self.carve, self.carve_margin, self.carve_min = bool(carve), float(carve_margin), int(carve_min)
        self.hits = np.zeros(0, np.int32)     # keyframes that saw a surface in the block
        self.miss = np.zeros(0, np.int32)     # see-through views since the last time it was seen
        self.last_carved, self.carved = 0, 0
        # probabilistic occupancy (OctoMap-style log-odds Bayes filter): each view that sees a surface in a block
        # adds l_hit, each view that sees THROUGH it adds l_miss, clamped to [l_min, l_max] so anything can still
        # change its mind. Blocks are shown while their log-odds > l_show and deleted below l_drop. Removes noise
        # (one stray hit never shows), and people / objects that left and ghost walls in front (seen through).
        self.occupancy = bool(occupancy)
        self.l_hit, self.l_miss, self.l_min, self.l_max = float(l_hit), float(l_miss), float(l_min), float(l_max)
        self.l_show, self.l_drop = float(l_show), float(l_drop)
        self.occ = np.zeros(0, np.float32)      # log-odds of being occupied (0 = p 0.5)
        # dynamic-class filter: image patches classified as one of `exclude` (e.g. person) never enter the map.
        # Each patch is classified against exclude_vocab (e.g. the block classes; default ontology + exclude),
        # winner must beat the runner-up by exclude_margin (cosine); the mask grows by exclude_grow patches.
        self.exclude = [c.strip().lower() for c in exclude if c.strip()]
        self.exclude_vocab = exclude_vocab
        self.exclude_margin, self.exclude_grow = float(exclude_margin), int(exclude_grow)
        self.last_excluded = 0.0
        # transient classes (e.g. person): mapped while seen, but a block that is mostly `transient` expires when
        # no keyframe has seen it for transient_ttl keyframes, and one see-through view deletes it
        self.transient = [c.strip().lower() for c in transient if c.strip()]
        self.transient_ttl = int(transient_ttl)
        self.last_hit = np.zeros(0, np.int32)   # keyframe index that last saw the block
        self.dyn = np.zeros(0, np.int32)        # views in which the block was mostly a transient class
        self.last_expired = 0
        self._block_cache = {}
        self.lsum = None                      # optional GT label votes (N, L) for evaluation
        self.n = 0
        self.keyframes = []                   # T_world_cam of every inserted keyframe
        self._class_cache = {}

    # ------------------------------------------------------------------ building
    def _grow(self, need, C):
        cap = 0 if self.fsum is None else len(self.fsum)
        if need <= cap:
            return
        new = max(need, int(cap * 1.5) + 1024)
        f = np.zeros((new, C), np.float32); c = np.zeros((new, 3), np.float32)
        p = np.zeros((new, 3), np.float64); k = np.zeros(new, np.int32); w = np.zeros(new, np.float64)
        g = np.zeros((new, 3), np.int32)
        hi = np.zeros(new, np.int32); mi = np.zeros(new, np.int32)
        lh = np.zeros(new, np.int32); dy = np.zeros(new, np.int32); oc = np.zeros(new, np.float32)
        if cap:
            f[:cap], c[:cap], p[:cap], k[:cap], w[:cap] = self.fsum, self.csum, self.psum, self.count, self.wsum
            g[:cap], hi[:cap], mi[:cap] = self.ijk, self.hits, self.miss
            lh[:cap], dy[:cap], oc[:cap] = self.last_hit, self.dyn, self.occ
        self.fsum, self.csum, self.psum, self.count, self.wsum, self.ijk = f, c, p, k, w, g
        self.hits, self.miss, self.last_hit, self.dyn, self.occ = hi, mi, lh, dy, oc
        if self.lsum is not None:
            l2 = np.zeros((new, self.lsum.shape[1]), np.float32); l2[:cap] = self.lsum; self.lsum = l2

    def backproject(self, depth, K, T_world_cam):
        H, W = depth.shape
        s = self.stride
        vs, us = np.mgrid[s // 2:H:s, s // 2:W:s]
        z = depth[vs, us].astype(np.float64)
        ok = np.isfinite(z) & (z > self.min_depth) & (z < self.max_depth)
        if self.edge > 0:                    # "flying pixels" at object edges: depth between foreground and background
            d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
            pad = np.pad(d, 1, mode="edge")
            nb = np.stack([pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
            import warnings
            with warnings.catch_warnings(), np.errstate(invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN neighbourhoods
                jump = np.nanmax(nb, 0) - np.nanmin(nb, 0)
            ok &= ~(jump[vs, us] > self.edge * z)
        u, v, z = us[ok].astype(np.float64), vs[ok].astype(np.float64), z[ok]
        x = (u - K[0, 2]) / K[0, 0] * z
        y = (v - K[1, 2]) / K[1, 1] * z
        pc = np.stack([x, y, z, np.ones_like(z)], 1)
        pw = (np.asarray(T_world_cam) @ pc.T).T[:, :3]
        return pw, u.astype(int), v.astype(int), z

    @staticmethod
    def _key(cell):
        cell = np.asarray(cell, np.int64)
        return (cell[:, 0] + 2 ** 20) * 2 ** 42 + (cell[:, 1] + 2 ** 20) * 2 ** 21 + (cell[:, 2] + 2 ** 20)

    def carve_view(self, depth, K, T_world_cam):
        """find every block this depth image sees THROUGH (free space); occupancy on: lower its log-odds and delete
        it below l_drop; off: delete it after carve_min see-through views in a row. Returns #blocks deleted."""
        self.last_carved = 0
        if self.n == 0:
            return 0
        H, W = depth.shape
        T_cw = np.linalg.inv(np.asarray(T_world_cam, float))
        pc = self._points_all().astype(np.float64) @ T_cw[:3, :3].T + T_cw[:3, 3]
        z = pc[:, 2]
        cand = np.nonzero((z > self.min_depth) & (z < self.max_depth))[0]
        if len(cand) == 0:
            return 0
        u = np.round(pc[cand, 0] / z[cand] * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(pc[cand, 1] / z[cand] * K[1, 1] + K[1, 2]).astype(int)
        b = 2
        inside = (u >= b) & (u < W - b) & (v >= b) & (v < H - b)
        cand, u, v = cand[inside], u[inside], v[inside]
        # the nearest valid depth around the pixel: at object edges this is the foreground, so edges don't carve
        d = np.where(np.isfinite(depth) & (depth > 0), depth, np.inf).astype(np.float32)
        pad = np.pad(d, 1, mode="edge")
        dmin = np.min(np.stack([pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), 0)
        dm = dmin[v, u]
        zc = z[cand]
        margin = self.carve_margin + 0.02 * zc
        through = np.isfinite(dm) & (dm - zc > margin)          # far background (even past max_depth) counts
        rows = cand[through]
        self.miss[rows] += 1
        tr = self.is_transient(rows)
        if self.occupancy:
            self.occ[rows] = np.maximum(self.occ[rows] + self.l_miss, self.l_min)
            bad = rows[(self.occ[rows] < self.l_drop) | (tr & (self.miss[rows] >= 1))]
        else:
            bad = rows[(self.miss[rows] >= self.carve_min) | (tr & (self.miss[rows] >= 1))]
        if len(bad):
            self.remove(bad)
        self.last_carved = len(bad)
        self.carved += len(bad)
        return len(bad)

    def remove(self, rows):
        """delete blocks (rows) and compact the arrays"""
        keep = np.ones(self.n, bool)
        keep[np.asarray(rows)] = False
        k = np.nonzero(keep)[0]
        m = len(k)
        for name in ("fsum", "csum", "psum", "count", "wsum", "ijk", "hits", "miss", "last_hit", "dyn", "occ", "lsum"):
            a = getattr(self, name)
            if a is not None and len(a):
                a[:m] = a[k]
                a[m:self.n] = 0
        self.n = m
        self.index = dict(zip(self._key(self.ijk[:m]).tolist(), range(m)))
        self._class_cache.clear()
        self._block_cache.clear()

    def is_transient(self, rows):
        """blocks that were mostly a transient class (e.g. person) in the views that saw them"""
        return 2 * self.dyn[rows] > self.hits[rows]

    def exclude_mask(self, features, classes=None):
        """(h, w) bool: patches whose class is one of `classes` (default self.exclude)."""
        classes = self.exclude if classes is None else classes
        C, h, w = features.shape
        vocab = list(self.exclude_vocab) if self.exclude_vocab else list(self.onto)
        vocab = vocab + [c for c in classes if c not in vocab]
        names, Q, own = self._classes(vocab=vocab)
        F = features.reshape(C, -1).T.astype(np.float32)
        F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-8)
        sims = F @ Q.T
        S = np.stack([sims[:, own == k].max(1) for k in range(len(names))], 1)
        lab = S.argmax(1)
        top2 = np.sort(S, 1)[:, -2:]
        ex = np.isin(lab, [names.index(c) for c in classes if c in names]) & (top2[:, 1] - top2[:, 0] >= self.exclude_margin)
        m = ex.reshape(h, w)
        for _ in range(self.exclude_grow):                 # one patch of margin around people (edges, hair, arms)
            g = m.copy()
            g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
            m = g
        return m

    def insert(self, rgb, depth, K, T_world_cam, features=None, labels=None, n_labels=None):
        """Add one keyframe. rgb HxWx3 uint8, depth HxW metres (same size as rgb, i.e. aligned).
        features: optional precomputed [C,h,w] (else the extractor runs on rgb).
        labels: optional HxW int GT ids (Unity) -> per-voxel votes for scoring. Returns #points added."""
        if features is None:
            f = self.ex.image_features(rgb)
            features = to_np(f)
        C, h, w = features.shape
        H, W = depth.shape
        if self.carve or self.occupancy:
            self.carve_view(depth, K, T_world_cam)
        pw, u, v, z = self.backproject(depth, K, T_world_cam)
        if len(pw) == 0:
            return 0
        fu = np.clip((u * w) // W, 0, w - 1); fv = np.clip((v * h) // H, 0, h - 1)
        self.last_excluded = 0.0
        if self.exclude:
            keep = ~self.exclude_mask(features)[fv, fu]
            self.last_excluded = 1.0 - keep.mean()
            pw, u, v, z, fu, fv = pw[keep], u[keep], v[keep], z[keep], fu[keep], fv[keep]
            if len(pw) == 0:
                self.keyframes.append(np.asarray(T_world_cam, float))
                return 0
        tmask = self.exclude_mask(features, self.transient)[fv, fu] if self.transient else None
        feat = features[:, fv, fu].T.astype(np.float32)
        col = rgb[v, u].astype(np.float32) if rgb is not None else np.zeros((len(u), 3), np.float32)
        cell = np.floor(pw / self.voxel).astype(np.int64)
        key = self._key(cell)
        uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        rows = np.empty(len(uk), np.int64)
        new_rows, new_cells = [], []
        for i, k in enumerate(uk.tolist()):                 # map voxel keys -> rows (new voxels appended)
            r = self.index.get(k)
            if r is None:
                r = self.index[k] = self.n; self.n += 1
                new_rows.append(r); new_cells.append(first[i])
            rows[i] = r
        if labels is not None and self.lsum is None:
            self.lsum = np.zeros((0 if self.fsum is None else len(self.fsum), n_labels or 256), np.float32)
        self._grow(self.n, C)
        if new_rows:
            self.ijk[np.array(new_rows)] = cell[np.array(new_cells)].astype(np.int32)
        r = rows[inv]
        if self.weight == "pixel":
            ws = np.ones(len(r))
        else:                                               # one view = one vote per voxel
            nvox = np.bincount(inv, minlength=len(uk)).astype(np.float64)
            wv = np.ones(len(uk))
            if self.weight == "view_depth":
                zmean = np.bincount(inv, z, minlength=len(uk)) / nvox
                wv = np.minimum(1.0, 1.0 / np.maximum(zmean, 1e-3))
            ws = (wv / nvox)[inv]
        np.add.at(self.fsum, r, feat * ws[:, None].astype(np.float32))
        np.add.at(self.csum, r, col * ws[:, None].astype(np.float32))
        np.add.at(self.psum, r, pw * ws[:, None])
        np.add.at(self.wsum, r, ws)
        np.add.at(self.count, r, 1)
        self.hits[rows] += 1                                # one view per block
        self.miss[rows] = 0                                 # seen again: the see-through streak restarts
        if self.occupancy:
            self.occ[rows] = np.minimum(self.occ[rows] + self.l_hit, self.l_max)
        kf = len(self.keyframes)
        self.last_hit[rows] = kf
        if tmask is not None:
            frac = np.bincount(inv, tmask.astype(np.float64), minlength=len(uk)) / np.bincount(inv, minlength=len(uk))
            self.dyn[rows] += (frac > 0.5).astype(np.int32)
        if self.max_weight > 0:                             # forget: keep each voxel's weight <= max_weight
            over = rows[self.wsum[rows] > self.max_weight]
            if len(over):
                k = (self.max_weight / self.wsum[over])
                self.fsum[over] *= k[:, None].astype(np.float32)
                self.csum[over] *= k[:, None].astype(np.float32)
                self.psum[over] *= k[:, None]
                self.wsum[over] = self.max_weight
        if labels is not None:
            lab = labels[v, u].astype(int)
            ok = (lab >= 0) & (lab < self.lsum.shape[1])
            np.add.at(self.lsum, (r[ok], lab[ok]), 1)
        self.keyframes.append(np.asarray(T_world_cam, float))
        self._class_cache.clear()
        self._block_cache.clear()
        self.last_expired = 0
        if self.transient and self.n:                       # transient blocks nobody has seen for a while
            allr = np.arange(self.n)
            old = allr[self.is_transient(allr) & (kf - self.last_hit[:self.n] >= self.transient_ttl)]
            if len(old):
                self.remove(old)
                self.last_expired = len(old)
        return len(pw)

    # ------------------------------------------------------------------ reading
    # Everything below reads the VISIBLE blocks only (occupancy on: log-odds > l_show; off: all), so the clouds,
    # scores, block classes and saved maps all line up row for row.
    @property
    def visible(self):
        """(n,) bool: blocks to show / use"""
        if not self.occupancy:
            return np.ones(self.n, bool)
        return self.occ[:self.n] > self.l_show

    @property
    def n_visible(self):
        return int(self.visible.sum())

    def _points_all(self):
        return (self.psum[:self.n] / np.maximum(self.wsum[:self.n, None], 1e-9)).astype(np.float32)

    @property
    def points(self):
        return self._points_all()[self.visible]

    @property
    def centers(self):
        """block map: the centre of each voxel's grid cell (cubes of side `voxel`, no overlap)"""
        return ((self.ijk[:self.n][self.visible].astype(np.float64) + 0.5) * self.voxel).astype(np.float32)

    @property
    def colors(self):
        c = self.csum[:self.n][self.visible] / np.maximum(self.wsum[:self.n][self.visible, None], 1e-9)
        return c.clip(0, 255).astype(np.uint8)

    @property
    def features(self):
        f = self.fsum[:self.n][self.visible]
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)

    @property
    def probability(self):
        """occupancy probability of the visible blocks"""
        return (1.0 / (1.0 + np.exp(-self.occ[:self.n][self.visible]))).astype(np.float32)

    def gt_labels(self):
        return None if self.lsum is None else self.lsum[:self.n][self.visible].argmax(1)

    # ------------------------------------------------------------------ queries
    def _text(self, prompts):
        q = self.ex.query_features(prompts)
        return to_np(q)

    def _classes(self, exclude=(), vocab=None):
        """competing classes: the ontology, or a free-text list (vocab, e.g. the block classes)"""
        vocab = tuple(c.strip().lower() for c in vocab if c.strip()) if vocab else None
        key = (tuple(sorted(exclude)), vocab)
        if key not in self._class_cache:
            names = [n for n in (vocab or self.onto) if n not in exclude]
            Q, own = self.ex.class_features([self.onto[n].get("prompts", [n]) if n in self.onto else [n] for n in names])
            self._class_cache[key] = (names, to_np(Q), np.asarray(own))
        return self._class_cache[key]

    def classify_blocks(self, classes=None):
        """Cosine matrix blocks x classes -> each block's class.
        classes: list of names (free text; ontology names use their ontology prompts), default all ontology classes.
        A class's similarity = its best prompt. Returns names, label (N,), confidence (N,) = softmax prob of the
        winner, margin (N,) = cosine gap to the runner-up, S (N,K) cosine matrix."""
        names = [c.strip().lower() for c in (classes or list(self.onto)) if c.strip()]
        key = (tuple(names), self.n, len(self.keyframes))
        if key in self._block_cache:
            return self._block_cache[key]
        F = self.features
        if len(F) == 0 or not names:
            out = names, np.zeros(0, int), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros((0, len(names)), np.float32)
            return out
        Q, own = self.ex.class_features([self.onto[n].get("prompts", [n]) if n in self.onto else [n] for n in names])
        Q, own = to_np(Q), np.asarray(own)
        sims = F @ Q.T                                                  # (N, prompts)
        S = np.stack([sims[:, own == k].max(1) for k in range(len(names))], 1).astype(np.float32)
        z = S * self.T; z -= z.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        label = S.argmax(1)
        top2 = np.sort(S, 1)[:, -2:] if S.shape[1] > 1 else np.concatenate([S, S], 1)
        out = names, label, P[np.arange(len(P)), label].astype(np.float32), (top2[:, 1] - top2[:, 0]).astype(np.float32), S
        self._block_cache.clear(); self._block_cache[key] = out
        return out

    def _prompt_prob(self, F, prompt, classes=None):
        """rows of F (normalised embeddings) vs a prompt -> (P(prompt beats every competing class), cosine to the
        prompt, dropped near-synonym classes). Softmax at temperature self.T over [prompt, each class]."""
        prompt = prompt.strip().lower()
        tq = self._text(self.onto[prompt].get("prompts", [prompt]) if prompt in self.onto else [prompt])
        t = (F @ tq.T).max(1)
        names, Q, own = self._classes(vocab=classes)
        csim = np.array([(Q[own == k] @ tq.T).max() for k in range(len(names))])
        drop = {names[k] for k in np.nonzero(csim >= self.synonym)[0]} | ({prompt} if prompt in names else set())
        if len(drop) >= len(names):
            drop = set()
        names2, Q2, own2 = self._classes(exclude=drop, vocab=classes)
        sims = F @ Q2.T
        neg = np.stack([sims[:, own2 == k].max(1) for k in range(len(names2))], 1)
        logits = np.concatenate([t[:, None], neg], 1) * self.T
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits); p = p[:, 0] / p.sum(1)
        return p.astype(np.float32), t.astype(np.float32), sorted(drop - {prompt})

    def score(self, prompt, mode="prob", classes=None):
        """per-voxel score for a prompt. mode 'prob': P(prompt beats every competing class), 0..1
        (classes that are near-synonyms of the prompt don't compete). 'cosine': raw similarity.
        classes: free-text competing classes (e.g. an indoor list); default the ontology."""
        F = self.features
        if len(F) == 0:
            return np.zeros(0, np.float32), []
        p, t, drop = self._prompt_prob(F, prompt, classes)
        return (t if mode == "cosine" else p), drop

    def detect(self, prompt, classes=None, t_block=0.3, min_blocks=5, gate=0.5, rank_T=None):
        """Detections of a prompt, ranked. "Use both" rule:
          1. candidate blocks: P(prompt beats the classes) >= t_block (lenient)
          2. clusters: candidates touching on the grid (26-neighbours); fewer than min_blocks = noise
          3. gate: the cluster's averaged embedding (weighted by how much each block was seen) must itself
             reach P >= gate against the classes (absolute: if the thing isn't there, nothing passes)
          4. rank: softmax ACROSS the surviving clusters of rank_T * cosine(cluster, prompt) -> p_rank, the
             probability each one is "the one" (sums to 1; flat = unsure, check several)
        Rows index the visible blocks (same order as points / centers / features).
        Returns (list of dicts best first, per-block P)."""
        F = self.features
        if len(F) == 0:
            return [], np.zeros(0, np.float32)
        p, _, _ = self._prompt_prob(F, prompt, classes)
        cand = np.nonzero(p >= t_block)[0]
        if len(cand) == 0:
            return [], p
        vis = self.visible
        ijk = self.ijk[:self.n][vis][cand]
        w_all = self.wsum[:self.n][vis]
        cells = {tuple(c): k for k, c in enumerate(ijk.tolist())}
        seen, groups = set(), []
        nb = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
        for c0 in cells:
            if c0 in seen:
                continue
            seen.add(c0); stack, comp = [c0], []
            while stack:
                c = stack.pop(); comp.append(cells[c])
                for d in nb:
                    n2 = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                    if n2 in cells and n2 not in seen:
                        seen.add(n2); stack.append(n2)
            if len(comp) >= min_blocks:
                groups.append(cand[np.array(comp)])
        if not groups:
            return [], p
        E = np.stack([(F[g] * w_all[g, None]).sum(0) for g in groups])
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        pc, tc, _ = self._prompt_prob(E, prompt, classes)
        keep = [k for k in range(len(groups)) if pc[k] >= gate]
        if not keep:
            return [], p
        z = (rank_T or self.T) * tc[keep]
        z = np.exp(z - z.max()); pr = z / z.sum()
        C = self.centers
        out = []
        for j, k in enumerate(keep):
            g = groups[k]
            out.append(dict(rows=g, size=len(g), centroid=C[g].mean(0), lo=C[g].min(0) - self.voxel / 2,
                            hi=C[g].max(0) + self.voxel / 2, p_gate=float(pc[k]), cos=float(tc[k]),
                            p_rank=float(pr[j]), p_blocks=float(p[g].mean())))
        out.sort(key=lambda d: -d["p_rank"])
        return out, p

    # ------------------------------------------------------------------ io
    def save(self, out_dir, compress=True):
        """compress=False: ~10x faster to write and read, several times bigger (live snapshots)"""
        if self.n == 0:
            raise ValueError("empty map, nothing to save")
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        extra = {} if self.lsum is None else {"gt_labels": self.gt_labels()}
        (np.savez_compressed if compress else np.savez)(out / "embedded_map.npz", points=self.points, feat=self.features.astype(np.float16),
                            count=self.count[:self.n][self.visible].copy(), colors=self.colors, backbone=self.backbone,
                            variant="plain", voxel=self.voxel, keyframes=np.array(self.keyframes),
                            weight=self.weight, max_weight=self.max_weight, ijk=self.ijk[:self.n][self.visible].copy(),
                            occupancy=self.occ[:self.n][self.visible].copy(), **extra)
        return out / "embedded_map.npz"
