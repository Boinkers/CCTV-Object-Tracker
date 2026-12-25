"""Runs an exported YOLO, YOLOX or RT-DETR .onnx file directly: no PyTorch, no LibreYOLO.

Exports of the same model can differ in box layout, corners (x1, y1, x2, y2) or
centre plus size (cx, cy, w, h), and nothing in the file says which. Reading one
as the other silently loses detections, so the layout is worked out from the
output itself on the first frame. Which kind of model it is, LibreYOLO's exports do say:
YOLOX wants blue-green-red 0-255 and scores objects apart from classes; RT-DETR learned from
pictures stretched to a square and gives centre plus size as fractions.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import onnxruntime as ort

from .detections import NAME_TO_GROUP, Detections, from_arrays

PAD = 114


OVERLAP = 0.12          # shared by neighbouring squares
BIGGER = 1.5            # times the area: not the same thing seen in a close-up


def squares(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Overlapping squares (x1, y1, x2, y2) along the longer side of the picture.

    As few as cover it: 2 for 16:9 or 4:3, 4 for a wide panorama, and none for a
    square picture, which the whole view already covers.
    """
    long, short = max(width, height), min(width, height)
    n = int(np.ceil(round((long / short - OVERLAP) / (1 - OVERLAP), 3)))
    if n < 2:
        return []
    starts = np.linspace(0, long - short, n).round().astype(int).tolist()
    return [(s, 0, s + short, short) if width >= height else (0, s, short, s + short)
            for s in starts]


class OnnxYolo:
    """detector = OnnxYolo("model.onnx");  detections = detector(frame_bgr)

    Every camera gets the same treatment: the whole picture, plus full-height squares
    worked out from its shape, plus an optional close-up (see closeup.py). A picture
    squeezed into a small square input would otherwise lose most of its detail.
    """

    family = ""             # "yolox", "rtdetr"; anything else is read as plain YOLO

    def __init__(self, path: str, conf: float = 0.08, nms_iou: float = 0.6,
                 providers: list[str] | None = None, names: dict[int, str] | None = None):
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()             # finds the pip-installed CUDA libraries
        have = ort.get_available_providers()
        opts = ort.SessionOptions()
        # Idle threads otherwise keep spinning and slow down everything else
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        wanted = providers or ["CUDAExecutionProvider", "OpenVINOExecutionProvider",
                               "CPUExecutionProvider"]
        self.session = ort.InferenceSession(path, opts, providers=[p for p in wanted if p in have])
        self.provider = self.session.get_providers()[0]
        inp, meta = self.session.get_inputs()[0], self.session.get_modelmeta().custom_metadata_map
        self.input = inp.name
        self.dtype = np.float16 if "float16" in inp.type else np.float32
        self.size = [d if isinstance(d, int) else int(meta.get("imgsz", 640)) for d in inp.shape[2:]]
        self.family = meta.get("model_family", "")
        self.centred = (meta.get("letterbox_pad", "center") == "center" and self.family != "yolox")
        if names is None:
            if "names" not in meta:
                raise ValueError("This model lists no class names; pass names={0: 'person', ...}")
            names = {int(k): v for k, v in json.loads(meta["names"]).items()}
        self.names = names
        self.wanted = np.array([k for k, v in sorted(names.items()) if v.lower() in NAME_TO_GROUP])
        self.conf, self.nms_iou = conf, nms_iou
        self.corners: bool | None = None

    def __call__(self, frame: np.ndarray, closeup: tuple[int, int, int] | None = None) -> Detections:
        """closeup: (x, y, side) of one more area to look at in full detail."""
        h, w = frame.shape[:2]
        tiles = squares(w, h)
        views = [(0, 0, w, h), *tiles]
        if closeup is not None:
            x, y, side = closeup
            views.append((x, y, x + side, y + side))
        parts = [self._detect(frame, v) for v in views]
        if closeup is not None:
            parts[-1] = self._only_small(parts, min(w, h))
        boxes, scores, classes, cut = (np.concatenate(p) for p in zip(*parts))

        # Finer views win where views disagree: 0 close-up, 1 square, 2 whole picture.
        level = np.repeat([2] + [1] * len(tiles) + [0] * (closeup is not None),
                          [len(p[1]) for p in parts])
        if tiles:
            axis = 0 if w >= h else 1
            step = max(b[axis] - a[axis] for a, b in zip(tiles, tiles[1:]))
            small = min(w, h) - step              # always whole in at least one square
            level[(level == 2) & (boxes[:, axis + 2] - boxes[:, axis] > small)] = 1
        else:
            level[level == 2] = 1
        keep = self._merge(boxes, scores, classes, cut, level)
        return from_arrays(boxes[keep], scores[keep], classes[keep], self.names, frame_size=(w, h))

    def _detect(self, frame: np.ndarray, view: tuple[int, int, int, int]):
        x1, y1, x2, y2 = view
        full_h, full_w = frame.shape[:2]
        img = frame[y1:y2, x1:x2]
        h, w = img.shape[:2]
        in_h, in_w = self.size
        scale = min(in_h / h, in_w / w)
        nh, nw, zoom = round(h * scale), round(w * scale), scale
        if self.family == "rtdetr":
            nh, nw, zoom = in_h, in_w, np.array([in_w / w, in_h / h] * 2)
        top, left = ((in_h - nh) // 2, (in_w - nw) // 2) if self.centred else (0, 0)
        canvas = np.full((in_h, in_w, 3), PAD, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR)
        if self.family == "yolox":
            blob = canvas.transpose(2, 0, 1)[None].astype(self.dtype)
        else:
            blob = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(self.dtype) / 255

        out = self._plain(self.session.run(None, {self.input: blob}))
        if out.shape[0] != 4 + len(self.names):
            raise ValueError(f"Unexpected output {out.shape}: not a plain YOLO detection export")
        if self.family == "rtdetr":
            self.corners = False
        if self.corners is None:       # corners always satisfy x1 <= x2 and y1 <= y2
            self.corners = bool((out[2] >= out[0]).all() and (out[3] >= out[1]).all())
        per_class = out[4 + self.wanted]
        best = per_class.argmax(0)
        score = per_class[best, np.arange(out.shape[1])]
        ok = score >= self.conf
        b, score, cls = out[:4, ok].T, score[ok], self.wanted[best[ok]]
        if not self.corners:
            b = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], axis=1)
        b = (b - [left, top, left, top]) / zoom
        b = b.clip(0, [w, h, w, h])
        ex, ey = 0.01 * w, 0.01 * h    # cut off by the view, not by the picture
        cut = (((b[:, 0] < ex) & (x1 > 0)) | ((b[:, 2] > w - ex) & (x2 < full_w))
               | ((b[:, 1] < ey) & (y1 > 0)) | ((b[:, 3] > h - ey) & (y2 < full_h)))
        return b + [x1, y1, x1, y1], score, cls, cut

    def _plain(self, outputs: list[np.ndarray]) -> np.ndarray:
        """The model's answer as plain YOLO gives it: (4 + classes, boxes), in input pixels."""
        out = outputs[0][0].astype(np.float32)
        if self.family == "yolox":         # x, y, w, h, object, classes
            out = out.T if out.shape[1] == 5 + len(self.names) else out
            return np.concatenate([out[:4], out[4:5] * out[5:]])
        if self.family == "rtdetr":
            boxes = outputs[1][0].astype(np.float32) * np.float32([*self.size[::-1]] * 2)
            return np.concatenate([boxes, 1 / (1 + np.exp(-out))], axis=1).T
        return out

    def _only_small(self, parts, short: int):
        """What the close-up may add: small, complete things. It sees only a piece of
        anything large, which the other views judge better."""
        b, score, cls, cut = parts[-1]
        ok = ~cut & (b[:, 3] - b[:, 1] < 0.25 * short)
        person = np.array([n.lower() == "person" for n in
                           (self.names[i] for i in range(max(self.names) + 1))])
        for ob, oscore, ocls, ocut in parts[:-1]:
            for j in np.flatnonzero((oscore > 0.2) & ~person[ocls]):
                wh = np.clip(np.minimum(b[:, 2:], ob[j, 2:]) - np.maximum(b[:, :2], ob[j, :2]), 0, None)
                area = (b[:, 2:] - b[:, :2]).prod(1)
                bigger = (ob[j, 2:] - ob[j, :2]).prod() > BIGGER * area
                ok &= person[cls] | ~bigger | (wh.prod(1) < 0.6 * area)
        return b[ok], score[ok], cls[ok], cut[ok]

    def _merge(self, b, score, cls, cut, level) -> list[int]:
        """Non-maximum suppression across the views.

        Whole boxes win over boxes cut by a view's border. A box from a finer view
        also replaces what coarser views made of the same spot: there it is blurry,
        often one box around two people or half a person. A close-up only judges things
        of its own size: something much bigger is someone else, standing in front.
        """
        person = np.array([self.names[int(c)].lower() == "person" for c in cls], dtype=bool)
        area = (b[:, 2:] - b[:, :2]).prod(1)
        order, keep = np.argsort(4.0 * cut + level - score.astype(float)), []
        while len(order):
            i, rest = order[0], order[1:]
            keep.append(int(i))
            wh = np.minimum(b[i, 2:], b[rest, 2:]) - np.maximum(b[i, :2], b[rest, :2])
            inter = np.clip(wh, 0, None).prod(1)
            same = person[rest] == person[i]
            dup = inter / np.maximum(area[i] + area[rest] - inter, 1e-6) > self.nms_iou
            part = cut[rest] & (inter / np.maximum(area[rest], 1e-6) > 0.6)
            smaller = np.maximum(np.minimum(area[i], area[rest]), 1e-6)
            blurry = (level[rest] > level[i]) & (inter / smaller > 0.3)
            if level[i] == 0:
                blurry &= area[rest] < BIGGER * area[i]
            order = rest[~(same & (dup | part | blurry))]
        return [i for i in keep if not self._spans_two(i, keep, b, area, score, person)]

    @staticmethod
    def _spans_two(i, keep, b, area, score, person) -> bool:
        """A person box drawn around two people who both have a box of their own."""
        if not person[i]:
            return False
        inside = []
        for j in keep:
            if j == i or not person[j] or b[j, 3] - b[j, 1] < 0.6 * (b[i, 3] - b[i, 1]):
                continue
            wh = np.clip(np.minimum(b[i, 2:], b[j, 2:]) - np.maximum(b[i, :2], b[j, :2]), 0, None)
            if wh.prod() > 0.6 * area[j] and area[j] < 0.8 * area[i]:
                inside.append(j)
        for n, j in enumerate(inside):
            for k in inside[n + 1:]:
                wh = np.clip(np.minimum(b[j, 2:], b[k, 2:]) - np.maximum(b[j, :2], b[k, :2]), 0, None)
                if wh.prod() < 0.4 * min(area[j], area[k]) and score[i] < max(score[j], score[k]) + 0.1:
                    return True
        return False
