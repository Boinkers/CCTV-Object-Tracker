"""What a model file says about itself, for the replay site."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort

from adapters.detections import NAME_TO_GROUP

FAMILY = {"yolo9": "YOLOv9", "yolox": "YOLOX", "rtdetr": "RT-DETR"}
PRECISION = {"tensor(float)": "32-bit", "tensor(float16)": "16-bit"}


def about(file: Path) -> dict[str, str]:
    """Label -> text, only for what is known. Reading a large file takes a second or two."""
    stat = file.stat()
    return _read(str(file), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=64)
def _read(file: str, changed: int, size: int) -> dict[str, str]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(file, options, providers=["CPUExecutionProvider"])
    inp, meta = session.get_inputs()[0], session.get_modelmeta().custom_metadata_map
    high, wide = [d if isinstance(d, int) else meta.get(k) or "any"
                  for d, k in zip(inp.shape[2:], ("imgsz_h", "imgsz_w"))]
    out = {"Input size": f"{wide} × {high}"}
    if family := meta.get("model_family"):
        out["Type"] = f"{FAMILY.get(family, family)} {meta.get('size', '').upper()}".strip()
    if inp.type in PRECISION:
        out["Precision"] = PRECISION[inp.type]
    if "names" in meta:
        names = list(json.loads(meta["names"]).values())
        out["Recognises"] = f"{len(names)} kinds"
        out["We use"] = ", ".join(n for n in names if n.lower() in NAME_TO_GROUP)
    if version := meta.get("libreyolo_version"):
        out["Exported by"] = f"LibreYOLO {version}"
    return out | {"File": Path(file).name, "File size": f"{size / 1e6:.0f} MB"}
