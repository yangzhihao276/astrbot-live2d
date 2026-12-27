"""纯 OpenCV DNN + NumPy 二次元人脸/眼睛检测器与 YOLOv8 ONNX 动态头剥离工具。

职责说明：
- 零新增第三方依赖（仅使用 Python 标准库、`numpy`、`opencv-python-headless`）；
- 零 `astrbot`、`torch`、`onnxruntime`、`onnx` 依赖；
- 严格串行加载与释放模型（检脸 -> 释放 -> 检眼 -> 释放），常驻内存 0 MB；
- 通过内存字节 buffer 加载 ONNX 模型，规避 Windows 中文路径问题；
- 内置纯 Python protobuf 解析器剥离 YOLOv8 动态锚点解码尾端，使 OpenCV DNN 零报错加载。
"""

from __future__ import annotations

import gc
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "EYE_MODEL_FILENAME",
    "FACE_MODEL_FILENAME",
    "INPUT_SIZE",
    "MODEL_ENV_VAR",
    "OCCLUDED_EYE_WIDTH_RATIO",
    "AnimeBox",
    "AnimeDetectionResult",
    "AnimeEyeDetection",
    "apply_single_eye_occlusion_guardrail",
    "detect_anime_face_and_eyes",
    "estimate_single_eye_tilt",
    "resolve_models_dir",
    "strip_yolov8_onnx_head",
]

FACE_MODEL_FILENAME = "anime_face_n_raw640.onnx"
EYE_MODEL_FILENAME = "anime_eye_n_raw640.onnx"
INPUT_SIZE = 640
OCCLUDED_EYE_WIDTH_RATIO = 0.65
MODEL_ENV_VAR = "L2D_LOCAL_MODEL_DIR"

_STRIDES: tuple[int, ...] = (8, 16, 32)
_DFL_BINS = 16
_BOX_HEAD_NAMES: tuple[str, ...] = (
    "/model.22/cv2.0/cv2.0.2/Conv_output_0",
    "/model.22/cv2.1/cv2.1.2/Conv_output_0",
    "/model.22/cv2.2/cv2.2.2/Conv_output_0",
)
_CLS_HEAD_NAMES: tuple[str, ...] = (
    "/model.22/cv3.0/cv3.0.2/Conv_output_0",
    "/model.22/cv3.1/cv3.1.2/Conv_output_0",
    "/model.22/cv3.2/cv3.2.2/Conv_output_0",
)
_HEAD_OUTPUT_NAMES: tuple[str, ...] = _BOX_HEAD_NAMES + _CLS_HEAD_NAMES
_DFL_PROJECT = np.arange(_DFL_BINS, dtype=np.float32).reshape(1, _DFL_BINS, 1)


@dataclass(slots=True, frozen=True)
class AnimeBox:
    """原图像素坐标系下的检测矩形框。"""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass(slots=True, frozen=True)
class AnimeEyeDetection:
    """单只眼睛检测结果与遮挡标记。"""

    box: AnimeBox
    occluded: bool = False


@dataclass(slots=True, frozen=True)
class AnimeDetectionResult:
    """二次元人脸 + 眼睛检测完整结果。"""

    face: AnimeBox | None
    eyes: tuple[AnimeEyeDetection, ...]
    theta_rad: float
    eye_mode: str


def _has_valid_model_pair(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    face_path = directory / FACE_MODEL_FILENAME
    eye_path = directory / EYE_MODEL_FILENAME
    try:
        return (
            face_path.is_file()
            and eye_path.is_file()
            and face_path.stat().st_size > 0
            and eye_path.stat().st_size > 0
        )
    except OSError:
        return False


def resolve_models_dir(explicit_dir: Path | str | None = None) -> Path | None:
    """按优先级解析包含双非空 ONNX 模型的目录；未找到时返回 `None`。"""
    plugin_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    if explicit_dir is not None and str(explicit_dir).strip():
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get(MODEL_ENV_VAR)
    if env_dir and env_dir.strip():
        candidates.append(Path(env_dir.strip()))
    candidates.append(plugin_root / "data" / "models")
    candidates.append(plugin_root / "models")

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if _has_valid_model_pair(candidate):
            return candidate
    return None


def _letterbox(
    rgb: np.ndarray,
    size: int = INPUT_SIZE,
) -> tuple[np.ndarray, float, float, float]:
    """等比缩放并填充至正方形画布，返回 `(canvas, scale, pad_x, pad_y)`。"""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("Expected RGB image with shape (H, W, 3).")
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Image dimensions must be positive.")

    scale = min(size / float(w), size / float(h))
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb[:, :, :3], (new_w, new_h), interpolation=interp)

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = float((size - new_w) // 2)
    pad_y = float((size - new_h) // 2)
    ix = int(pad_x)
    iy = int(pad_y)
    canvas[iy : iy + new_h, ix : ix + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _decode_raw_heads(
    out_names: Sequence[str],
    outs: Sequence[np.ndarray],
    conf_thresh: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化解码 YOLOv8 原始 6 路 Conv 输出（3 个 stride × box/cls）。

    返回 `(boxes_xyxy, scores)`，其中坐标处于 `INPUT_SIZE` letterbox 空间。
    """
    if len(out_names) != len(outs):
        raise ValueError("out_names and outs must have the same length.")

    by_name: dict[str, np.ndarray] = {
        name: np.asarray(arr, dtype=np.float32) for name, arr in zip(out_names, outs, strict=True)
    }

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []

    for idx, stride in enumerate(_STRIDES):
        box_name = _BOX_HEAD_NAMES[idx]
        cls_name = _CLS_HEAD_NAMES[idx]
        if box_name not in by_name or cls_name not in by_name:
            raise ValueError(f"Missing YOLOv8 head outputs for stride {stride}.")

        box_raw = by_name[box_name]
        cls_raw = by_name[cls_name]
        if box_raw.ndim != 4 or cls_raw.ndim != 4:
            raise ValueError(f"Expected 4D tensors for stride {stride} head outputs.")

        _, box_ch, gh, gw = box_raw.shape
        _, cls_ch, cgh, cgw = cls_raw.shape
        if box_ch != 4 * _DFL_BINS or cls_ch < 1 or (gh, gw) != (cgh, cgw):
            raise ValueError(
                f"Invalid YOLOv8 head shapes for stride {stride}: "
                f"box={box_raw.shape}, cls={cls_raw.shape}."
            )

        num_cells = gh * gw
        cls_scores = _sigmoid(cls_raw[0].reshape(cls_ch, num_cells))
        scores = cls_scores.max(axis=0)
        keep = scores >= float(conf_thresh)
        if not np.any(keep):
            continue

        scores_k = scores[keep]
        # DFL softmax over 16 bins
        dfl = box_raw[0].reshape(4, _DFL_BINS, num_cells)[:, :, keep]
        dfl_max = dfl.max(axis=1, keepdims=True)
        dfl_exp = np.exp(dfl - dfl_max)
        dfl_prob = dfl_exp / np.sum(dfl_exp, axis=1, keepdims=True)
        ltrb = np.sum(dfl_prob * _DFL_PROJECT, axis=1)  # (4, K)

        gy, gx = np.meshgrid(
            np.arange(gh, dtype=np.float32),
            np.arange(gw, dtype=np.float32),
            indexing="ij",
        )
        ax = (gx.reshape(-1)[keep] + 0.5)
        ay = (gy.reshape(-1)[keep] + 0.5)

        x1 = (ax - ltrb[0]) * float(stride)
        y1 = (ay - ltrb[1]) * float(stride)
        x2 = (ax + ltrb[2]) * float(stride)
        y2 = (ay + ltrb[3]) * float(stride)
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_scores.append(scores_k)

    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.concatenate(all_boxes, axis=0), np.concatenate(all_scores, axis=0)


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
) -> list[int]:
    """纯 NumPy 贪心 NMS。"""
    if boxes.shape[0] == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)
        order = rest[iou <= iou_thresh]
    return keep


def _load_onnx_net(model_path: Path) -> cv2.dnn.Net:
    """Unicode 路径安全地通过 uint8 NumPy buffer 加载 ONNX 模型并绑定 CPU 后端。"""
    buf = np.frombuffer(model_path.read_bytes(), dtype=np.uint8)
    try:
        net = cv2.dnn.readNetFromONNX(buf)
    except (TypeError, cv2.error):
        net = cv2.dnn.readNetFromONNX(str(model_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def _detect_once_serial(
    model_path: Path,
    rgb: np.ndarray,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> list[AnimeBox]:
    """单模型加载 -> 前向推理 -> 立即释放，保证常驻内存 0 MB。"""
    net: cv2.dnn.Net | None = None
    blob: np.ndarray | None = None
    outs: Sequence[np.ndarray] | None = None
    h, w = rgb.shape[:2]
    try:
        canvas, scale, pad_x, pad_y = _letterbox(rgb, size=INPUT_SIZE)
        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 255.0,
            size=(INPUT_SIZE, INPUT_SIZE),
            mean=(0.0, 0.0, 0.0),
            swapRB=False,
            crop=False,
        )
        net = _load_onnx_net(model_path)
        net.setInput(blob)

        available_names = list(net.getUnconnectedOutLayersNames())
        out_names = list(_HEAD_OUTPUT_NAMES)
        if not all(name in available_names for name in out_names):
            out_names = available_names

        raw_outs = net.forward(out_names)
        if isinstance(raw_outs, np.ndarray):
            outs = [raw_outs]
        else:
            outs = list(raw_outs)

        boxes, scores = _decode_raw_heads(out_names, outs, conf_thresh=conf_thresh)
        if boxes.shape[0] == 0:
            return []

        # 映射回原图坐标系并钳位
        inv_scale = 1.0 / max(scale, 1e-6)
        boxes_orig = boxes.copy()
        boxes_orig[:, 0] = np.clip((boxes[:, 0] - pad_x) * inv_scale, 0.0, float(w))
        boxes_orig[:, 1] = np.clip((boxes[:, 1] - pad_y) * inv_scale, 0.0, float(h))
        boxes_orig[:, 2] = np.clip((boxes[:, 2] - pad_x) * inv_scale, 0.0, float(w))
        boxes_orig[:, 3] = np.clip((boxes[:, 3] - pad_y) * inv_scale, 0.0, float(h))

        valid = (boxes_orig[:, 2] > boxes_orig[:, 0] + 1.0) & (
            boxes_orig[:, 3] > boxes_orig[:, 1] + 1.0
        )
        boxes_orig = boxes_orig[valid]
        scores = scores[valid]
        if boxes_orig.shape[0] == 0:
            return []

        keep_indices = _nms_boxes(boxes_orig, scores, iou_thresh=iou_thresh)
        results = [
            AnimeBox(
                x1=float(boxes_orig[i, 0]),
                y1=float(boxes_orig[i, 1]),
                x2=float(boxes_orig[i, 2]),
                y2=float(boxes_orig[i, 3]),
                conf=float(scores[i]),
            )
            for i in keep_indices
        ]
        results.sort(key=lambda b: b.conf, reverse=True)
        return results
    finally:
        del outs, net, blob
        gc.collect()


def estimate_single_eye_tilt(rgb: np.ndarray, eye: AnimeBox) -> float:
    """在单眼框上半部（0..58% h）取最暗 25% 像素做加权 OLS 斜率拟合。

    返回弧度，钳位在 `[-28°, +28°]`。
    """
    h, w = rgb.shape[:2]
    x0 = max(0, min(w - 1, int(math.floor(eye.x1))))
    x1 = max(x0 + 1, min(w, int(math.ceil(eye.x2))))
    y0 = max(0, min(h - 1, int(math.floor(eye.y1))))
    upper_h = max(2, int(math.ceil(eye.h * 0.58)))
    y1 = max(y0 + 1, min(h, int(math.floor(eye.y1)) + upper_h))

    patch = rgb[y0:y1, x0:x1]
    if patch.size == 0 or patch.shape[1] < 3 or patch.shape[0] < 2:
        return 0.0

    lum = (
        0.299 * patch[:, :, 0].astype(np.float32)
        + 0.587 * patch[:, :, 1].astype(np.float32)
        + 0.114 * patch[:, :, 2].astype(np.float32)
    )
    thresh = float(np.percentile(lum, 25.0))
    mask = lum <= thresh
    ys, xs = np.nonzero(mask)
    if xs.size < 5:
        return 0.0

    dark_vals = lum[ys, xs]
    weights = np.maximum(1.0, (thresh + 1.0) - dark_vals).astype(np.float64)
    xf = xs.astype(np.float64)
    yf = ys.astype(np.float64)

    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        return 0.0
    mx = float(np.sum(weights * xf) / w_sum)
    my = float(np.sum(weights * yf) / w_sum)
    dx = xf - mx
    denom = float(np.sum(weights * dx * dx))
    if denom <= 1e-6:
        return 0.0
    slope = float(np.sum(weights * dx * (yf - my)) / denom)
    limit = math.radians(28.0)
    return max(-limit, min(limit, math.atan(slope)))


def apply_single_eye_occlusion_guardrail(
    eyes: Sequence[AnimeBox],
) -> tuple[AnimeEyeDetection, ...]:
    """通用单眼遮挡护栏：若两眼宽比 `< 0.65`，将较窄眼标记为 `occluded=True`。"""
    if not eyes:
        return ()
    if len(eyes) == 1:
        return (AnimeEyeDetection(box=eyes[0], occluded=False),)

    top_two = sorted(eyes, key=lambda b: b.conf, reverse=True)[:2]
    le, re = sorted(top_two, key=lambda b: b.cx)
    max_w = max(le.w, re.w)
    min_w = min(le.w, re.w)
    if max_w > 1e-6 and min_w < OCCLUDED_EYE_WIDTH_RATIO * max_w:
        le_occ = le.w < re.w
        return (
            AnimeEyeDetection(box=le, occluded=le_occ),
            AnimeEyeDetection(box=re, occluded=not le_occ),
        )
    return (
        AnimeEyeDetection(box=le, occluded=False),
        AnimeEyeDetection(box=re, occluded=False),
    )


def detect_anime_face_and_eyes(
    image_rgb: np.ndarray,
    models_dir: Path | str | None = None,
) -> AnimeDetectionResult | None:
    """串行执行二次元人脸与眼睛检测；无模型或未命中人脸时静默返回 `None`。"""
    resolved_dir = resolve_models_dir(models_dir)
    if resolved_dir is None:
        return None

    face_model = resolved_dir / FACE_MODEL_FILENAME
    eye_model = resolved_dir / EYE_MODEL_FILENAME
    try:
        faces = _detect_once_serial(face_model, image_rgb, conf_thresh=0.25, iou_thresh=0.45)
        if not faces:
            return None
        best_face = faces[0]
        del faces

        raw_eyes = _detect_once_serial(eye_model, image_rgb, conf_thresh=0.25, iou_thresh=0.45)
    except (OSError, ValueError, cv2.error) as exc:
        logger.warning("Anime ONNX detector unavailable, falling back to rigid mode: %s", exc)
        return None

    # 仅保留中心点落在 1.12x 扩张脸框内的眼睛
    fcx, fcy = best_face.cx, best_face.cy
    half_w = best_face.w * 0.56
    half_h = best_face.h * 0.56
    filtered_eyes = [
        eye
        for eye in raw_eyes
        if (fcx - half_w) <= eye.cx <= (fcx + half_w) and (fcy - half_h) <= eye.cy <= (fcy + half_h)
    ]

    eye_dets = apply_single_eye_occlusion_guardrail(filtered_eyes)
    if len(eye_dets) >= 2:
        le, re = eye_dets[0].box, eye_dets[1].box
        raw_theta = math.atan2(re.cy - le.cy, re.cx - le.cx)
        max_theta = math.radians(52.0)
        theta_rad = max(-max_theta, min(max_theta, raw_theta))
        eye_mode = "two_eye_occluded" if any(e.occluded for e in eye_dets) else "two_eye"
    elif len(eye_dets) == 1:
        theta_rad = estimate_single_eye_tilt(image_rgb, eye_dets[0].box)
        eye_mode = "single_eye"
    else:
        theta_rad = 0.0
        eye_mode = "face_only"

    return AnimeDetectionResult(
        face=best_face,
        eyes=eye_dets,
        theta_rad=theta_rad,
        eye_mode=eye_mode,
    )


# ---------------------------------------------------------------------------
# 纯 Python Protobuf YOLOv8 ONNX 动态头剥离工具（零 `onnx` 依赖）
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Invalid protobuf varint.")
    raise ValueError("Truncated protobuf varint.")


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_tag(field_no: int, wire_type: int) -> bytes:
    return _encode_varint((field_no << 3) | wire_type)


def _encode_ld_field(field_no: int, payload: bytes) -> bytes:
    return _encode_tag(field_no, 2) + _encode_varint(len(payload)) + payload


def _parse_fields(
    buf: bytes, start: int = 0, end: int | None = None
) -> list[tuple[int, int, bytes]]:
    """按原始字节切片解析 protobuf 字段列表 `(field_no, wire_type, raw_value)`。"""
    limit = len(buf) if end is None else end
    pos = start
    fields: list[tuple[int, int, bytes]] = []
    while pos < limit:
        tag, pos = _read_varint(buf, pos, limit)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val_start = pos
            _, pos = _read_varint(buf, pos, limit)
            fields.append((field_no, wire_type, buf[val_start:pos]))
        elif wire_type == 1:
            if pos + 8 > limit:
                raise ValueError("Truncated 64-bit protobuf field.")
            fields.append((field_no, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos, limit)
            if pos + length > limit:
                raise ValueError("Truncated length-delimited protobuf field.")
            fields.append((field_no, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            if pos + 4 > limit:
                raise ValueError("Truncated 32-bit protobuf field.")
            fields.append((field_no, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}.")
    return fields


def _encode_fields(fields: Sequence[tuple[int, int, bytes]]) -> bytes:
    chunks: list[bytes] = []
    for field_no, wire_type, raw in fields:
        chunks.append(_encode_tag(field_no, wire_type))
        if wire_type == 2:
            chunks.append(_encode_varint(len(raw)))
        chunks.append(raw)
    return b"".join(chunks)


def _extract_node_io(node_bytes: bytes) -> tuple[list[str], list[str]]:
    inputs: list[str] = []
    outputs: list[str] = []
    for fno, wtype, raw in _parse_fields(node_bytes):
        if wtype == 2 and fno == 1:
            name = raw.decode("utf-8", errors="replace")
            if name:
                inputs.append(name)
        elif wtype == 2 and fno == 2:
            name = raw.decode("utf-8", errors="replace")
            if name:
                outputs.append(name)
    return inputs, outputs


def _extract_named_field(msg_bytes: bytes, target_field_no: int) -> str:
    for fno, wtype, raw in _parse_fields(msg_bytes):
        if fno == target_field_no and wtype == 2:
            return raw.decode("utf-8", errors="replace")
    return ""


def _build_static_value_info(name: str, dims: Sequence[int] | None = None) -> bytes:
    """构建 FLOAT 类型的 ONNX `ValueInfoProto`；可选静态维度。"""
    tensor_fields: list[tuple[int, int, bytes]] = [(1, 0, _encode_varint(1))]  # elem_type = FLOAT
    if dims is not None:
        shape_chunks: list[bytes] = []
        for dim in dims:
            dim_msg = _encode_tag(1, 0) + _encode_varint(int(dim))
            shape_chunks.append(_encode_ld_field(1, dim_msg))
        tensor_fields.append((2, 2, b"".join(shape_chunks)))
    type_msg = _encode_ld_field(1, _encode_fields(tensor_fields))
    return _encode_ld_field(1, name.encode("utf-8")) + _encode_ld_field(2, type_msg)


def _rewrite_input_shape(value_info_bytes: bytes, dims: Sequence[int]) -> bytes:
    """将输入 `ValueInfoProto` 的 `shape` 改写为静态 `dims`（保留原 `name` 与 `elem_type`）。"""
    out_fields: list[tuple[int, int, bytes]] = []
    shape_chunks = [
        _encode_ld_field(1, _encode_tag(1, 0) + _encode_varint(int(d))) for d in dims
    ]
    static_shape = b"".join(shape_chunks)

    replaced = False
    for fno, wtype, raw in _parse_fields(value_info_bytes):
        if fno == 2 and wtype == 2:
            type_fields: list[tuple[int, int, bytes]] = []
            for tfno, twtype, traw in _parse_fields(raw):
                if tfno == 1 and twtype == 2:
                    t_fields = [
                        (f, w, r) for f, w, r in _parse_fields(traw) if f != 2
                    ]
                    t_fields.append((2, 2, static_shape))
                    type_fields.append((1, 2, _encode_fields(t_fields)))
                    replaced = True
                else:
                    type_fields.append((tfno, twtype, traw))
            out_fields.append((2, 2, _encode_fields(type_fields)))
        else:
            out_fields.append((fno, wtype, raw))

    if not replaced:
        name = _extract_named_field(value_info_bytes, 1)
        return _build_static_value_info(name, dims)
    return _encode_fields(out_fields)


def strip_yolov8_onnx_head(
    src_path: Path | str,
    dst_path: Path | str,
    *,
    target_outputs: Sequence[str] = _HEAD_OUTPUT_NAMES,
    input_size: int = INPUT_SIZE,
) -> dict[str, int]:
    """纯 Python protobuf 剥离 YOLOv8 动态锚点解码头并静态化输入维度。

    返回 `{"nodes_before", "nodes_after", "outputs"}`。
    """
    src = Path(src_path)
    dst = Path(dst_path)
    model_bytes = src.read_bytes()
    model_fields = _parse_fields(model_bytes)

    graph_idx: int | None = None
    for idx, (fno, wtype, _) in enumerate(model_fields):
        if fno == 7 and wtype == 2:
            graph_idx = idx
            break
    if graph_idx is None:
        raise ValueError("ONNX ModelProto is missing graph (field 7).")

    graph_fields = _parse_fields(model_fields[graph_idx][2])
    all_nodes: list[bytes] = []
    node_inputs: list[list[str]] = []
    producer_by_output: dict[str, int] = {}
    initializers: list[tuple[str, bytes]] = []
    other_graph_fields: list[tuple[int, int, bytes]] = []
    graph_inputs: list[bytes] = []
    value_infos: list[tuple[str, bytes]] = []

    for fno, wtype, raw in graph_fields:
        if fno == 1 and wtype == 2:
            idx = len(all_nodes)
            ins, outs = _extract_node_io(raw)
            all_nodes.append(raw)
            node_inputs.append(ins)
            for out_name in outs:
                producer_by_output[out_name] = idx
        elif fno == 5 and wtype == 2:
            init_name = _extract_named_field(raw, 8)
            initializers.append((init_name, raw))
        elif fno == 11 and wtype == 2:
            graph_inputs.append(raw)
        elif fno == 12 and wtype == 2:
            # 替换输出列表为目标 raw Conv 头
            continue
        elif fno == 13 and wtype == 2:
            value_infos.append((_extract_named_field(raw, 1), raw))
        else:
            other_graph_fields.append((fno, wtype, raw))

    targets = list(target_outputs)
    missing = [name for name in targets if name not in producer_by_output]
    if missing:
        raise ValueError(f"Target output(s) not found in ONNX graph: {missing}")

    # 反向遍历祖先节点与所需张量集合
    kept_node_indices: set[int] = set()
    needed_tensors: set[str] = set(targets)
    stack: list[str] = list(targets)
    while stack:
        tensor_name = stack.pop()
        prod_idx = producer_by_output.get(tensor_name)
        if prod_idx is None or prod_idx in kept_node_indices:
            continue
        kept_node_indices.add(prod_idx)
        for inp_name in node_inputs[prod_idx]:
            if inp_name not in needed_tensors:
                needed_tensors.add(inp_name)
                stack.append(inp_name)

    kept_nodes = [raw for idx, raw in enumerate(all_nodes) if idx in kept_node_indices]
    kept_initializers = [raw for name, raw in initializers if name in needed_tensors]
    static_dims = (1, 3, int(input_size), int(input_size))
    new_inputs = [
        _rewrite_input_shape(raw, static_dims)
        if (_extract_named_field(raw, 1) == "images" or idx == 0)
        else raw
        for idx, raw in enumerate(graph_inputs)
    ]

    vi_by_name = {name: raw for name, raw in value_infos if name}
    new_outputs = [
        vi_by_name.get(name, _build_static_value_info(name)) for name in targets
    ]
    kept_value_infos = [
        raw for name, raw in value_infos if name in needed_tensors and name not in targets
    ]

    rebuilt_graph_fields: list[tuple[int, int, bytes]] = []
    for raw in kept_nodes:
        rebuilt_graph_fields.append((1, 2, raw))
    rebuilt_graph_fields.extend(other_graph_fields)
    for raw in kept_initializers:
        rebuilt_graph_fields.append((5, 2, raw))
    for raw in new_inputs:
        rebuilt_graph_fields.append((11, 2, raw))
    for raw in new_outputs:
        rebuilt_graph_fields.append((12, 2, raw))
    for raw in kept_value_infos:
        rebuilt_graph_fields.append((13, 2, raw))

    rebuilt_model_fields = list(model_fields)
    rebuilt_model_fields[graph_idx] = (7, 2, _encode_fields(rebuilt_graph_fields))

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(_encode_fields(rebuilt_model_fields))

    return {
        "nodes_before": len(all_nodes),
        "nodes_after": len(kept_nodes),
        "outputs": len(targets),
    }
