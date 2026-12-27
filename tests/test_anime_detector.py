"""离线单测：`core.anime_detector` 检测逻辑、遮挡护栏、倾角拟合与纯 Python protobuf 剥头。"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import anime_detector as ad
from core.anime_detector import (
    EYE_MODEL_FILENAME,
    FACE_MODEL_FILENAME,
    INPUT_SIZE,
    MODEL_ENV_VAR,
    AnimeBox,
    apply_single_eye_occlusion_guardrail,
    detect_anime_face_and_eyes,
    estimate_single_eye_tilt,
    resolve_models_dir,
    strip_yolov8_onnx_head,
)


def _create_dummy_model_pair(directory: Path, size: int = 16) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / FACE_MODEL_FILENAME).write_bytes(b"x" * size)
    (directory / EYE_MODEL_FILENAME).write_bytes(b"y" * size)
    return directory


def test_resolve_models_dir_priority_and_empty_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / FACE_MODEL_FILENAME).write_bytes(b"")
    (empty_dir / EYE_MODEL_FILENAME).write_bytes(b"nonempty")
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)

    assert resolve_models_dir(empty_dir) is None

    env_dir = _create_dummy_model_pair(tmp_path / "env_models")
    monkeypatch.setenv(MODEL_ENV_VAR, str(env_dir))
    assert resolve_models_dir() == env_dir

    explicit_dir = _create_dummy_model_pair(tmp_path / "explicit_models")
    assert resolve_models_dir(explicit_dir) == explicit_dir

    # Invalid explicit dir gracefully falls through to env var
    assert resolve_models_dir(empty_dir) == env_dir


def test_letterbox_preserves_aspect_and_inverse_mapping() -> None:
    wide = np.full((360, 720, 3), 200, dtype=np.uint8)
    canvas, scale, pad_x, pad_y = ad._letterbox(wide, size=INPUT_SIZE)
    assert canvas.shape == (INPUT_SIZE, INPUT_SIZE, 3)
    assert scale == pytest.approx(INPUT_SIZE / 720.0)
    assert pad_x == pytest.approx(0.0)
    assert pad_y == pytest.approx((INPUT_SIZE - 320) / 2.0)
    # Top letterbox padding must be 114
    assert int(canvas[0, 100, 0]) == 114
    # Center maps to the actual image
    assert int(canvas[INPUT_SIZE // 2, INPUT_SIZE // 2, 0]) == 200


def test_decode_raw_heads_dfl_and_sigmoid() -> None:
    names = list(ad._HEAD_OUTPUT_NAMES)
    outs: list[np.ndarray] = []
    # Stride 8 -> 80x80, stride 16 -> 40x40, stride 32 -> 20x20
    for stride in (8, 16, 32):
        g = INPUT_SIZE // stride
        box_t = np.zeros((1, 64, g, g), dtype=np.float32)
        cls_t = np.full((1, 1, g, g), -10.0, dtype=np.float32)
        if stride == 16:
            # Place a strong detection at cell (10, 12)
            # DFL peak at bin 2 for left/top, bin 4 for right/bottom
            box_t[0, 0 * 16 + 2, 10, 12] = 20.0
            box_t[0, 1 * 16 + 2, 10, 12] = 20.0
            box_t[0, 2 * 16 + 4, 10, 12] = 20.0
            box_t[0, 3 * 16 + 4, 10, 12] = 20.0
            cls_t[0, 0, 10, 12] = 4.0  # sigmoid(4.0) ~= 0.982
        outs.append(box_t)
        outs.insert(len(outs) - 1, box_t) if False else None
    # Build matching order: 3 box heads then 3 cls heads
    box_outs: list[np.ndarray] = []
    cls_outs: list[np.ndarray] = []
    for stride in (8, 16, 32):
        g = INPUT_SIZE // stride
        box_t = np.zeros((1, 64, g, g), dtype=np.float32)
        cls_t = np.full((1, 1, g, g), -10.0, dtype=np.float32)
        if stride == 16:
            box_t[0, 0 * 16 + 2, 10, 12] = 20.0
            box_t[0, 1 * 16 + 2, 10, 12] = 20.0
            box_t[0, 2 * 16 + 4, 10, 12] = 20.0
            box_t[0, 3 * 16 + 4, 10, 12] = 20.0
            cls_t[0, 0, 10, 12] = 4.0
        box_outs.append(box_t)
        cls_outs.append(cls_t)

    boxes, scores = ad._decode_raw_heads(names, box_outs + cls_outs, conf_thresh=0.5)
    assert boxes.shape == (1, 4)
    assert scores.shape == (1,)
    assert scores[0] == pytest.approx(1.0 / (1.0 + math.exp(-4.0)), rel=1e-4)
    # anchor = (12.5, 10.5), stride=16, ltrb = (2, 2, 4, 4)
    assert boxes[0, 0] == pytest.approx((12.5 - 2.0) * 16.0, abs=0.2)
    assert boxes[0, 1] == pytest.approx((10.5 - 2.0) * 16.0, abs=0.2)
    assert boxes[0, 2] == pytest.approx((12.5 + 4.0) * 16.0, abs=0.2)
    assert boxes[0, 3] == pytest.approx((10.5 + 4.0) * 16.0, abs=0.2)

    empty_boxes, empty_scores = ad._decode_raw_heads(names, box_outs + cls_outs, conf_thresh=0.999)
    assert empty_boxes.shape == (0, 4)
    assert empty_scores.shape == (0,)


def test_single_eye_occlusion_guardrail() -> None:
    assert apply_single_eye_occlusion_guardrail([]) == ()

    single = [AnimeBox(10, 20, 60, 50, 0.9)]
    res1 = apply_single_eye_occlusion_guardrail(single)
    assert len(res1) == 1 and res1[0].occluded is False

    balanced = [
        AnimeBox(150, 20, 200, 50, 0.85),
        AnimeBox(50, 20, 102, 50, 0.92),
        AnimeBox(220, 80, 260, 110, 0.30),  # lower conf ignored
    ]
    res2 = apply_single_eye_occlusion_guardrail(balanced)
    assert len(res2) == 2
    assert res2[0].box.cx < res2[1].box.cx
    assert not res2[0].occluded and not res2[1].occluded

    occluded_left = [
        AnimeBox(50, 20, 78, 50, 0.80),   # w=28 (< 0.65 * 52 = 33.8)
        AnimeBox(150, 20, 202, 50, 0.95),  # w=52
    ]
    res3 = apply_single_eye_occlusion_guardrail(occluded_left)
    assert res3[0].occluded is True
    assert res3[1].occluded is False


def test_estimate_single_eye_tilt_sign_and_clamp() -> None:
    canvas = np.full((120, 160, 3), 240, dtype=np.uint8)
    # Draw a dark upper eyelash line tilted downward to the right (~ +18 deg)
    cv2.line(canvas, (30, 34), (110, 60), (20, 15, 18), 5)
    eye = AnimeBox(25, 25, 115, 95, 0.9)
    theta = estimate_single_eye_tilt(canvas, eye)
    deg = math.degrees(theta)
    assert 8.0 <= deg <= 28.0

    # Extreme steep line gets clamped to 28 deg
    steep = np.full((120, 160, 3), 240, dtype=np.uint8)
    cv2.line(steep, (40, 25), (65, 80), (10, 10, 10), 4)
    theta_steep = estimate_single_eye_tilt(steep, eye)
    assert abs(math.degrees(theta_steep)) <= 28.001


def test_detect_anime_face_and_eyes_silent_without_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detect_anime_face_and_eyes(rgb, models_dir=tmp_path / "missing") is None


def test_detect_anime_face_and_eyes_serial_mock_and_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = _create_dummy_model_pair(tmp_path / "models")
    calls: list[str] = []

    def fake_serial(
        model_path: Path,
        rgb: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
    ) -> list[AnimeBox]:
        del rgb, conf_thresh, iou_thresh
        calls.append(model_path.name)
        if model_path.name == FACE_MODEL_FILENAME:
            return [AnimeBox(100, 80, 300, 280, 0.93)]
        return [
            AnimeBox(130, 150, 185, 190, 0.91),  # left eye inside face
            AnimeBox(220, 165, 275, 205, 0.89),  # right eye inside face (slightly lower)
            AnimeBox(10, 10, 40, 40, 0.99),      # stray eye outside face -> filtered
        ]

    monkeypatch.setattr(ad, "_detect_once_serial", fake_serial)
    rgb = np.full((360, 400, 3), 230, dtype=np.uint8)
    res = detect_anime_face_and_eyes(rgb, models_dir=models_dir)
    assert res is not None
    assert calls == [FACE_MODEL_FILENAME, EYE_MODEL_FILENAME]
    assert len(res.eyes) == 2
    assert res.eye_mode == "two_eye"
    assert res.theta_rad > 0.0  # right eye is lower than left eye

    # Empty face -> stops after face model without running eye model
    calls.clear()
    monkeypatch.setattr(ad, "_detect_once_serial", lambda *a, **kw: (calls.append(a[0].name) or []))
    assert detect_anime_face_and_eyes(rgb, models_dir=models_dir) is None
    assert calls == [FACE_MODEL_FILENAME]

    # Large tilt (-42 deg) is preserved (clamp raised to 52 deg)
    def fake_tilted(
        model_path: Path,
        rgb_in: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
    ) -> list[AnimeBox]:
        del rgb_in, conf_thresh, iou_thresh
        if model_path.name == FACE_MODEL_FILENAME:
            return [AnimeBox(60, 40, 340, 320, 0.94)]
        # dy = -90, dx = +100 -> atan2(-90, 100) ~= -42.0 deg
        return [
            AnimeBox(120, 200, 180, 260, 0.92),
            AnimeBox(220, 110, 280, 170, 0.91),
        ]

    monkeypatch.setattr(ad, "_detect_once_serial", fake_tilted)
    res_tilt = detect_anime_face_and_eyes(rgb, models_dir=models_dir)
    assert res_tilt is not None
    assert -43.5 <= math.degrees(res_tilt.theta_rad) <= -40.5


def _pb_str(field_no: int, text: str) -> bytes:
    return ad._encode_ld_field(field_no, text.encode("utf-8"))


def _pb_node(name: str, op_type: str, inputs: list[str], outputs: list[str]) -> bytes:
    chunks = [_pb_str(1, inp) for inp in inputs]
    chunks.extend(_pb_str(2, out) for out in outputs)
    chunks.append(_pb_str(3, name))
    chunks.append(_pb_str(4, op_type))
    return b"".join(chunks)


def _pb_initializer(name: str) -> bytes:
    # Minimal TensorProto with name (field 8) + float data_type (field 2 = 1)
    return ad._encode_tag(2, 0) + ad._encode_varint(1) + _pb_str(8, name)


def _pb_dynamic_value_info(name: str) -> bytes:
    # dims: [dim_param="batch", 3, dim_param="h", dim_param="w"]
    d0 = ad._encode_ld_field(1, _pb_str(2, "batch"))
    d1 = ad._encode_ld_field(1, ad._encode_tag(1, 0) + ad._encode_varint(3))
    d2 = ad._encode_ld_field(1, _pb_str(2, "h"))
    d3 = ad._encode_ld_field(1, _pb_str(2, "w"))
    shape = d0 + d1 + d2 + d3
    tensor_t = ad._encode_tag(1, 0) + ad._encode_varint(1) + ad._encode_ld_field(2, shape)
    type_proto = ad._encode_ld_field(1, tensor_t)
    return _pb_str(1, name) + ad._encode_ld_field(2, type_proto)


def test_strip_yolov8_onnx_head_pure_python_protobuf(tmp_path: Path) -> None:
    nodes = [
        _pb_node("stem", "Conv", ["images", "w_stem"], ["stem_out"]),
    ]
    inits = [_pb_initializer("w_stem"), _pb_initializer("w_unused_tail")]
    for head_out in ad._HEAD_OUTPUT_NAMES:
        w_name = f"w_{head_out}"
        inits.append(_pb_initializer(w_name))
        nodes.append(_pb_node(f"conv_{head_out}", "Conv", ["stem_out", w_name], [head_out]))
    # Tail dynamic anchor decode nodes that must be stripped
    nodes.append(
        _pb_node(
            "tail_concat",
            "Concat",
            list(ad._HEAD_OUTPUT_NAMES) + ["w_unused_tail"],
            ["tail_mid"],
        )
    )
    nodes.append(_pb_node("tail_decode", "Reshape", ["tail_mid"], ["output0"]))

    graph_chunks = [ad._encode_ld_field(1, n) for n in nodes]
    graph_chunks.append(_pb_str(2, "synthetic_yolo"))
    graph_chunks.extend(ad._encode_ld_field(5, init) for init in inits)
    graph_chunks.append(ad._encode_ld_field(11, _pb_dynamic_value_info("images")))
    graph_chunks.append(ad._encode_ld_field(12, ad._build_static_value_info("output0")))
    graph_bytes = b"".join(graph_chunks)

    model_bytes = (
        ad._encode_tag(1, 0) + ad._encode_varint(8) + ad._encode_ld_field(7, graph_bytes)
    )
    src = tmp_path / "raw_yolo.onnx"
    dst = tmp_path / "stripped_yolo.onnx"
    src.write_bytes(model_bytes)

    stats = strip_yolov8_onnx_head(src, dst)
    assert stats == {"nodes_before": 9, "nodes_after": 7, "outputs": 6}

    # Parse back and verify structure
    out_model_fields = ad._parse_fields(dst.read_bytes())
    out_graph = next(raw for fno, wtype, raw in out_model_fields if fno == 7 and wtype == 2)
    out_graph_fields = ad._parse_fields(out_graph)

    kept_inits = [
        ad._extract_named_field(raw, 8)
        for fno, wtype, raw in out_graph_fields
        if fno == 5 and wtype == 2
    ]
    assert "w_stem" in kept_inits
    assert "w_unused_tail" not in kept_inits

    out_names = [
        ad._extract_named_field(raw, 1)
        for fno, wtype, raw in out_graph_fields
        if fno == 12 and wtype == 2
    ]
    assert out_names == list(ad._HEAD_OUTPUT_NAMES)

    inp_vi = next(raw for fno, wtype, raw in out_graph_fields if fno == 11 and wtype == 2)
    dims: list[int] = []
    for fno, wtype, raw in ad._parse_fields(inp_vi):
        if fno == 2 and wtype == 2:
            for tfno, twtype, traw in ad._parse_fields(raw):
                if tfno == 1 and twtype == 2:
                    for nfno, nwtype, nraw in ad._parse_fields(traw):
                        if nfno == 2 and nwtype == 2:
                            for dfno, dwtype, draw in ad._parse_fields(nraw):
                                if dfno == 1 and dwtype == 2:
                                    for vf, vw, vraw in ad._parse_fields(draw):
                                        if vf == 1 and vw == 0:
                                            val, _ = ad._read_varint(vraw, 0, len(vraw))
                                            dims.append(val)
    assert dims == [1, 3, INPUT_SIZE, INPUT_SIZE]

    # Missing target output raises ValueError
    with pytest.raises(ValueError, match="Target output"):
        strip_yolov8_onnx_head(src, tmp_path / "bad.onnx", target_outputs=["/missing/head"])


def test_strip_yolov8_onnx_head_checks_invalid_model(tmp_path: Path) -> None:
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(ad._encode_tag(1, 0) + ad._encode_varint(8))
    with pytest.raises(ValueError, match="missing graph"):
        strip_yolov8_onnx_head(bad, tmp_path / "out.onnx")


def test_load_onnx_net_passes_uint8_ndarray_buffer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"\x08\x08\x12\x04onnx"
    tmp_onnx = tmp_path / "中文路径_model.onnx"
    tmp_onnx.write_bytes(payload)

    seen_args: list[object] = []
    backend_calls: list[int] = []
    target_calls: list[int] = []

    class FakeNet:
        def setPreferableBackend(self, backend: int) -> None:  # noqa: N802
            backend_calls.append(backend)

        def setPreferableTarget(self, target: int) -> None:  # noqa: N802
            target_calls.append(target)

    def fake_read_net(arg: object) -> FakeNet:
        seen_args.append(arg)
        return FakeNet()

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", fake_read_net)
    net = ad._load_onnx_net(tmp_onnx)
    assert isinstance(net, FakeNet)
    assert len(seen_args) == 1
    buf = seen_args[0]
    assert not isinstance(buf, bytes)
    assert isinstance(buf, np.ndarray)
    assert buf.dtype == np.uint8
    assert buf.tobytes() == payload
    assert backend_calls == [cv2.dnn.DNN_BACKEND_OPENCV]
    assert target_calls == [cv2.dnn.DNN_TARGET_CPU]
