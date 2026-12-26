"""Wave 1 单测：`QueueManager` 双引擎路由、自动降级矩阵、超时防覆盖与 `Semaphore(1)` 串行门控。"""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest

from core.config import PluginConfig
from core.local_engine import LocalRenderOptions
from core.media_utils import ImageValidationError, MediaProcessor, TempStorageCleaner
from core.models import (
    EngineKind,
    MotionPreset,
    OutputFormat,
    RenderTask,
    TaskStatus,
    WorkerErrorCode,
    WorkerHeartbeat,
    WorkerStatus,
)
from core.queue_manager import (
    GpuUnavailableError,
    QueueManager,
    TaskExecutionError,
    TaskStateError,
)

TEST_TOKEN = "test-worker-token-unit-only"
SYNTHETIC_PNG = b"\x89PNG\r\n\x1a\nsynthetic-test-png"


class FakeClock:
    """可控测试时钟。"""

    def __init__(self, start_ts: float = 1_766_740_000.0) -> None:
        self.ts = start_ts

    def now(self) -> float:
        return self.ts

    def today(self) -> date:
        return date(2026, 12, 26)

    def advance(self, seconds: float) -> None:
        self.ts += seconds


class StubMediaProcessor(MediaProcessor):
    """快速图像校验替身，隔离调度状态机测试。"""

    async def prepare_image_async(
        self,
        raw_bytes: bytes,
        *,
        max_image_side: int | None = None,
        max_pixels: int = 16_000_000,
    ) -> tuple[bytes, str]:
        del max_image_side, max_pixels
        if not raw_bytes.startswith(b"\x89PNG"):
            raise ImageValidationError("Invalid PNG payload.")
        return raw_bytes, "image/png"


class RecordingLocalEngine:
    """记录并发度与调用次数的本地 2.5D 渲染引擎替身。"""

    def __init__(self, delay_sec: float = 0.0, should_fail: bool = False) -> None:
        self.delay_sec = delay_sec
        self.should_fail = should_fail
        self.calls: list[tuple[MotionPreset, OutputFormat, LocalRenderOptions | None]] = []
        self.active = 0
        self.max_concurrent = 0

    async def render(
        self,
        input_path: Path,
        output_path: Path,
        *,
        motion: MotionPreset,
        output_format: OutputFormat,
        options: LocalRenderOptions | None = None,
    ) -> Path:
        assert input_path.is_file()
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        self.calls.append((motion, output_format, options))
        try:
            if self.delay_sec > 0:
                await asyncio.sleep(self.delay_sec)
            if self.should_fail:
                raise RuntimeError("Simulated local engine error.")
            content = b"LOCAL_MP4_BYTES" if output_format == OutputFormat.MP4 else b"GIF89aLOCAL"
            output_path.write_bytes(content)
            return output_path
        finally:
            self.active -= 1


def _build_manager(
    tmp_path: Path,
    *,
    clock: FakeClock,
    enable_local_fallback: bool = True,
    heartbeat_timeout_sec: int = 30,
    gpu_task_timeout_sec: int = 90,
    local_engine: RecordingLocalEngine | None = None,
) -> tuple[QueueManager, TempStorageCleaner, RecordingLocalEngine]:
    cfg = PluginConfig(
        worker_token=TEST_TOKEN,
        enable_local_fallback=enable_local_fallback,
        heartbeat_timeout_sec=heartbeat_timeout_sec,
        gpu_task_timeout_sec=gpu_task_timeout_sec,
        user_cooldown_sec=0,
        daily_limit_per_user=0,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    engine = local_engine or RecordingLocalEngine()
    qm = QueueManager(
        cfg,
        storage,
        local_engine=engine,
        media_processor=StubMediaProcessor(),
        time_fn=clock.now,
        date_fn=clock.today,
    )
    return qm, storage, engine


def test_models_heartbeat_and_poll_payload_helpers() -> None:
    hb = WorkerHeartbeat(
        worker_id="colab-worker-01",
        gpu_name="Tesla T4",
        vram_free_mb=12000,
        loaded_models=("liveportrait_anime",),
        idle_sec=12.5,
        status=WorkerStatus.READY,
        received_at=1000.0,
    )
    assert hb.is_online(now=1030.0, timeout_sec=30) is True
    assert hb.is_online(now=1030.01, timeout_sec=30) is False

    safe = hb.to_safe_dict(now=1005.5)
    assert safe["worker_id"] == "colab-worker-01"
    assert safe["loaded_models"] == ["liveportrait_anime"]
    assert safe["status"] == "ready"
    assert safe["age_sec"] == pytest.approx(5.5)

    hb_draining = WorkerHeartbeat(
        worker_id="colab-worker-01",
        status=WorkerStatus.DRAINING,
        received_at=1000.0,
    )
    assert hb_draining.is_online(now=1001.0, timeout_sec=30) is False

    task = RenderTask(
        task_id="t_demo1234",
        user_id="u_1",
        motion=MotionPreset.SMILE,
        output_format=OutputFormat.GIF,
        input_path="/secret/local/path/t_demo1234.png",
        max_image_side=720,
        deadline_ts=1090.0,
    )
    payload = task.to_poll_payload()
    assert payload == {
        "task_id": "t_demo1234",
        "motion": "smile",
        "output_format": "gif",
        "max_image_side": 720,
        "input_path": "/worker/tasks/t_demo1234/input",
        "deadline_ts": 1090.0,
    }
    assert "/secret/local/path" not in str(payload)
    assert task.is_terminal() is False
    task.status = TaskStatus.COMPLETED
    assert task.is_terminal() is True


async def test_offline_and_heartbeat_timeout_routing_and_fallback_toggle(tmp_path: Path) -> None:
    clock = FakeClock()

    # 1. Worker 从未上报心跳 + enable_local_fallback=True -> 自动降级
    qm, _, engine = _build_manager(tmp_path / "case1", clock=clock, enable_local_fallback=True)
    res = await qm.submit_task("u1", SYNTHETIC_PNG, motion=MotionPreset.SMILE)
    assert res.engine == EngineKind.LOCAL_25D
    assert res.fallback_reason == "worker_offline"
    assert len(engine.calls) == 1
    await qm.close()

    # 2. Worker 从未上报心跳 + enable_local_fallback=False -> 抛出 GpuUnavailableError
    qm2, _, engine2 = _build_manager(tmp_path / "case2", clock=clock, enable_local_fallback=False)
    with pytest.raises(GpuUnavailableError):
        await qm2.submit_task("u1", SYNTHETIC_PNG)
    assert len(engine2.calls) == 0

    # 3. 即使 enable_local_fallback=False，显式 force_local=True 依然允许走本地 2.5D
    res_forced = await qm2.submit_task("u1", SYNTHETIC_PNG, force_local=True)
    assert res_forced.engine == EngineKind.LOCAL_25D
    assert res_forced.fallback_reason is None
    assert len(engine2.calls) == 1
    await qm2.close()

    # 4. 心跳超时 (>30s) 自动降级
    qm3, _, _ = _build_manager(
        tmp_path / "case3",
        clock=clock,
        enable_local_fallback=True,
        heartbeat_timeout_sec=30,
    )
    qm3.record_heartbeat(worker_id="colab-01", gpu_name="Tesla T4", status=WorkerStatus.READY)
    assert qm3.is_worker_online() is True
    clock.advance(31.0)
    assert qm3.is_worker_online() is False
    res_hb_expired = await qm3.submit_task("u1", SYNTHETIC_PNG)
    assert res_hb_expired.engine == EngineKind.LOCAL_25D
    assert res_hb_expired.fallback_reason == "heartbeat_timeout"
    await qm3.close()


async def test_draining_heartbeat_immediately_wakes_queued_task_for_fallback(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    qm, _, engine = _build_manager(tmp_path, clock=clock, enable_local_fallback=True)
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)

    submit_coro = asyncio.create_task(qm.submit_task("u1", SYNTHETIC_PNG, motion=MotionPreset.NOD))
    await asyncio.sleep(0.02)
    assert qm.get_status_snapshot()["queue_depth"] == 1

    # Worker 即将 unassign 前上报 draining 心跳：排队任务立即切回本地 2.5D
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.DRAINING)
    assert qm.is_worker_online() is False

    res = await asyncio.wait_for(submit_coro, timeout=1.0)
    assert res.engine == EngineKind.LOCAL_25D
    assert res.fallback_reason == "worker_draining"
    assert len(engine.calls) == 1
    assert qm.get_status_snapshot()["queue_depth"] == 0
    await qm.close()


async def test_gpu_main_path_poll_filter_and_complete(tmp_path: Path) -> None:
    clock = FakeClock()
    qm, storage, engine = _build_manager(tmp_path, clock=clock, enable_local_fallback=True)
    qm.record_heartbeat(worker_id="colab-01", gpu_name="NVIDIA L4", status=WorkerStatus.READY)

    submit_coro = asyncio.create_task(
        qm.submit_task(
            "u1",
            SYNTHETIC_PNG,
            motion=MotionPreset.WINK,
            output_format=OutputFormat.GIF,
        )
    )
    await asyncio.sleep(0.02)

    # 不支持 wink 的 Worker 拉不到该任务（返回 None）
    no_match = await qm.poll_next_task(
        "colab-other",
        timeout_sec=0.05,
        supported_motions=["idle", "smile"],
    )
    assert no_match is None

    # 支持 wink 的 Worker 成功拉取并转为 DISPATCHED
    polled = await qm.poll_next_task(
        "colab-01",
        timeout_sec=30.0,  # 超过 25s 会被内部安全限幅
        supported_motions=["idle", "wink"],
    )
    assert polled is not None
    assert polled.status == TaskStatus.DISPATCHED
    assert polled.deadline_ts == pytest.approx(clock.now() + 90.0)

    input_path, mime = qm.get_task_input(polled.task_id)
    assert mime == "image/png"
    assert input_path.read_bytes() == SYNTHETIC_PNG

    temp_upload = storage.allocate_temp_upload_path("upload_01", OutputFormat.GIF)
    temp_upload.write_bytes(b"GIF89aGPU_RESULT")
    completed = await qm.complete_gpu_task(
        polled.task_id,
        temp_upload,
        output_format=OutputFormat.GIF,
        content_type="image/gif",
        bytes_size=16,
        render_ms=1450,
    )

    result = await asyncio.wait_for(submit_coro, timeout=1.0)
    assert result.task_id == polled.task_id
    assert result.engine == EngineKind.COLAB_LIVEPORTRAIT
    assert result.media_id == completed.media_id
    assert result.render_ms == 1450
    assert result.bytes_size == 16
    assert len(engine.calls) == 0

    # 已完成任务再次提交 /input、/result、/fail 一律 410 ERR_TASK_EXPIRED（幂等防覆盖）
    with pytest.raises(TaskStateError) as err_input:
        qm.get_task_input(polled.task_id)
    assert (err_input.value.status_code, err_input.value.error_code) == (
        410,
        WorkerErrorCode.TASK_EXPIRED,
    )

    late_file = storage.allocate_temp_upload_path("late_01", OutputFormat.GIF)
    late_file.write_bytes(b"LATE_OVERWRITE")
    with pytest.raises(TaskStateError) as err_res:
        await qm.complete_gpu_task(
            polled.task_id,
            late_file,
            output_format=OutputFormat.GIF,
            content_type="image/gif",
            bytes_size=14,
        )
    assert (err_res.value.status_code, err_res.value.error_code) == (
        410,
        WorkerErrorCode.TASK_EXPIRED,
    )
    assert not late_file.exists()

    with pytest.raises(TaskStateError) as err_fail:
        qm.fail_gpu_task(polled.task_id, error_code=WorkerErrorCode.GPU_OOM)
    assert (err_fail.value.status_code, err_fail.value.error_code) == (
        410,
        WorkerErrorCode.TASK_EXPIRED,
    )
    await qm.close()


async def test_gpu_90s_timeout_triggers_fallback_and_blocks_late_callbacks(tmp_path: Path) -> None:
    clock = FakeClock()
    qm, storage, engine = _build_manager(
        tmp_path,
        clock=clock,
        enable_local_fallback=True,
        gpu_task_timeout_sec=90,
    )
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)

    submit_coro = asyncio.create_task(qm.submit_task("u1", SYNTHETIC_PNG))
    polled = await qm.poll_next_task("colab-01", timeout_sec=1.0)
    assert polled is not None

    # 模拟经过 91 秒超过 gpu_task_timeout_sec=90
    clock.advance(91.0)

    # 迟到的 /result 立即被拒绝并返回 410 ERR_TASK_EXPIRED，同时唤醒主协程自动降级
    late_tmp = storage.allocate_temp_upload_path("late_timeout", OutputFormat.MP4)
    late_tmp.write_bytes(b"LATE_GPU_MP4")
    with pytest.raises(TaskStateError) as exc_late:
        await qm.complete_gpu_task(
            polled.task_id,
            late_tmp,
            output_format=OutputFormat.MP4,
            content_type="video/mp4",
            bytes_size=12,
        )
    assert (exc_late.value.status_code, exc_late.value.error_code) == (
        410,
        WorkerErrorCode.TASK_EXPIRED,
    )
    assert not late_tmp.exists()

    # 任务自动完成本地 2.5D 降级，结果不被覆盖
    result = await asyncio.wait_for(submit_coro, timeout=1.0)
    assert result.engine == EngineKind.LOCAL_25D
    assert result.fallback_reason == "gpu_task_timeout"
    assert len(engine.calls) == 1
    assert Path(result.file_path).read_bytes() == b"LOCAL_MP4_BYTES"

    # 降级完成后再次迟到 /fail 同样安全返回 410，不触发二次降级
    with pytest.raises(TaskStateError) as exc_late_fail:
        qm.fail_gpu_task(
            polled.task_id,
            error_code=WorkerErrorCode.INFERENCE_FAILED,
            fallback_recommended=True,
        )
    assert (exc_late_fail.value.status_code, exc_late_fail.value.error_code) == (
        410,
        WorkerErrorCode.TASK_EXPIRED,
    )
    assert len(engine.calls) == 1
    await qm.close()


async def test_gpu_timeout_without_fallback_raises_task_execution_error(tmp_path: Path) -> None:
    clock = FakeClock()
    qm, _, _ = _build_manager(
        tmp_path,
        clock=clock,
        enable_local_fallback=False,
        gpu_task_timeout_sec=90,
    )
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)

    submit_coro = asyncio.create_task(qm.submit_task("u1", SYNTHETIC_PNG))
    polled = await qm.poll_next_task("colab-01", timeout_sec=1.0)
    assert polled is not None

    clock.advance(90.5)
    assert qm.check_timeouts() == 1

    with pytest.raises(TaskExecutionError) as exc:
        await asyncio.wait_for(submit_coro, timeout=1.0)
    assert exc.value.error_code == WorkerErrorCode.TASK_EXPIRED
    await qm.close()


@pytest.mark.parametrize(
    ("error_code", "fallback_recommended", "enable_fallback", "expect_fallback"),
    [
        (WorkerErrorCode.NO_FACE_DETECTED, True, True, True),
        (WorkerErrorCode.GPU_OOM, True, True, True),
        (WorkerErrorCode.INFERENCE_FAILED, False, True, False),
        (WorkerErrorCode.NO_FACE_DETECTED, True, False, False),
    ],
)
async def test_worker_fail_callback_matrix(
    tmp_path: Path,
    error_code: WorkerErrorCode,
    fallback_recommended: bool,
    enable_fallback: bool,
    expect_fallback: bool,
) -> None:
    clock = FakeClock()
    qm, _, engine = _build_manager(
        tmp_path,
        clock=clock,
        enable_local_fallback=enable_fallback,
    )
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)

    submit_coro = asyncio.create_task(qm.submit_task("u1", SYNTHETIC_PNG))
    polled = await qm.poll_next_task("colab-01", timeout_sec=1.0)
    assert polled is not None

    triggered = qm.fail_gpu_task(
        polled.task_id,
        error_code=error_code,
        message=f"Simulated {error_code.value}",
        fallback_recommended=fallback_recommended,
    )
    assert triggered is expect_fallback

    if expect_fallback:
        res = await asyncio.wait_for(submit_coro, timeout=1.0)
        assert res.engine == EngineKind.LOCAL_25D
        assert res.fallback_reason == error_code.value
        assert len(engine.calls) == 1
    else:
        with pytest.raises(TaskExecutionError) as exc:
            await asyncio.wait_for(submit_coro, timeout=1.0)
        assert exc.value.error_code == error_code
        assert len(engine.calls) == 0

    await qm.close()


async def test_local_semaphore_enforces_strict_serial_execution(tmp_path: Path) -> None:
    clock = FakeClock()
    slow_engine = RecordingLocalEngine(delay_sec=0.04)
    qm, _, _ = _build_manager(
        tmp_path,
        clock=clock,
        enable_local_fallback=True,
        local_engine=slow_engine,
    )

    # 同时提交 3 个本地 2.5D 任务（包含强制 local 与离线降级）
    results = await asyncio.gather(
        qm.submit_task("u1", SYNTHETIC_PNG, force_local=True),
        qm.submit_task("u2", SYNTHETIC_PNG, force_local=False),
        qm.submit_task("u3", SYNTHETIC_PNG, force_local=True),
    )
    assert len(results) == 3
    assert all(r.engine == EngineKind.LOCAL_25D for r in results)
    assert slow_engine.max_concurrent == 1
    assert len(slow_engine.calls) == 3
    await qm.close()


async def test_force_local_ignores_online_gpu_worker(tmp_path: Path) -> None:
    clock = FakeClock()
    qm, _, engine = _build_manager(tmp_path, clock=clock, enable_local_fallback=False)
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)
    assert qm.is_worker_online() is True

    res = await qm.submit_task("u1", SYNTHETIC_PNG, force_local=True)
    assert res.engine == EngineKind.LOCAL_25D
    assert res.fallback_reason is None
    assert len(engine.calls) == 1
    await qm.close()


async def test_close_unblocks_waiting_pollers_and_tasks(tmp_path: Path) -> None:
    clock = FakeClock()
    qm, _, _ = _build_manager(tmp_path, clock=clock, enable_local_fallback=True)
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)

    poller = asyncio.create_task(qm.poll_next_task("colab-01", timeout_sec=10.0))
    await asyncio.sleep(0.02)
    await qm.close()

    assert await asyncio.wait_for(poller, timeout=1.0) is None


async def test_gpu_unavailable_does_not_consume_cooldown_or_daily_quota(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = PluginConfig(
        worker_token=TEST_TOKEN,
        enable_local_fallback=False,
        user_cooldown_sec=30,
        daily_limit_per_user=1,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    qm = QueueManager(
        cfg,
        storage,
        local_engine=RecordingLocalEngine(),
        media_processor=StubMediaProcessor(),
        time_fn=clock.now,
        date_fn=clock.today,
    )

    with pytest.raises(GpuUnavailableError):
        await qm.submit_task("user_q", SYNTHETIC_PNG)

    snap = qm.get_status_snapshot(user_id="user_q")
    assert snap["user"]["daily_used"] == 0
    assert snap["user"]["cooldown_remaining_sec"] == 0.0
    assert qm.get_status_snapshot()["queue_depth"] == 0
    assert list(storage.inputs_dir.iterdir()) == []

    # 紧接着显式走本地 2.5D 仍可立即成功（证明未误扣冷却与配额）
    res = await qm.submit_task("user_q", SYNTHETIC_PNG, force_local=True)
    assert res.engine == EngineKind.LOCAL_25D
    snap_after = qm.get_status_snapshot(user_id="user_q")
    assert snap_after["user"]["daily_used"] == 1
    await qm.close()


async def test_prune_expired_terminal_tasks_preserves_recent_410(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = PluginConfig(
        worker_token=TEST_TOKEN,
        enable_local_fallback=True,
        temp_file_ttl_sec=60,
        user_cooldown_sec=0,
        daily_limit_per_user=0,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    qm = QueueManager(
        cfg,
        storage,
        local_engine=RecordingLocalEngine(),
        media_processor=StubMediaProcessor(),
        time_fn=clock.now,
        date_fn=clock.today,
    )
    qm.record_heartbeat(worker_id="colab-01", status=WorkerStatus.READY)

    # 先完成一个本地任务，生成终态记录
    done_res = await qm.submit_task("u1", SYNTHETIC_PNG, force_local=True)
    done_id = done_res.task_id

    # 同时保留一个活跃的 DISPATCHED 任务
    active_coro = asyncio.create_task(qm.submit_task("u2", SYNTHETIC_PNG))
    polled = await qm.poll_next_task("colab-01", timeout_sec=1.0)
    assert polled is not None

    # TTL 内（30s <= 60s）：终态记录不得被裁剪，迟到 /result 仍返回 410
    clock.advance(30.0)
    assert qm.prune_expired_tasks() == 0
    assert qm.get_task(done_id) is not None
    late_file = storage.allocate_temp_upload_path("late_in_ttl", OutputFormat.MP4)
    late_file.write_bytes(b"LATE")
    with pytest.raises(TaskStateError) as exc_410:
        await qm.complete_gpu_task(
            done_id,
            late_file,
            output_format=OutputFormat.MP4,
            content_type="video/mp4",
            bytes_size=4,
        )
    assert (exc_410.value.status_code, exc_410.value.error_code) == (
        410,
        WorkerErrorCode.TASK_EXPIRED,
    )

    # 超过 TTL（61s > 60s）：仅裁剪过期终态记录，活跃 DISPATCHED 任务保留
    clock.advance(31.0)
    assert qm.prune_expired_tasks() == 1
    assert qm.get_task(done_id) is None
    assert qm.get_task(polled.task_id) is not None

    with pytest.raises(TaskStateError) as exc_404:
        qm.get_task_input(done_id)
    assert (exc_404.value.status_code, exc_404.value.error_code) == (
        404,
        WorkerErrorCode.TASK_NOT_FOUND,
    )

    # 清理活跃任务
    qm.fail_gpu_task(polled.task_id, fallback_recommended=True)
    await asyncio.wait_for(active_coro, timeout=1.0)
    await qm.close()
