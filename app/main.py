"""FastAPI 入口：会合服务 HTTP 接口。

接口一览
========

``POST /checkin``   进程报到（重复报到沿用原租约，不续租）
``POST /renew``     续租（过期租约返回 410，不可恢复）
``POST /leave``     退出已失效的旧轮，回到候补池重新申请
``POST /wait``      等组长轮询：凑齐人数后返回轮次号、固定成员名单和 rank
``GET  /status``    观测当前状态（不含租约回收副作用）
``GET  /healthz``   容器健康检查

检查点
------

``PUT  /rounds/{round_id}/steps/{training_step}/shards/{rank}``
                    组员凭轮次号与有效租约上传二进制分片（写盘不阻塞其他接口）
``POST /checkpoints/publish``
                    同轮同步全部分片落盘、且轮次与全组租约仍有效时发布
``GET  /checkpoints/latest``
                    最新检查点的编号、训练步与 rank 列表
``GET  /checkpoints``
                    全部已发布检查点（编号小的仍可下载）
``GET  /checkpoints/{checkpoint_id}``
                    指定检查点元数据
``GET  /checkpoints/{checkpoint_id}/shards/{rank}``
                    恢复端凭编号与 rank 下载分片
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from .config import Settings, load_settings
from .models import (
    CheckinRequest,
    LeaveRequest,
    PublishCheckpointRequest,
    RenewRequest,
    WaitRequest,
)
from .store import RendezvousError, RendezvousStore, ShardTooLarge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    store = RendezvousStore(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 重启后只恢复已发布检查点；未发布暂存区一律清空
        await store.recover_published()
        await store.start_reaper()
        app.state.store = store
        try:
            yield
        finally:
            await store.stop_reaper()

    app = FastAPI(
        title="多机训练会合服务",
        version="1.1.0",
        description=(
            "基于租约的训练进程会合（rendezvous）服务：报到、等组、轮次失效与重组，"
            "以及按轮次/训练步上传分片、原子发布与恢复下载的检查点 API。"
        ),
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.settings = settings

    @app.exception_handler(RendezvousError)
    async def rendezvous_error_handler(request: Request, exc: RendezvousError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "message": str(exc)},
        )

    @app.post("/checkin")
    async def checkin(body: CheckinRequest):
        return await store.checkin(body.instance_id, body.address)

    @app.post("/renew")
    async def renew(body: RenewRequest):
        return await store.renew(body.lease_id)

    @app.post("/leave")
    async def leave(body: LeaveRequest):
        return await store.leave(body.lease_id)

    @app.post("/wait")
    async def wait(body: WaitRequest):
        timeout = body.timeout if body.timeout is not None else settings.default_wait
        timeout = min(max(timeout, 0.1), settings.max_wait)
        return await store.wait_for_group(body.lease_id, body.last_round_id, timeout)

    # ---------------------------------------------------------------- #
    # 检查点：分片上传
    # ---------------------------------------------------------------- #
    @app.put(
        "/rounds/{round_id}/steps/{training_step}/shards/{rank}",
        responses={413: {"description": "分片超过 RENDEZVOUS_MAX_SHARD_BYTES"}},
    )
    async def upload_shard(
        round_id: int,
        training_step: int,
        rank: int,
        request: Request,
        lease_id: str = Query(..., min_length=1, description="报到时签发的租约 ID"),
    ):
        if round_id < 1 or training_step < 0 or rank < 0:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "bad_request",
                    "message": "round_id>=1、training_step>=0、rank>=0",
                },
            )

        declared = request.headers.get("content-length")
        limit = settings.max_shard_bytes
        if limit and declared is not None and int(declared) > limit:
            raise ShardTooLarge(
                f"分片体积 {declared} 字节超过上限 {limit} 字节"
                "（RENDEZVOUS_MAX_SHARD_BYTES，0 表示不限）"
            )

        session = await store.begin_shard_upload(lease_id, round_id, training_step, rank)
        received = 0
        try:
            with session.tmp_path.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    received += len(chunk)
                    if limit and received > limit:
                        raise ShardTooLarge(
                            f"分片体积超过上限 {limit} 字节"
                            "（RENDEZVOUS_MAX_SHARD_BYTES，0 表示不限）"
                        )
                    await _write_in_thread(fh, chunk)
        except Exception:
            # 客户端断连、超限、磁盘错误：摘除会话并清理临时文件，已落盘分片不受影响
            await store.abort_shard_upload(lease_id, round_id, training_step, rank)
            raise

        return await store.complete_shard_upload(
            lease_id, round_id, training_step, rank
        )

    @app.post("/checkpoints/publish")
    async def publish_checkpoint(body: PublishCheckpointRequest):
        return await store.publish_checkpoint(
            body.lease_id, body.round_id, body.training_step
        )

    # ---------------------------------------------------------------- #
    # 检查点：恢复端查询与下载（无需租约）
    # ---------------------------------------------------------------- #
    @app.get("/checkpoints/latest")
    async def latest_checkpoint():
        return store.latest_checkpoint()

    @app.get("/checkpoints")
    async def list_checkpoints():
        return store.list_checkpoints()

    @app.get("/checkpoints/{checkpoint_id}")
    async def get_checkpoint(checkpoint_id: int):
        return store.get_checkpoint(checkpoint_id)

    @app.get("/checkpoints/{checkpoint_id}/shards/{rank}")
    async def download_shard(checkpoint_id: int, rank: int):
        path = store.shard_file_path(checkpoint_id, rank)
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename=path.name,
            headers={
                "X-Checkpoint-Id": str(checkpoint_id),
                "X-Rank": str(rank),
            },
        )

    @app.get("/status")
    async def status():
        return store.snapshot()

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app


async def _write_in_thread(fh, chunk: bytes) -> None:
    """把阻塞写盘放到线程池，确保写盘期间事件循环仍处理报到/续租/读取。"""
    await asyncio.to_thread(fh.write, chunk)


app = create_app()
