"""会合服务的核心状态机。

设计约定（对应需求）：

* 每个进程用 ``instance_id`` 报到，服务签发带唯一 ``lease_id`` 的租约；
  在线期间重复报到沿用原租约（lease_id、expires_at 均不变）。
* 续租必须携带 lease_id；租约过期后记录已被清除，迟到的续租只能得到
  ``LeaseExpired``（HTTP 410），无法恢复，只能重新报到。
* 实例三态：
    standby      —— 候补池中的有效实例；
    member       —— 当前轮次的正式组员；
    pending_exit —— 所在轮次已失效，被要求退出旧组，退出（leave）后才能
                    重新申请进入下一轮。
* 候补池凑齐 world_size 才开一轮，按 instance_id 字典序分配 rank，
  轮次号（round_id）单调递增，成员名单在该轮内固定。
* 等组请求长轮询挂起；组存活期间新到的进程只在候补池等待。
* 任一组员租约到期，当前轮立即失效：存活组员转为 pending_exit，
  其挂起的等组请求收到 reset 通知；候补请求保留并参与下一轮。
* 旧轮的迟到分组请求（引用的 last_round_id 已不是当前轮）一律拒绝，
  不计入新轮。

检查点约定：

* 当前轮组员凭轮次号 + 有效租约，按训练步上传二进制分片；不同训练步的
  暂存目录相互隔离，分片可以交错到达。
* 分片先写唯一临时文件，完成时原子改名为 ``rank-N``；已落盘的
  ``(round_id, training_step, rank)`` 不能被重传覆盖（409）。
* 阻塞磁盘 I/O 一律在状态锁外执行（``asyncio.to_thread``），写盘期间
  报到、续租与已发布检查点读取照常处理。
* 发布要求同轮同步全部分片落盘，且发布前后均确认轮次活跃、全组租约有效；
  复核失败则回滚，不产生编号、不影响已发布检查点。
* 只有更高训练步才更新最新检查点指针；所有已发布检查点不可变、持续可下载。
* 轮次失效作废该轮在途写盘会话并清理暂存；重启只恢复已发布检查点。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .checkpoint_fs import CheckpointFS, CheckpointMeta
from .config import Settings

logger = logging.getLogger("rendezvous.store")


# --------------------------------------------------------------------------- #
# 错误类型：每种对应一个 HTTP 状态码，见 main.py 的异常处理器
# --------------------------------------------------------------------------- #
class RendezvousError(Exception):
    status_code = 400
    code = "bad_request"


class InvalidLease(RendezvousError):
    status_code = 410
    code = "invalid_lease"


class LeaseExpired(RendezvousError):
    status_code = 410
    code = "lease_expired"


class InvalidState(RendezvousError):
    status_code = 409
    code = "invalid_state"


class StaleRound(RendezvousError):
    status_code = 409
    code = "stale_round"


class WaitTimeout(RendezvousError):
    status_code = 408
    code = "wait_timeout"


class ShardTooLarge(RendezvousError):
    status_code = 413
    code = "shard_too_large"


class ShardAlreadyExists(RendezvousError):
    status_code = 409
    code = "shard_already_exists"


class StagingIncomplete(RendezvousError):
    status_code = 409
    code = "staging_incomplete"


class PublishingInProgress(RendezvousError):
    status_code = 409
    code = "publishing_in_progress"


class CheckpointNotFound(RendezvousError):
    status_code = 404
    code = "checkpoint_not_found"


# --------------------------------------------------------------------------- #
# 内部数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Instance:
    instance_id: str
    address: str
    lease_id: str
    expires_at: float
    state: str = "standby"  # standby | member | pending_exit
    #: 作为组员时所属的轮次号
    member_of: Optional[int] = None
    #: 最近一次所知的轮次号（含已失效的旧轮），用于等组请求的 fencing
    last_round_id: Optional[int] = None


@dataclass
class Round:
    round_id: int
    members: list[Instance]
    created_at: float

    def payload(self) -> dict:
        members = [
            {
                "instance_id": m.instance_id,
                "address": m.address,
                "rank": i,
            }
            for i, m in enumerate(self.members)
        ]
        return {
            "round_id": self.round_id,
            "rank_by_instance": {m.instance_id: i for i, m in enumerate(self.members)},
            "members": members,
            "world_size": len(self.members),
        }


@dataclass
class _Waiter:
    """一个挂起的等组请求。"""

    lease_id: str
    last_round_id: Optional[int]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future = field(init=False)

    def __post_init__(self) -> None:
        self.future = self.loop.create_future()


@dataclass
class _UploadSession:
    """一次分片写盘会话：写盘发生在状态锁外，期间报到/续租/读取照常。"""

    lease_id: str
    round_id: int
    training_step: int
    rank: int
    tmp_path: Path


class RendezvousStore:
    def __init__(
        self,
        settings: Settings,
        *,
        time_func: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._time = time_func
        self._lock = asyncio.Lock()
        self._instances: dict[str, Instance] = {}
        self._lease_index: dict[str, str] = {}
        self._waiters: dict[str, _Waiter] = {}
        self.active_round: Optional[Round] = None
        self.next_round_id = 1
        self._reaper_task: Optional[asyncio.Task] = None
        self._reaper_stop = asyncio.Event()
        #: 等待在锁外清理的磁盘路径（轮次失效时收集，避免在工作线程里触碰事件循环）
        self._pending_fs_cleanup: list[Path] = []

        # -- 检查点状态 --
        self.fs = CheckpointFS(settings.data_dir)
        #: 已发布检查点索引：checkpoint_id -> 元数据
        self._checkpoints: dict[int, CheckpointMeta] = {}
        #: 当前最新检查点（仅被更高训练步更新）
        self._latest: Optional[CheckpointMeta] = None
        self.next_checkpoint_id = 1
        #: 写盘中的分片会话，键为 (round_id, training_step, rank)
        self._uploads: dict[tuple[int, int, int], _UploadSession] = {}
        #: 各轮已提交/已发布的分片键，保证落盘分片不会被重传覆盖
        self._committed: dict[int, set[tuple[int, int]]] = {}
        #: 正在发布的 (round_id, training_step)，发布期间拒绝重入
        self._publishing: set[tuple[int, int]] = set()

    # ------------------------------------------------------------------ #
    # 后台租约回收
    # ------------------------------------------------------------------ #
    async def start_reaper(self) -> None:
        if self._reaper_task is None:
            self._reaper_stop.clear()
            self._reaper_task = asyncio.create_task(self._reap_loop())

    async def stop_reaper(self) -> None:
        if self._reaper_task is not None:
            self._reaper_stop.set()
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None

    async def _reap_loop(self) -> None:
        try:
            while not self._reaper_stop.is_set():
                await asyncio.wait_for(
                    self._reaper_stop.wait(), timeout=self.settings.reap_interval
                )
        except asyncio.TimeoutError:
            pass
        while not self._reaper_stop.is_set():
            try:
                await self.reap_once()
            except Exception:  # pragma: no cover - 防御性日志
                logger.exception("租约回收出错")
            try:
                await asyncio.wait_for(
                    self._reaper_stop.wait(), timeout=self.settings.reap_interval
                )
            except asyncio.TimeoutError:
                continue
            break

    async def reap_once(self) -> list[str]:
        """扫描并清除所有过期租约；若涉及当前组员则先使整轮失效。"""
        async with self._lock:
            now = self._time()
            expired = [inst for inst in self._instances.values() if inst.expires_at <= now]
            if not expired:
                return []

            # 组员过期：当前轮立即失效（一次失效覆盖所有同时过期的组员）
            if (
                self.active_round is not None
                and any(inst.member_of == self.active_round.round_id for inst in expired)
            ):
                self._invalidate_round_locked("member_lease_expired")

            expired_ids: list[str] = []
            for inst in list(expired):
                # _invalidate_round_locked 不会删除实例记录，这里统一清除
                if inst.instance_id in self._instances:
                    expired_ids.append(inst.instance_id)
                    self._purge_instance_locked(inst)
                    waiter = self._waiters.pop(inst.lease_id, None)
                    if waiter is not None:
                        self._fail_waiter(waiter, LeaseExpired("租约已过期，等组请求终止"))
            logger.info("回收过期租约: %s", expired_ids)
        if expired_ids:
            await self._flush_fs_cleanup()
        return expired_ids

    def _drain_fs_cleanup_locked(self) -> list[Path]:
        """取出待清理路径（调用方须持有 _lock）。"""
        paths, self._pending_fs_cleanup = self._pending_fs_cleanup, []
        return paths

    async def _flush_fs_cleanup(self) -> None:
        """在锁外执行轮次失效累积的磁盘清理；失败仅记录日志。"""
        async with self._lock:
            paths = self._drain_fs_cleanup_locked()
        for path in paths:
            try:
                await asyncio.to_thread(self.fs.remove_path, path)
            except OSError:  # pragma: no cover - 防御性日志
                logger.warning("清理暂存路径失败: %s", path)

    # ------------------------------------------------------------------ #
    # 内部辅助（调用方须持有 _lock）
    # ------------------------------------------------------------------ #
    def _lease_payload(self, inst: Instance) -> dict:
        return {
            "instance_id": inst.instance_id,
            "address": inst.address,
            "lease_id": inst.lease_id,
            "lease_ttl": self.settings.lease_ttl,
            "expires_in": max(0.0, inst.expires_at - self._time()),
            "state": inst.state,
            "member_of": inst.member_of,
            "last_round_id": inst.last_round_id,
            "must_exit": inst.state == "pending_exit",
        }

    def _resolve_waiter(self, waiter: _Waiter, result: dict) -> None:
        if not waiter.future.done():
            waiter.future.set_result(result)

    def _fail_waiter(self, waiter: _Waiter, exc: Exception) -> None:
        if not waiter.future.done():
            waiter.future.set_exception(exc)

    def _purge_instance_locked(self, inst: Instance) -> None:
        self._instances.pop(inst.instance_id, None)
        self._lease_index.pop(inst.lease_id, None)

    async def _resolve_lease(self, lease_id: str) -> Instance:
        """校验 lease_id 并确认租约仍有效，否则抛 410。"""
        instance_id = self._lease_index.get(lease_id)
        if instance_id is None:
            raise InvalidLease("lease_id 不存在：可能已过期被清除，请重新报到")
        inst = self._instances[instance_id]
        if inst.expires_at <= self._time():
            # 正常由 reaper 清除；此处兜底处理临界过期
            self._purge_instance_locked(inst)
            waiter = self._waiters.pop(lease_id, None)
            if waiter is not None:
                self._fail_waiter(waiter, LeaseExpired("租约已过期，等组请求终止"))
            raise LeaseExpired("租约已过期，请重新报到")
        return inst

    def _maybe_form_round_locked(self) -> Optional[Round]:
        """候补池有效实例凑齐 world_size 时开新轮。"""
        if self.active_round is not None:
            return None
        candidates = sorted(
            (inst for inst in self._instances.values() if inst.state == "standby"),
            key=lambda inst: inst.instance_id,
        )
        if len(candidates) < self.settings.world_size:
            return None

        chosen = candidates[: self.settings.world_size]
        round_id = self.next_round_id
        self.next_round_id += 1
        round_ = Round(round_id=round_id, members=chosen, created_at=self._time())
        for rank, inst in enumerate(chosen):
            inst.state = "member"
            inst.member_of = round_id
            inst.last_round_id = round_id
        self.active_round = round_
        logger.info(
            "新轮次 %d 组成: %s",
            round_id,
            [m.instance_id for m in chosen],
        )

        # 唤醒入选成员挂起的等组请求；未入选的候补继续挂起
        for inst in chosen:
            waiter = self._waiters.pop(inst.lease_id, None)
            if waiter is not None:
                self._resolve_waiter(
                    waiter,
                    {"event": "joined", "group": round_.payload()},
                )
        return round_

    def _invalidate_round_locked(self, reason: str) -> None:
        """当前轮失效：组员转 pending_exit，其挂起请求收到 reset。"""
        round_ = self.active_round
        if round_ is None:
            return
        self.active_round = None
        logger.warning("轮次 %d 失效（原因: %s）", round_.round_id, reason)

        # 该轮所有在途分片写盘会话作废：摘除会话并安排后台清理暂存文件。
        # 已发布检查点位于独立目录，不受轮次失效影响。
        dead_sessions = [
            session
            for key, session in list(self._uploads.items())
            if key[0] == round_.round_id
        ]
        for session in dead_sessions:
            self._uploads.pop((session.round_id, session.training_step, session.rank), None)
        dead_steps = {(s.round_id, s.training_step) for s in dead_sessions}
        for step, _rank in self._committed.pop(round_.round_id, set()):
            dead_steps.add((round_.round_id, step))
        for session in dead_sessions:
            self._pending_fs_cleanup.append(session.tmp_path)
        for rid, step in dead_steps:
            self._pending_fs_cleanup.append(self.fs.staging_dir(rid, step))

        for inst in round_.members:
            # 过期记录可能已被 reap 流程摘除，需判存在
            if inst.instance_id not in self._instances:
                continue
            inst.state = "pending_exit"
            inst.member_of = None
            inst.last_round_id = round_.round_id
            waiter = self._waiters.pop(inst.lease_id, None)
            if waiter is not None:
                self._resolve_waiter(
                    waiter,
                    {
                        "event": "reset",
                        "round_id": round_.round_id,
                        "reason": reason,
                        "message": "旧轮次已失效，请退出旧组后调用 leave 再重新申请",
                    },
                )

    # ------------------------------------------------------------------ #
    # 对外操作
    # ------------------------------------------------------------------ #
    async def checkin(self, instance_id: str, address: str) -> dict:
        """进程报到。租约有效时重复报到原样返回（沿用原租约，不续租）。"""
        async with self._lock:
            existing = self._instances.get(instance_id)
            if existing is not None and existing.expires_at > self._time():
                # 在线重复报到：沿用原租约
                return {"event": "renewed_existing", **self._lease_payload(existing)}

            if existing is not None:
                # 记录残留但已过期（理论上 reaper 已清），先彻底摘除
                stale_waiter = self._waiters.pop(existing.lease_id, None)
                self._purge_instance_locked(existing)
                if stale_waiter is not None:
                    self._fail_waiter(stale_waiter, LeaseExpired("租约已过期，等组请求终止"))

            lease_id = uuid.uuid4().hex
            inst = Instance(
                instance_id=instance_id,
                address=address,
                lease_id=lease_id,
                expires_at=self._time() + self.settings.lease_ttl,
            )
            self._instances[instance_id] = inst
            self._lease_index[lease_id] = instance_id
            logger.info("实例报到: %s @ %s lease=%s", instance_id, address, lease_id)

            formed = self._maybe_form_round_locked()
            return {
                "event": "registered",
                **self._lease_payload(inst),
                "group": formed.payload() if formed is not None and inst in formed.members else None,
            }

    async def renew(self, lease_id: str) -> dict:
        """续租。迟到的续租（租约已过期）返回 410，不能恢复旧租约。"""
        async with self._lock:
            inst = await self._resolve_lease(lease_id)
            inst.expires_at = self._time() + self.settings.lease_ttl
            payload = self._lease_payload(inst)
            if inst.state == "pending_exit":
                payload["event"] = "reset"
                payload["message"] = "旧轮次已失效，请退出旧组后调用 leave 再重新申请"
            else:
                payload["event"] = "renewed"
            if self.active_round is not None and inst.member_of == self.active_round.round_id:
                payload["group"] = self.active_round.payload()
            return payload

    async def leave(self, lease_id: str) -> dict:
        """退出旧组。只有 pending_exit 的组员需要/允许调用。"""
        async with self._lock:
            inst = await self._resolve_lease(lease_id)
            if inst.state == "member":
                raise InvalidState("当前仍是有效轮次的组员，不能自行退出（等租约失效或轮次结束）")
            if inst.state == "standby":
                raise InvalidState("当前不属于任何轮次，无需退出")
            # pending_exit -> 回到候补池，重新参与新一轮分组
            inst.state = "standby"
            inst.member_of = None
            formed = self._maybe_form_round_locked()
            return {
                "event": "left",
                **self._lease_payload(inst),
                "group": formed.payload()
                if formed is not None and inst in formed.members
                else None,
            }

    async def wait_for_group(
        self,
        lease_id: str,
        last_round_id: Optional[int],
        timeout: float,
    ) -> dict:
        """等组长轮询。

        立即返回的情形：已是当前轮组员 / 候补池刚好凑齐开新轮。
        挂起的情形：组存活时的新到进程（候补）、人数不足时。
        拒绝的情形：引用了已失效旧轮的迟到请求、pending_exit 未退出、
        已有一个挂起请求。
        """
        loop = asyncio.get_running_loop()
        async with self._lock:
            inst = await self._resolve_lease(lease_id)

            if inst.state == "pending_exit":
                raise InvalidState("旧轮次已失效，请先调用 leave 退出旧组后再申请")
            if lease_id in self._waiters:
                raise InvalidState("该租约已有一个挂起的等组请求")
            if last_round_id is not None and last_round_id >= self.next_round_id:
                raise StaleRound(f"未知的轮次号 {last_round_id}")
            if (
                self.active_round is not None
                and last_round_id is not None
                and last_round_id != self.active_round.round_id
            ):
                # 旧轮的迟到分组请求：拒绝，不计入新轮
                raise StaleRound(
                    f"轮次 {last_round_id} 已失效，当前轮次为 "
                    f"{self.active_round.round_id}，请 leave 后重新申请"
                )

            # 已是当前轮组员：直接回当前组信息
            if (
                self.active_round is not None
                and inst.member_of == self.active_round.round_id
            ):
                return {"event": "joined", "group": self.active_round.payload()}

            # 尝试即时成组
            formed = self._maybe_form_round_locked()
            if formed is not None and inst in formed.members:
                return {"event": "joined", "group": formed.payload()}

            waiter = _Waiter(
                lease_id=lease_id,
                last_round_id=last_round_id,
                loop=loop,
            )
            self._waiters[lease_id] = waiter
            future = waiter.future

        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            async with self._lock:
                # 成组与超时可能竞态：若已被 resolve 则直接取结果
                if lease_id not in self._waiters and future.done():
                    return future.result()
            raise WaitTimeout(f"等待 {timeout}s 后仍未组成新轮次")
        finally:
            # 客户端断连（CancelledError）或超时后，确保挂起记录被清理
            async with self._lock:
                self._waiters.pop(lease_id, None)

    # ------------------------------------------------------------------ #
    # 检查点：分片上传、发布、查询、恢复
    # ------------------------------------------------------------------ #
    async def recover_published(self) -> None:
        """启动期恢复：建目录、清空未发布暂存区，只加载已发布检查点。"""
        self.fs.ensure_dirs()
        self.fs.purge_staging()
        metas = await asyncio.to_thread(self.fs.scan_published)
        self._checkpoints = {meta.checkpoint_id: meta for meta in metas}
        if metas:
            self.next_checkpoint_id = max(m.checkpoint_id for m in metas) + 1
            self._latest = max(metas, key=lambda m: m.training_step)
            logger.info(
                "恢复 %d 个已发布检查点，最新 checkpoint_id=%d step=%d",
                len(metas),
                self._latest.checkpoint_id,
                self._latest.training_step,
            )
        else:
            self._latest = None

    def _authorize_round_member_locked(
        self, lease_id: str, round_id: int
    ) -> tuple[Instance, Round]:
        """校验：租约有效 -> 轮次存在且仍活跃 -> 持租约者是该轮组员。"""
        inst = self._resolve_lease_sync(lease_id)
        round_ = self.active_round
        if round_ is None or round_.round_id != round_id:
            raise StaleRound(f"轮次 {round_id} 不存在或已失效，不能写入该轮检查点")
        if inst.member_of != round_.round_id or inst not in round_.members:
            raise InvalidState("当前租约不属于该轮次的组员，不能上传该轮分片")
        return inst, round_

    def _resolve_lease_sync(self, lease_id: str) -> Instance:
        """:meth:`_resolve_lease` 的同步版（调用方已持有锁，内部无 await 点）。"""
        instance_id = self._lease_index.get(lease_id)
        if instance_id is None:
            raise InvalidLease("lease_id 不存在：可能已过期被清除，请重新报到")
        inst = self._instances[instance_id]
        if inst.expires_at <= self._time():
            self._purge_instance_locked(inst)
            waiter = self._waiters.pop(lease_id, None)
            if waiter is not None:
                self._fail_waiter(waiter, LeaseExpired("租约已过期，等组请求终止"))
            raise LeaseExpired("租约已过期，请重新报到")
        return inst

    async def begin_shard_upload(
        self, lease_id: str, round_id: int, training_step: int, rank: int
    ) -> _UploadSession:
        """登记一次分片写盘会话并创建临时文件；实际写盘在锁外进行。"""
        if training_step < 0:
            raise RendezvousError("training_step 必须 >= 0")
        async with self._lock:
            inst, round_ = self._authorize_round_member_locked(lease_id, round_id)
            my_rank = round_.members.index(inst)
            if rank != my_rank:
                raise InvalidState(
                    f"rank {rank} 不属于该租约：本组员在轮次 {round_id} 中的 rank 是 {my_rank}"
                )
            key = (round_id, training_step, rank)
            if (training_step, rank) in self._committed.get(round_id, set()):
                # 已落盘（含已发布）的分片不可被重传覆盖
                raise ShardAlreadyExists(
                    f"轮次 {round_id} 训练步 {training_step} 的 rank {rank} 分片已落盘，"
                    "重传不会覆盖已有分片"
                )
            if key in self._uploads:
                raise ShardAlreadyExists("该分片正在写盘中，不能并发重传")
            tmp_path = await asyncio.to_thread(
                self.fs.open_temp_shard, round_id, training_step
            )
            session = _UploadSession(
                lease_id=lease_id,
                round_id=round_id,
                training_step=training_step,
                rank=rank,
                tmp_path=tmp_path,
            )
            self._uploads[key] = session
            logger.info(
                "开始上传分片: round=%d step=%d rank=%d lease=%s",
                round_id,
                training_step,
                rank,
                lease_id[:8],
            )
            return session

    async def complete_shard_upload(
        self, lease_id: str, round_id: int, training_step: int, rank: int
    ) -> dict:
        """写盘结束：校验会话后把临时文件原子改名为 rank-N。"""
        key = (round_id, training_step, rank)
        async with self._lock:
            session = self._uploads.get(key)
            if session is None:
                # 已被 abort/轮次失效清理：幂等返回，不再落盘
                raise InvalidState("写盘会话已失效（可能轮次已重组），分片未被接收")
            if session.lease_id != lease_id:
                raise InvalidLease("租约与写盘会话不匹配")
            # 完成时再次确认租约、轮次与组员身份仍有效
            inst, round_ = self._authorize_round_member_locked(lease_id, round_id)
            if round_.members.index(inst) != rank:  # pragma: no cover - 由 begin 保证
                raise InvalidState("rank 与当前组员身份不匹配")
            if (training_step, rank) in self._committed.get(round_id, set()):
                self._uploads.pop(key, None)
                raise ShardAlreadyExists("分片已落盘，重传不会覆盖已有分片")

            final_path = await asyncio.to_thread(
                self.fs.commit_shard, round_id, training_step, rank, session.tmp_path
            )
            self._uploads.pop(key, None)
            self._committed.setdefault(round_id, set()).add((training_step, rank))
            received = self.fs.staged_shards(round_id, training_step)
            logger.info(
                "分片落盘: round=%d step=%d rank=%d -> %s（已收 %d/%d）",
                round_id,
                training_step,
                rank,
                final_path,
                len(received),
                len(round_.members),
            )
            return {
                "event": "shard_received",
                "round_id": round_id,
                "training_step": training_step,
                "rank": rank,
                "received_ranks": received,
                "world_size": len(round_.members),
                "complete": len(received) == len(round_.members),
            }

    async def abort_shard_upload(
        self, lease_id: str, round_id: int, training_step: int, rank: int
    ) -> None:
        """写盘失败/客户端断连：摘除会话并尽力删除临时文件（幂等）。"""
        key = (round_id, training_step, rank)
        async with self._lock:
            session = self._uploads.pop(key, None)
            tmp_path = session.tmp_path if session is not None else None
        if tmp_path is not None:
            await asyncio.to_thread(self.fs.remove_path, tmp_path)

    def _all_member_leases_valid_locked(self, round_: Round) -> bool:
        """发布前确认该轮全组租约仍然有效（成员未过期、未被摘除）。"""
        now = self._time()
        for inst in round_.members:
            current = self._instances.get(inst.instance_id)
            if current is None or current.expires_at <= now:
                return False
        return True

    async def publish_checkpoint(
        self, lease_id: str, round_id: int, training_step: int
    ) -> dict:
        """发布检查点。

        前置条件（任一不满足即拒绝）：
          * 租约有效且持有者是该轮组员；
          * 该轮仍活跃，且发布瞬间全组租约仍有效；
          * 同轮同步的全部分片均已落盘，且没有在途写盘。
        提升为不可变目录后再做一次全组租约复核，复核失败则回滚。
        只有更高训练步才会更新最新检查点。
        """
        async with self._lock:
            inst, round_ = self._authorize_round_member_locked(lease_id, round_id)
            if (round_id, training_step) in self._publishing:
                raise PublishingInProgress("该检查点正在发布中")
            existing = next(
                (
                    meta
                    for meta in self._checkpoints.values()
                    if meta.round_id == round_id and meta.training_step == training_step
                ),
                None,
            )
            if existing is not None:
                raise ShardAlreadyExists("该轮次/训练步的检查点已发布，不能重复发布")
            if not self._all_member_leases_valid_locked(round_):
                raise LeaseExpired("发布前发现有组员租约已失效，不能发布检查点")

            expected_ranks = list(range(len(round_.members)))
            staged = self.fs.staged_shards(round_id, training_step)
            if sorted(staged) != expected_ranks:
                raise StagingIncomplete(
                    f"分片未齐：需要 rank {expected_ranks}，已落盘 {staged}"
                )
            in_flight = [
                rank
                for (rid, step, rank) in self._uploads
                if rid == round_id and step == training_step
            ]
            if in_flight:  # pragma: no cover - 与 staged 互斥，防御性检查
                raise StagingIncomplete(f"仍有 rank {in_flight} 的分片在写盘中")

            checkpoint_id = self.next_checkpoint_id
            self.next_checkpoint_id += 1
            self._publishing.add((round_id, training_step))

        # 磁盘提升在锁外执行：期间报到、续租、已发布检查点读取照常处理
        try:
            meta = await asyncio.to_thread(
                self.fs.promote,
                checkpoint_id=checkpoint_id,
                round_id=round_id,
                training_step=training_step,
                ranks=expected_ranks,
                created_at=time.time(),
            )
        except BaseException:
            async with self._lock:
                self._publishing.discard((round_id, training_step))
                self.next_checkpoint_id -= 1
            raise

        async with self._lock:
            self._publishing.discard((round_id, training_step))
            # 提升完成后复核：轮次仍活跃且全组租约仍有效，否则回滚本次发布
            current_round = self.active_round
            # 并发发布竞态兜底：另一发布可能已提交同一 (轮次, 训练步)
            duplicate = any(
                meta.round_id == round_id and meta.training_step == training_step
                for meta in self._checkpoints.values()
            )
            rollback = (
                duplicate
                or current_round is None
                or current_round.round_id != round_id
                or not self._all_member_leases_valid_locked(current_round)
            )
            rollback_dir = self.fs.checkpoint_dir(checkpoint_id) if rollback else None
            if rollback:
                self.next_checkpoint_id -= 1
                # 轮次失效累积的暂存清理也一并取出，锁外统一处理
                extra_cleanup = self._drain_fs_cleanup_locked()
            else:
                extra_cleanup = []
                self._checkpoints[checkpoint_id] = meta
                updated_latest = (
                    self._latest is None or meta.training_step > self._latest.training_step
                )
                if updated_latest:
                    self._latest = meta
                payload = {
                    "event": "checkpoint_published",
                    "updated_latest": updated_latest,
                    **self._checkpoint_payload(meta),
                }
                # 暂存目录已提升，锁外清理空目录（失败仅日志，不影响发布结果）
                staging_dir = self.fs.staging_dir(round_id, training_step)

        # 所有磁盘操作都在锁外：期间报到、续租、读取照常
        if rollback:
            await asyncio.to_thread(self.fs.remove_path, rollback_dir)
            for path in extra_cleanup:
                await asyncio.to_thread(self.fs.remove_path, path)
            raise LeaseExpired(
                "发布完成时轮次或全组租约已失效，本次发布已回滚，请重组后重试"
            )

        await asyncio.to_thread(self.fs.remove_path, staging_dir)
        logger.info(
            "检查点已发布: id=%d round=%d step=%d ranks=%s 更新最新=%s",
            checkpoint_id,
            round_id,
            training_step,
            meta.ranks,
            payload["updated_latest"],
        )
        return payload

    # ------------------------------------------------------------------ #
    # 检查点读取（不需要租约；写盘与发布在锁外时这些读取照常）
    # ------------------------------------------------------------------ #
    def _checkpoint_payload(self, meta: CheckpointMeta) -> dict:
        return {
            "checkpoint_id": meta.checkpoint_id,
            "round_id": meta.round_id,
            "training_step": meta.training_step,
            "ranks": list(meta.ranks),
            "world_size": meta.world_size,
            "created_at": meta.created_at,
        }

    def list_checkpoints(self) -> dict:
        items = [
            self._checkpoint_payload(self._checkpoints[cid])
            for cid in sorted(self._checkpoints)
        ]
        return {
            "checkpoints": items,
            "latest": self._checkpoint_payload(self._latest) if self._latest else None,
        }

    def latest_checkpoint(self) -> dict:
        if self._latest is None:
            raise CheckpointNotFound("尚无已发布的检查点")
        return self._checkpoint_payload(self._latest)

    def get_checkpoint(self, checkpoint_id: int) -> dict:
        meta = self._checkpoints.get(checkpoint_id)
        if meta is None:
            raise CheckpointNotFound(f"检查点 {checkpoint_id} 不存在或未发布")
        return self._checkpoint_payload(meta)

    def shard_file_path(self, checkpoint_id: int, rank: int) -> Path:
        """解析下载分片的磁盘路径；检查点/rank 缺失返回 404。"""
        meta = self._checkpoints.get(checkpoint_id)
        if meta is None:
            raise CheckpointNotFound(f"检查点 {checkpoint_id} 不存在或未发布")
        if rank not in meta.ranks:
            raise CheckpointNotFound(
                f"检查点 {checkpoint_id} 中没有 rank {rank} 的分片（ranks={meta.ranks}）"
            )
        path = self.fs.shard_path(checkpoint_id, rank)
        if not path.is_file():  # pragma: no cover - 启动扫描已保证
            raise CheckpointNotFound(f"分片文件丢失: {path.name}")
        return path

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        now = self._time()
        return {
            "world_size": self.settings.world_size,
            "lease_ttl": self.settings.lease_ttl,
            "next_round_id": self.next_round_id,
            "active_round": self.active_round.payload() if self.active_round else None,
            "instances": [
                {
                    **self._lease_payload(inst),
                    "expired": inst.expires_at <= now,
                }
                for inst in sorted(self._instances.values(), key=lambda i: i.instance_id)
            ],
            "waiting_lease_ids": list(self._waiters.keys()),
            "checkpoints": {
                "latest": self._checkpoint_payload(self._latest) if self._latest else None,
                "published_ids": sorted(self._checkpoints),
                "active_uploads": [
                    {
                        "round_id": s.round_id,
                        "training_step": s.training_step,
                        "rank": s.rank,
                    }
                    for s in self._uploads.values()
                ],
                "publishing": [
                    {"round_id": rid, "training_step": step}
                    for rid, step in sorted(self._publishing)
                ],
            },
        }
