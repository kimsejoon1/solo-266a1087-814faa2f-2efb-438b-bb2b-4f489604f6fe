"""检查点状态机测试：分片上传、去重、发布条件、最新指针与重启恢复。"""

from __future__ import annotations

import asyncio

import pytest

from app.config import Settings
from app.store import (
    CheckpointNotFound,
    InvalidLease,
    InvalidState,
    LeaseExpired,
    RendezvousStore,
    ShardAlreadyExists,
    StaleRound,
    StagingIncomplete,
)


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #
async def form_round(store: RendezvousStore, n: int = 2) -> list[dict]:
    """让 n 个实例报到并凑成一轮，返回各自的报到响应。"""
    out = []
    for i in range(n):
        out.append(await store.checkin(f"w{i}", f"10.0.0.{i}:7000"))
    assert store.active_round is not None
    return out


async def write_shard(
    store: RendezvousStore, lease_id: str, round_id: int, step: int, rank: int, data: bytes
) -> dict:
    """同步走完整上传流程：begin -> 写临时文件 -> complete。"""
    session = await store.begin_shard_upload(lease_id, round_id, step, rank)
    with session.tmp_path.open("wb") as fh:
        fh.write(data)
    return await store.complete_shard_upload(lease_id, round_id, step, rank)


def read_shard(store: RendezvousStore, checkpoint_id: int, rank: int) -> bytes:
    return store.shard_file_path(checkpoint_id, rank).read_bytes()


# --------------------------------------------------------------------------- #
# 上传授权
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_only_current_round_member_can_upload(make_store):
    store = make_store()
    lease = (await form_round(store))[0]

    # 轮次号不存在 / 已失效
    with pytest.raises(StaleRound):
        await store.begin_shard_upload(lease["lease_id"], 99, 0, 0)

    # 无效租约
    with pytest.raises(InvalidLease):
        await store.begin_shard_upload("nope", 1, 0, 0)

    # rank 必须与组员身份一致
    with pytest.raises(InvalidState):
        await store.begin_shard_upload(lease["lease_id"], 1, 0, rank=1)


@pytest.mark.asyncio
async def test_standby_instance_cannot_upload(make_store):
    store = make_store()
    await form_round(store)  # 轮次 1 满员
    extra = await store.checkin("extra", "e:1")  # 候补
    assert extra["state"] == "standby"
    with pytest.raises(InvalidState):
        await store.begin_shard_upload(extra["lease_id"], 1, 0, 0)


@pytest.mark.asyncio
async def test_expired_lease_upload_rejected(make_store, clock):
    store = make_store(lease_ttl=30)
    lease = (await form_round(store))[0]
    clock.advance(31)
    await store.reap_once()
    with pytest.raises((LeaseExpired, InvalidLease)):
        await store.begin_shard_upload(lease["lease_id"], 1, 0, 0)


# --------------------------------------------------------------------------- #
# 分片落盘与不可覆盖
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_interleaved_steps_land_independently(make_store):
    store = make_store()
    leases = await form_round(store)
    l0, l1 = leases[0]["lease_id"], leases[1]["lease_id"]

    r0s5 = await write_shard(store, l0, 1, 5, 0, b"r0-step5")
    assert r0s5["complete"] is False
    assert r0s5["received_ranks"] == [0]

    # 另一步的分片交错到达，互不影响
    r1s10 = await write_shard(store, l1, 1, 10, 1, b"r1-step10")
    assert r1s10["received_ranks"] == [1]
    r0s10 = await write_shard(store, l0, 1, 10, 0, b"r0-step10")
    assert r0s10["complete"] is True  # step 10 凑齐
    assert r0s10["received_ranks"] == [0, 1]

    # 回到 step 5，已收集合不受其他步影响
    r1s5 = await write_shard(store, l1, 1, 5, 1, b"r1-step5")
    assert r1s5["complete"] is True
    assert store.fs.staged_shards(1, 5) == [0, 1]
    assert store.fs.staged_shards(1, 10) == [0, 1]


@pytest.mark.asyncio
async def test_committed_shard_cannot_be_overwritten(make_store):
    store = make_store()
    l0 = (await form_round(store))[0]["lease_id"]
    await write_shard(store, l0, 1, 3, 0, b"original")

    # 重传（无在途会话）直接被拒，磁盘内容保持原样
    with pytest.raises(ShardAlreadyExists):
        await store.begin_shard_upload(l0, 1, 3, 0)
    staged = store.fs.staging_dir(1, 3) / "rank-0"
    assert staged.read_bytes() == b"original"


@pytest.mark.asyncio
async def test_concurrent_upload_same_shard_conflicts(make_store):
    store = make_store()
    l0 = (await form_round(store))[0]["lease_id"]
    s1 = await store.begin_shard_upload(l0, 1, 3, 0)
    # 同键的第二个写盘会话不允许并发登记
    with pytest.raises(ShardAlreadyExists):
        await store.begin_shard_upload(l0, 1, 3, 0)

    # 第一个 abort 后可以重新上传
    await store.abort_shard_upload(l0, 1, 3, 0)
    assert not s1.tmp_path.exists()
    s2 = await store.begin_shard_upload(l0, 1, 3, 0)
    with s2.tmp_path.open("wb") as fh:
        fh.write(b"after-abort")
    res = await store.complete_shard_upload(l0, 1, 3, 0)
    assert res["rank"] == 0


@pytest.mark.asyncio
async def test_abort_is_idempotent_and_keeps_other_shards(make_store):
    store = make_store()
    leases = await form_round(store)
    l0, l1 = leases[0]["lease_id"], leases[1]["lease_id"]
    await write_shard(store, l0, 1, 7, 0, b"keep")
    session = await store.begin_shard_upload(l1, 1, 7, 1)
    await store.abort_shard_upload(l1, 1, 7, 1)
    await store.abort_shard_upload(l1, 1, 7, 1)  # 重复 abort 不报错
    assert not session.tmp_path.exists()
    # 已落盘的 rank-0 不受影响
    assert (store.fs.staging_dir(1, 7) / "rank-0").read_bytes() == b"keep"
    assert (1, 7, 1) not in store._uploads


# --------------------------------------------------------------------------- #
# 发布条件
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_publish_requires_all_shards(make_store):
    store = make_store()
    l0 = (await form_round(store))[0]["lease_id"]
    await write_shard(store, l0, 1, 2, 0, b"only-rank0")
    with pytest.raises(StagingIncomplete) as exc:
        await store.publish_checkpoint(l0, 1, 2)
    assert "rank" in str(exc.value)
    # 未发布 -> 最新检查点不存在
    with pytest.raises(CheckpointNotFound):
        store.latest_checkpoint()


@pytest.mark.asyncio
async def test_publish_in_progress_rejects_reentry(make_store, monkeypatch):
    store = make_store()
    leases = await form_round(store)
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 4, rank, f"d{rank}".encode())

    real_promote = store.fs.promote
    entered = asyncio.Event()

    def slow_promote(**kwargs):
        entered.set()
        import time as _time

        _time.sleep(0.05)
        return real_promote(**kwargs)

    monkeypatch.setattr(store.fs, "promote", slow_promote)
    task = asyncio.create_task(store.publish_checkpoint(leases[0]["lease_id"], 1, 4))
    await entered.wait()
    with pytest.raises(Exception) as exc:  # 409 publishing_in_progress
        await store.publish_checkpoint(leases[1]["lease_id"], 1, 4)
    assert exc.value.code == "publishing_in_progress"
    result = await task
    assert result["event"] == "checkpoint_published"
    assert result["checkpoint_id"] == 1


@pytest.mark.asyncio
async def test_concurrent_publish_same_step_only_one_succeeds(make_store, monkeypatch):
    import threading

    store = make_store()
    leases = await form_round(store)
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 6, rank, f"d{rank}".encode())

    real_promote = store.fs.promote
    inside = threading.Event()
    release = threading.Event()

    def gated_promote(**kwargs):
        # fs.promote 经 asyncio.to_thread 在线程中执行，门控必须用线程原语
        inside.set()
        release.wait(timeout=5)
        return real_promote(**kwargs)

    monkeypatch.setattr(store.fs, "promote", gated_promote)

    t1 = asyncio.create_task(store.publish_checkpoint(leases[0]["lease_id"], 1, 6))
    # 等第一个发布进入锁外提升
    for _ in range(100):
        if inside.is_set():
            break
        await asyncio.sleep(0.01)
    # 第一个发布在锁外提升时，第二个发布进入前置检查（应被 publishing 集合挡住）
    t2 = asyncio.create_task(store.publish_checkpoint(leases[1]["lease_id"], 1, 6))
    for _ in range(100):
        if t2.done():
            break
        await asyncio.sleep(0.01)
    assert t2.done() and t2.exception() is not None
    assert t2.exception().code == "publishing_in_progress"

    release.set()
    result = await t1
    assert result["checkpoint_id"] == 1
    assert sorted(store._checkpoints) == [1]
    # 再次发布同一 (轮次, 训练步) 被重复发布检查挡住
    with pytest.raises(ShardAlreadyExists):
        await store.publish_checkpoint(leases[0]["lease_id"], 1, 6)


@pytest.mark.asyncio
async def test_publish_requires_all_member_leases_valid(make_store, clock):
    store = make_store(lease_ttl=30)
    leases = await form_round(store)
    l0 = leases[0]["lease_id"]
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 5, rank, f"d{rank}".encode())

    # 不续租，推进时钟使两个租约都过期
    clock.advance(31)
    with pytest.raises(LeaseExpired):
        await store.publish_checkpoint(l0, 1, 5)
    # 发布被拒，没有任何已发布检查点
    with pytest.raises(CheckpointNotFound):
        store.latest_checkpoint()
    assert not store.fs.checkpoint_dir(1).exists()
    # 暂存分片仍在（写盘失败/发布失败不删除已落盘分片）
    assert store.fs.staged_shards(1, 5) == [0, 1]


@pytest.mark.asyncio
async def test_publish_rolls_back_when_round_invalidates_during_promote(
    make_store, monkeypatch
):
    store = make_store()
    leases = await form_round(store)
    l0 = leases[0]["lease_id"]
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 5, rank, f"d{rank}".encode())

    real_promote = store.fs.promote

    def promote_then_invalidate(**kwargs):
        meta = real_promote(**kwargs)
        # 模拟磁盘提升期间某组员租约过期导致整轮失效
        store._invalidate_round_locked("member_lease_expired")
        return meta

    monkeypatch.setattr(store.fs, "promote", promote_then_invalidate)
    with pytest.raises(LeaseExpired):
        await store.publish_checkpoint(l0, 1, 5)
    assert store._checkpoints == {}
    assert not store.fs.checkpoint_dir(1).exists()
    # id 不被消耗，下一次成功发布仍拿到 id=1
    assert store.next_checkpoint_id == 1


# --------------------------------------------------------------------------- #
# 发布成功：不可变、可下载、最新指针只认更高训练步
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_publish_success_creates_immutable_downloadable_checkpoint(make_store):
    store = make_store()
    leases = await form_round(store)
    for rank, lease in enumerate(leases):
        await write_shard(
            store, lease["lease_id"], 1, 8, rank, f"shard-rank{rank}".encode()
        )
    result = await store.publish_checkpoint(leases[0]["lease_id"], 1, 8)
    cid = result["checkpoint_id"]
    assert result["updated_latest"] is True
    assert result["ranks"] == [0, 1]
    assert result["training_step"] == 8

    # 已发布的分片不能再重传
    with pytest.raises(ShardAlreadyExists):
        await store.begin_shard_upload(leases[0]["lease_id"], 1, 8, 0)
    # 同轮同步不能重复发布
    with pytest.raises(ShardAlreadyExists):
        await store.publish_checkpoint(leases[0]["lease_id"], 1, 8)

    # 恢复端凭编号 + rank 下载，字节一致
    assert read_shard(store, cid, 0) == b"shard-rank0"
    assert read_shard(store, cid, 1) == b"shard-rank1"
    meta = store.get_checkpoint(cid)
    assert meta["round_id"] == 1 and meta["training_step"] == 8
    # rank 越界 404
    with pytest.raises(CheckpointNotFound):
        store.shard_file_path(cid, 9)
    with pytest.raises(CheckpointNotFound):
        store.shard_file_path(999, 0)


@pytest.mark.asyncio
async def test_equal_step_rejected_and_higher_step_updates(make_store):
    store = make_store()
    leases = await form_round(store)

    async def publish(step: int) -> dict:
        for rank, lease in enumerate(leases):
            await write_shard(store, lease["lease_id"], 1, step, rank, bytes([step, rank]))
        return await store.publish_checkpoint(leases[0]["lease_id"], 1, step)

    await publish(10)
    with pytest.raises(ShardAlreadyExists):
        await publish(10)  # 同轮同步重复发布
    low = await publish(7)
    assert low["updated_latest"] is False
    assert store.latest_checkpoint()["training_step"] == 10
    high = await publish(20)
    assert high["updated_latest"] is True
    assert store.latest_checkpoint()["checkpoint_id"] == high["checkpoint_id"]

    # 先前编号仍可下载
    listing = store.list_checkpoints()
    assert [c["checkpoint_id"] for c in listing["checkpoints"]] == [1, 2, 3]
    assert read_shard(store, 1, 0) == bytes([10, 0])
    assert read_shard(store, 2, 1) == bytes([7, 1])


@pytest.mark.asyncio
async def test_published_checkpoint_survives_round_invalidation(make_store, clock):
    store = make_store(lease_ttl=30)
    leases = await form_round(store)
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 9, rank, b"x" * (rank + 1))
    published = await store.publish_checkpoint(leases[0]["lease_id"], 1, 9)

    clock.advance(31)
    await store.reap_once()  # 轮次 1 失效
    assert store.active_round is None
    # 已发布检查点仍可查询、下载
    assert store.latest_checkpoint()["checkpoint_id"] == published["checkpoint_id"]
    assert read_shard(store, published["checkpoint_id"], 1) == b"xx"


# --------------------------------------------------------------------------- #
# 写盘失败：已发布检查点保留
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_disk_failure_during_publish_keeps_published(make_store, monkeypatch):
    store = make_store()
    leases = await form_round(store)

    # 先成功发布 step 1
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 1, rank, b"good")
    good = await store.publish_checkpoint(leases[0]["lease_id"], 1, 1)

    # step 2 的提升过程中磁盘报错
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 2, rank, b"bad")

    def boom(**kwargs):
        raise OSError("模拟磁盘故障")

    monkeypatch.setattr(store.fs, "promote", boom)
    with pytest.raises(OSError):
        await store.publish_checkpoint(leases[0]["lease_id"], 1, 2)

    # 已发布检查点完好、仍为最新；暂存分片保留以便重试
    assert store.latest_checkpoint()["checkpoint_id"] == good["checkpoint_id"]
    assert read_shard(store, good["checkpoint_id"], 0) == b"good"
    assert store.fs.staged_shards(1, 2) == [0, 1]
    assert store.next_checkpoint_id == 2
    assert (1, 2) not in store._publishing


@pytest.mark.asyncio
async def test_write_failure_aborts_session_without_touching_others(make_store):
    store = make_store()
    leases = await form_round(store)
    l0, l1 = leases[0]["lease_id"], leases[1]["lease_id"]
    await write_shard(store, l0, 1, 6, 0, b"rank0-ok")

    session = await store.begin_shard_upload(l1, 1, 6, 1)
    # 模拟写盘失败后客户端 abort
    await store.abort_shard_upload(l1, 1, 6, 1)
    assert not session.tmp_path.exists()
    assert store.fs.staged_shards(1, 6) == [0]  # 已收分片不动
    # 修好后重传成功并发布
    res = await write_shard(store, l1, 1, 6, 1, b"rank1-ok")
    assert res["complete"] is True
    pub = await store.publish_checkpoint(l0, 1, 6)
    assert read_shard(store, pub["checkpoint_id"], 1) == b"rank1-ok"


# --------------------------------------------------------------------------- #
# 重启恢复：只恢复已发布检查点
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_restart_recovers_only_published_checkpoints(make_store, tmp_path, clock):
    store = make_store()
    leases = await form_round(store)
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 11, rank, b"pub")
    await write_shard(store, leases[0]["lease_id"], 1, 22, 0, b"unpub")  # 未发布暂存
    published = await store.publish_checkpoint(leases[0]["lease_id"], 1, 11)

    # 新进程、同数据目录：模拟服务重启
    settings = Settings(
        world_size=2,
        lease_ttl=30.0,
        reap_interval=1.0,
        max_wait=300.0,
        default_wait=5.0,
        data_dir=store.settings.data_dir,
        max_shard_bytes=0,
    )
    restarted = RendezvousStore(settings, time_func=clock)
    await restarted.recover_published()

    latest = restarted.latest_checkpoint()
    assert latest["checkpoint_id"] == published["checkpoint_id"]
    assert latest["training_step"] == 11
    assert latest["ranks"] == [0, 1]
    assert read_shard(restarted, latest["checkpoint_id"], 0) == b"pub"
    # 未发布暂存区被清空
    assert restarted.fs.staging_dir(1, 22).exists() is False
    assert restarted.fs.staged_shards(1, 11) == []
    # 编号继续递增，不与恢复的 id 冲突
    assert restarted.next_checkpoint_id == published["checkpoint_id"] + 1


@pytest.mark.asyncio
async def test_restart_with_no_checkpoints(make_store):
    store = make_store()
    await store.recover_published()  # 空目录也应正常
    with pytest.raises(CheckpointNotFound):
        store.latest_checkpoint()
    assert store.list_checkpoints() == {"checkpoints": [], "latest": None}


# --------------------------------------------------------------------------- #
# 写盘期间报到/续租/读取照常
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_checkin_renew_and_read_work_during_inflight_write(make_store):
    store = make_store()
    leases = await form_round(store)
    l0 = leases[0]["lease_id"]
    # 先发布一个检查点，供写盘期间读取
    for rank, lease in enumerate(leases):
        await write_shard(store, lease["lease_id"], 1, 1, rank, b"data")
    published = await store.publish_checkpoint(l0, 1, 1)

    # 登记一个写盘会话但不 complete，模拟慢写盘
    await store.begin_shard_upload(l0, 1, 5, 0)
    try:
        # 报到（重复报到沿用租约）
        again = await store.checkin("w0", "10.0.0.0:7000")
        assert again["lease_id"] == l0
        # 续租照常
        renewed = await store.renew(l0)
        assert renewed["event"] == "renewed"
        # 已发布检查点读取照常
        assert store.latest_checkpoint()["checkpoint_id"] == published["checkpoint_id"]
        assert read_shard(store, published["checkpoint_id"], 0) == b"data"
        # 状态观测能看到在途上传
        snap = store.snapshot()
        assert snap["checkpoints"]["active_uploads"] == [
            {"round_id": 1, "training_step": 5, "rank": 0}
        ]
    finally:
        await store.abort_shard_upload(l0, 1, 5, 0)


@pytest.mark.asyncio
async def test_round_invalidation_cancels_inflight_sessions(make_store, clock):
    store = make_store(lease_ttl=30)
    leases = await form_round(store)
    l0, l1 = leases[0]["lease_id"], leases[1]["lease_id"]
    session = await store.begin_shard_upload(l0, 1, 4, 0)

    clock.advance(5)
    await store.renew(l1)
    clock.advance(26)
    await store.reap_once()  # w0 过期，轮次失效
    assert (1, 4, 0) not in store._uploads
    # 会话已作废：迟到的 complete 被拒
    with pytest.raises(InvalidState):
        await store.complete_shard_upload(l0, 1, 4, 0)
    # 暂存目录被后台清理（call_soon 调度，让出事件循环后生效）
    await asyncio.sleep(0)
    assert not store.fs.staging_dir(1, 4).exists()
    assert not session.tmp_path.exists()
