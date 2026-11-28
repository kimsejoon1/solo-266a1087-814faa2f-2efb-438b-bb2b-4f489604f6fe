"""检查点 API 的 HTTP 端到端测试（真实 FastAPI，含二进制分片与重启恢复）。"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        world_size=2,
        lease_ttl=1.0,
        reap_interval=0.05,
        max_wait=10.0,
        default_wait=1.0,
        data_dir=str(tmp_path / "data"),
        max_shard_bytes=0,
    )
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def group(client):
    """两个组员报到成轮，返回 (lease1, lease2, round_id)。"""
    a = client.post("/checkin", json={"instance_id": "w0", "address": "a:1"}).json()
    b = client.post("/checkin", json={"instance_id": "w1", "address": "b:1"}).json()
    return a["lease_id"], b["lease_id"], b["group"]["round_id"]


def _upload(client, lease, round_id, step, rank, data):
    return client.put(
        f"/rounds/{round_id}/steps/{step}/shards/{rank}",
        params={"lease_id": lease},
        content=data,
        headers={"content-type": "application/octet-stream"},
    )


def _upload_all_and_publish(client, leases, round_id, step, payloads=None):
    payloads = payloads or [bytes([step, r]) for r in range(len(leases))]
    for rank, lease in enumerate(leases):
        resp = _upload(client, lease, round_id, step, rank, payloads[rank])
        assert resp.status_code == 200, resp.text
    pub = client.post(
        "/checkpoints/publish",
        json={"lease_id": leases[0], "round_id": round_id, "training_step": step},
    )
    assert pub.status_code == 200, pub.text
    return pub.json(), payloads


# --------------------------------------------------------------------------- #
# 完整生命周期：上传 -> 发布 -> 查询 -> 下载
# --------------------------------------------------------------------------- #
def test_full_checkpoint_lifecycle_over_http(client, group):
    l0, l1, round_id = group
    blob0 = bytes(range(256))
    blob1 = b"\x00\x01binary-shard-\xff" * 100

    r0 = _upload(client, l0, round_id, 5, 0, blob0)
    assert r0.status_code == 200, r0.text
    body = r0.json()
    assert body["event"] == "shard_received"
    assert body["complete"] is False
    assert body["received_ranks"] == [0]

    r1 = _upload(client, l1, round_id, 5, 1, blob1)
    assert r1.json()["complete"] is True
    assert r1.json()["received_ranks"] == [0, 1]

    # 无检查点时 latest 返回 404
    pre = client.get("/checkpoints/latest")
    assert pre.status_code == 404

    pub = client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 5},
    )
    assert pub.status_code == 200, pub.text
    meta = pub.json()
    assert meta["checkpoint_id"] == 1
    assert meta["training_step"] == 5
    assert meta["round_id"] == round_id
    assert meta["ranks"] == [0, 1]
    assert meta["updated_latest"] is True

    # 最新检查点查询：编号、训练步、rank 列表
    latest = client.get("/checkpoints/latest").json()
    assert latest["checkpoint_id"] == 1
    assert latest["training_step"] == 5
    assert latest["ranks"] == [0, 1]

    # 凭编号 + rank 下载，二进制逐字节一致
    d0 = client.get("/checkpoints/1/shards/0")
    d1 = client.get("/checkpoints/1/shards/1")
    assert d0.status_code == 200 and d0.content == blob0
    assert d1.status_code == 200 and d1.content == blob1
    assert d0.headers["x-checkpoint-id"] == "1"
    assert d0.headers["x-rank"] == "0"
    assert d1.headers["content-type"] == "application/octet-stream"


def test_interleaved_steps_and_independent_completion(client, group):
    l0, l1, round_id = group
    assert _upload(client, l0, round_id, 3, 0, b"a").json()["complete"] is False
    assert _upload(client, l1, round_id, 8, 1, b"b").json()["complete"] is False
    assert _upload(client, l1, round_id, 3, 1, b"c").json()["complete"] is True
    assert _upload(client, l0, round_id, 8, 0, b"d").json()["complete"] is True

    pub3 = client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 3},
    ).json()
    pub8 = client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 8},
    ).json()
    assert pub3["checkpoint_id"] == 1 and pub8["checkpoint_id"] == 2
    assert client.get("/checkpoints/1/shards/0").content == b"a"
    assert client.get("/checkpoints/2/shards/1").content == b"b"


def test_reupload_is_rejected_and_never_overwrites(client, group):
    l0, _l1, round_id = group
    assert _upload(client, l0, round_id, 2, 0, b"first").status_code == 200
    dup = _upload(client, l0, round_id, 2, 0, b"second")
    assert dup.status_code == 409
    assert dup.json()["error"] == "shard_already_exists"

    # 发布后重传同样被拒，且下载内容仍是首版
    _upload(client, _l1, round_id, 2, 1, b"x")
    client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 2},
    )
    assert _upload(client, l0, round_id, 2, 0, b"third").status_code == 409
    assert client.get("/checkpoints/1/shards/0").content == b"first"


def test_publish_before_all_shards_returns_409(client, group):
    l0, _l1, round_id = group
    _upload(client, l0, round_id, 4, 0, b"only0")
    resp = client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 4},
    )
    assert resp.status_code == 409
    assert resp.json()["error"] == "staging_incomplete"


def test_authorization_failures(client, group):
    l0, _l1, round_id = group

    # 无效租约
    resp = _upload(client, "bogus-lease", round_id, 1, 0, b"x")
    assert resp.status_code == 410

    # 轮次号不存在
    resp = _upload(client, l0, round_id + 100, 1, 0, b"x")
    assert resp.status_code == 409 and resp.json()["error"] == "stale_round"

    # rank 与组员身份不符（w0 是 rank 0）
    resp = _upload(client, l0, round_id, 1, 1, b"x")
    assert resp.status_code == 409 and resp.json()["error"] == "invalid_state"

    # 发布同样要求组员有效租约
    resp = client.post(
        "/checkpoints/publish",
        json={"lease_id": "bogus", "round_id": round_id, "training_step": 1},
    )
    assert resp.status_code == 410


def test_download_unknown_checkpoint_or_rank_404(client, group):
    l0, l1, round_id = group
    _upload_all_and_publish(client, [l0, l1], round_id, 1)
    assert client.get("/checkpoints/999/shards/0").status_code == 404
    assert client.get("/checkpoints/1/shards/7").status_code == 404
    assert client.get("/checkpoints/999").status_code == 404


def test_latest_only_moves_forward_by_training_step(client, group):
    l0, l1, round_id = group
    pub10, _ = _upload_all_and_publish(client, [l0, l1], round_id, 10)
    pub7, _ = _upload_all_and_publish(client, [l0, l1], round_id, 7)
    pub20, _ = _upload_all_and_publish(client, [l0, l1], round_id, 20)

    assert pub7["updated_latest"] is False
    assert pub20["updated_latest"] is True
    latest = client.get("/checkpoints/latest").json()
    assert latest["training_step"] == 20
    assert latest["checkpoint_id"] == pub20["checkpoint_id"]

    # 先前编号仍可列出、可下载
    listing = client.get("/checkpoints").json()
    assert [c["checkpoint_id"] for c in listing["checkpoints"]] == [1, 2, 3]
    assert listing["latest"]["checkpoint_id"] == 3
    assert client.get("/checkpoints/1").json()["training_step"] == 10
    assert client.get("/checkpoints/2/shards/1").content == bytes([7, 1])


def test_duplicate_publish_rejected(client, group):
    l0, l1, round_id = group
    _upload_all_and_publish(client, [l0, l1], round_id, 6)
    resp = client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 6},
    )
    assert resp.status_code == 409
    assert resp.json()["error"] == "shard_already_exists"


# --------------------------------------------------------------------------- #
# 体积限制
# --------------------------------------------------------------------------- #
def test_shard_size_limit_returns_413(tmp_path):
    settings = Settings(
        world_size=2,
        lease_ttl=30.0,
        reap_interval=1.0,
        max_wait=10.0,
        default_wait=1.0,
        data_dir=str(tmp_path / "data"),
        max_shard_bytes=16,
    )
    with TestClient(create_app(settings)) as small:
        small.post("/checkin", json={"instance_id": "w0", "address": "a:1"})
        b = small.post("/checkin", json={"instance_id": "w1", "address": "b:1"}).json()
        lease, round_id = b["lease_id"], b["group"]["round_id"]

        ok = _upload(small, lease, round_id, 0, 1, b"x" * 16)
        assert ok.status_code == 200
        too_big = _upload(small, lease, round_id, 1, 1, b"x" * 17)
        assert too_big.status_code == 413
        assert too_big.json()["error"] == "shard_too_large"
        # 超限失败后会话已清理，可重新上传合规分片
        retry = _upload(small, lease, round_id, 1, 1, b"x" * 15)
        assert retry.status_code == 200


# --------------------------------------------------------------------------- #
# 写盘期间其他接口照常
# --------------------------------------------------------------------------- #
def test_other_endpoints_responsive_during_upload(tmp_path, monkeypatch):
    """真实 HTTP 服务器上验证：写盘期间报到/续租/已发布检查点读取照常处理。"""
    import app.main as main_module
    import json as _json
    import urllib.request
    import uvicorn

    # 确定性放大写盘窗口（真实服务器同进程，patch 生效）。
    # 注意：被 asyncio.to_thread 包裹的是同步函数，sleep 必须放在线程里，
    # 不能写成 async 函数，否则会阻塞事件循环、反而验证不了并发。
    real_write = main_module._write_in_thread

    async def slow_write(fh, chunk):
        await asyncio.to_thread(time.sleep, 2.0)
        return await real_write(fh, chunk)

    monkeypatch.setattr(main_module, "_write_in_thread", slow_write)

    settings = Settings(
        world_size=2,
        lease_ttl=60.0,
        reap_interval=1.0,
        max_wait=10.0,
        default_wait=1.0,
        data_dir=str(tmp_path / "data"),
        max_shard_bytes=0,
    )
    config = uvicorn.Config(
        create_app(settings), host="127.0.0.1", port=0, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started and time.time() < deadline:
            time.sleep(0.02)
        assert server.started
        base = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

        def post(path, payload):
            req = urllib.request.Request(
                base + path,
                data=_json.dumps(payload).encode(),
                headers={"content-type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return _json.loads(resp.read())

        a = post("/checkin", {"instance_id": "w0", "address": "a:1"})
        b = post("/checkin", {"instance_id": "w1", "address": "b:1"})
        l0, l1, round_id = a["lease_id"], b["lease_id"], b["group"]["round_id"]
        _upload_all_and_publish_urllib(base, l0, l1, round_id, 1)

        errors: list[Exception] = []

        def slow_upload():
            try:
                req = urllib.request.Request(
                    f"{base}/rounds/{round_id}/steps/9/shards/0?lease_id={l0}",
                    data=b"z" * 65536,
                    headers={"content-type": "application/octet-stream"},
                    method="PUT",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    assert resp.status == 200
            except Exception as exc:  # pragma: no cover - 失败时主线程断言
                errors.append(exc)

        t = threading.Thread(target=slow_upload)
        t.start()

        # 轮询到写盘会话出现，期间所有请求都应快速响应
        deadline = time.time() + 10
        while time.time() < deadline:
            with urllib.request.urlopen(base + "/status", timeout=5) as resp:
                snap = _json.loads(resp.read())
            if snap["checkpoints"]["active_uploads"]:
                break
            time.sleep(0.02)
        assert snap["checkpoints"]["active_uploads"] == [
            {"round_id": round_id, "training_step": 9, "rank": 0}
        ]

        # 写盘进行中：续租、报到、已发布检查点读取都不被阻塞
        assert post("/renew", {"lease_id": l1})["event"] == "renewed"
        assert post("/checkin", {"instance_id": "w0", "address": "a:1"})[
            "lease_id"
        ] == l0
        with urllib.request.urlopen(base + "/checkpoints/latest", timeout=5) as resp:
            assert _json.loads(resp.read())["training_step"] == 1
        with urllib.request.urlopen(base + "/checkpoints/1/shards/1", timeout=5) as resp:
            assert resp.status == 200
        with urllib.request.urlopen(base + "/status", timeout=5) as resp:
            snap = _json.loads(resp.read())
        assert snap["checkpoints"]["active_uploads"] == [
            {"round_id": round_id, "training_step": 9, "rank": 0}
        ]

        t.join(timeout=30)
        assert not t.is_alive() and not errors
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _upload_all_and_publish_urllib(base, l0, l1, round_id, step):
    import json as _json
    import urllib.request

    for rank, lease in enumerate((l0, l1)):
        req = urllib.request.Request(
            f"{base}/rounds/{round_id}/steps/{step}/shards/{rank}?lease_id={lease}",
            data=bytes([step, rank]),
            headers={"content-type": "application/octet-stream"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
    req = urllib.request.Request(
        base + "/checkpoints/publish",
        data=_json.dumps(
            {"lease_id": l0, "round_id": round_id, "training_step": step}
        ).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return _json.loads(resp.read())


# --------------------------------------------------------------------------- #
# 租约过期：发布被拒；轮次重组后旧轮分片写入被拒
# --------------------------------------------------------------------------- #
def test_publish_rejected_when_member_lease_expired(client, group):
    l0, l1, round_id = group
    _upload(client, l0, round_id, 3, 0, b"a")
    _upload(client, l1, round_id, 3, 1, b"b")
    time.sleep(1.2)  # 两条租约均过期，reaper 使轮次失效
    resp = client.post(
        "/checkpoints/publish",
        json={"lease_id": l0, "round_id": round_id, "training_step": 3},
    )
    assert resp.status_code in (409, 410)
    # 没有产生任何已发布检查点
    assert client.get("/checkpoints/latest").status_code == 404


def test_uploads_to_invalidated_round_rejected(client, group):
    l0, l1, round_id = group
    time.sleep(1.2)  # 轮次失效
    resp = _upload(client, l0, round_id, 1, 0, b"x")
    assert resp.status_code in (409, 410)


# --------------------------------------------------------------------------- #
# 重启恢复：只恢复已发布检查点
# --------------------------------------------------------------------------- #
def test_restart_recovers_published_checkpoints(tmp_path):
    data_dir = tmp_path / "data"
    settings = Settings(
        world_size=2,
        lease_ttl=30.0,
        reap_interval=1.0,
        max_wait=10.0,
        default_wait=1.0,
        data_dir=str(data_dir),
        max_shard_bytes=0,
    )
    with TestClient(create_app(settings)) as first:
        a = first.post("/checkin", json={"instance_id": "w0", "address": "a:1"}).json()
        b = first.post("/checkin", json={"instance_id": "w1", "address": "b:1"}).json()
        leases = [a["lease_id"], b["lease_id"]]
        round_id = b["group"]["round_id"]
        _upload_all_and_publish(first, leases, round_id, 11, [b"pub0", b"pub1"])
        # 未发布的暂存分片
        assert _upload(first, leases[0], round_id, 22, 0, b"unpub").status_code == 200

    # 同数据目录重启：内存状态清空，只从磁盘恢复已发布检查点
    with TestClient(create_app(settings)) as second:
        latest = second.get("/checkpoints/latest")
        assert latest.status_code == 200
        meta = latest.json()
        assert meta["checkpoint_id"] == 1
        assert meta["training_step"] == 11
        assert meta["ranks"] == [0, 1]
        assert second.get("/checkpoints/1/shards/0").content == b"pub0"
        assert second.get("/checkpoints/1/shards/1").content == b"pub1"
        # 暂存区已清空：未发布分片不可见、不可发布
        assert second.get("/checkpoints").json()["checkpoints"] == [meta]
        # 新发布的编号从 2 开始，不与恢复的 id 冲突
        c = second.post("/checkin", json={"instance_id": "w0", "address": "a:1"}).json()
        d = second.post("/checkin", json={"instance_id": "w1", "address": "b:1"}).json()
        new_leases = [c["lease_id"], d["lease_id"]]
        new_round = d["group"]["round_id"]
        pub, _ = _upload_all_and_publish(second, new_leases, new_round, 1)
        assert pub["checkpoint_id"] == 2
        # 旧检查点仍可下载
        assert second.get("/checkpoints/1/shards/0").content == b"pub0"
