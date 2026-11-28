"""真实 uvicorn 进程内端到端冒烟：会合 + 检查点全流程 + 重启恢复。

仅依赖标准库 HTTP，直接在本进程后台线程起 uvicorn。
用 RENDEZVOUS 环境变量驱动配置，与 docker compose 一致。
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# 允许以 `python -I scripts/checkpoint_e2e.py` 从仓库根直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from app.config import load_settings
from app.main import create_app


def request(method, url, *, data=None, headers=None, expect=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        body, status = exc.read(), exc.code
    if expect is not None:
        assert status == expect, f"{method} {url} -> {status}: {body!r}"
    try:
        return status, json.loads(body)
    except json.JSONDecodeError:
        return status, body


def main() -> None:
    data_dir = Path(tempfile.mkdtemp(prefix="rendezvous-e2e-")) / "data"
    import os

    os.environ["RENDEZVOUS_WORLD_SIZE"] = "2"
    os.environ["RENDEZVOUS_LEASE_TTL"] = "60"
    os.environ["RENDEZVOUS_DATA_DIR"] = str(data_dir)
    os.environ["RENDEZVOUS_MAX_SHARD_BYTES"] = "0"

    settings = load_settings()
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings), host="127.0.0.1", port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def post(path, payload):
        return request(
            "POST", base + path, data=json.dumps(payload).encode(),
            headers={"content-type": "application/json"},
        )

    def put_shard(lease, round_id, step, rank, blob):
        return request(
            "PUT",
            f"{base}/rounds/{round_id}/steps/{step}/shards/{rank}?lease_id={lease}",
            data=blob,
            headers={"content-type": "application/octet-stream"},
        )

    # 1. 两 worker 报到成轮
    _, a = post("/checkin", {"instance_id": "w0", "address": "10.0.0.1:7000"})
    _, b = post("/checkin", {"instance_id": "w1", "address": "10.0.0.2:7000"})
    l0, l1 = a["lease_id"], b["lease_id"]
    round_id = b["group"]["round_id"]
    assert b["group"]["rank_by_instance"] == {"w0": 0, "w1": 1}
    print(f"[1] 成轮 round_id={round_id}")

    # 2. 交错上传两个训练步的分片
    s, _ = put_shard(l0, round_id, 100, 0, b"step100-rank0" * 1000)
    assert s == 200
    s, _ = put_shard(l1, round_id, 200, 1, b"step200-rank1")
    assert s == 200
    s, _ = put_shard(l0, round_id, 200, 0, b"step200-rank0")
    assert s == 200
    s, _ = put_shard(l1, round_id, 100, 1, b"step100-rank1")
    print("[2] 两个训练步分片交错落盘")

    # 3. 重传被拒（409），磁盘不被覆盖
    s, err = put_shard(l0, round_id, 100, 0, b"OVERWRITE")
    assert s == 409 and err["error"] == "shard_already_exists", err
    print("[3] 重传被 409 拒绝")

    # 4. 分片不齐不能发布
    s, err = post("/checkpoints/publish",
                  {"lease_id": l0, "round_id": round_id, "training_step": 999})
    assert s == 409 and err["error"] == "staging_incomplete"
    print("[4] 分片不齐发布被拒")

    # 5. 发布 step 100 -> id=1；再发布 step 200（更高步）-> id=2 成为最新
    _, p100 = post("/checkpoints/publish",
                   {"lease_id": l0, "round_id": round_id, "training_step": 100})
    assert p100["checkpoint_id"] == 1 and p100["updated_latest"] is True
    _, p200 = post("/checkpoints/publish",
                   {"lease_id": l0, "round_id": round_id, "training_step": 200})
    assert p200["checkpoint_id"] == 2 and p200["updated_latest"] is True
    print("[5] 发布检查点 id=1(step100) id=2(step200)")

    # 6. 低训练步发布成功但不更新最新
    for rank, lease in enumerate((l0, l1)):
        put_shard(lease, round_id, 50, rank, f"s50-r{rank}".encode())
    _, p50 = post("/checkpoints/publish",
                  {"lease_id": l0, "round_id": round_id, "training_step": 50})
    assert p50["checkpoint_id"] == 3 and p50["updated_latest"] is False
    _, latest = request("GET", base + "/checkpoints/latest")
    assert latest["checkpoint_id"] == 2 and latest["training_step"] == 200
    assert latest["ranks"] == [0, 1]
    print("[6] 低训练步不更新最新；latest =", latest["checkpoint_id"])

    # 7. 下载：逐字节一致；旧编号仍可下载
    _, blob = request("GET", f"{base}/checkpoints/1/shards/0")
    assert blob == b"step100-rank0" * 1000
    _, blob = request("GET", f"{base}/checkpoints/3/shards/1")
    assert blob == b"s50-r1"
    s, _ = request("GET", f"{base}/checkpoints/999/shards/0", expect=404)
    s, _ = request("GET", f"{base}/checkpoints/1/shards/7", expect=404)
    print("[7] 分片下载逐字节一致，未知编号/rank 返回 404")

    # 8. 同轮同步重复发布被拒
    s, err = post("/checkpoints/publish",
                  {"lease_id": l0, "round_id": round_id, "training_step": 100})
    assert s == 409
    print("[8] 重复发布被拒")

    # 9. 列表包含全部已发布检查点
    _, listing = request("GET", base + "/checkpoints")
    assert [c["checkpoint_id"] for c in listing["checkpoints"]] == [1, 2, 3]
    print("[9] 检查点列表:", [c["training_step"] for c in listing["checkpoints"]])

    server.should_exit = True
    thread.join(timeout=10)

    # 10. 重启：只恢复已发布检查点，暂存区清空
    server2 = uvicorn.Server(
        uvicorn.Config(create_app(settings), host="127.0.0.1", port=0, log_level="warning")
    )
    thread2 = threading.Thread(target=server2.run, daemon=True)
    thread2.start()
    for _ in range(200):
        if server2.started:
            break
        time.sleep(0.02)
    port2 = server2.servers[0].sockets[0].getsockname()[1]
    base2 = f"http://127.0.0.1:{port2}"
    _, latest2 = request("GET", base2 + "/checkpoints/latest")
    assert latest2["checkpoint_id"] == 2 and latest2["training_step"] == 200
    _, listing2 = request("GET", base2 + "/checkpoints")
    assert len(listing2["checkpoints"]) == 3
    _, blob = request("GET", f"{base2}/checkpoints/1/shards/0")
    assert blob == b"step100-rank0" * 1000
    # 暂存目录已被清空
    assert not (data_dir / "staging").exists() or not any(
        (data_dir / "staging").iterdir()
    )
    print("[10] 重启恢复 3 个已发布检查点，暂存区已清空")
    server2.should_exit = True
    thread2.join(timeout=10)
    print("\n全部端到端冒烟通过 ✔")


if __name__ == "__main__":
    main()
