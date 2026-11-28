# 多机训练会合服务（Rendezvous Service）

基于 FastAPI 的训练进程会合服务：进程报到领取租约，凑齐设定人数后发放**轮次号、固定成员名单和各自 rank**，供进程建立通信组（如 NCCL/gRPC）。支持租约过期检测、轮次失效、退出重组与请求 fencing；并提供**检查点 API**：组员按轮次/训练步上传二进制分片、原子发布，恢复端凭检查点编号与 rank 下载恢复。可通过 `docker compose` 一键启动。

## 核心语义

| 需求 | 实现 |
| --- | --- |
| 进程报到提交实例号和通信地址 | `POST /checkin`，签发唯一 `lease_id` 与 TTL |
| 在线时重复报到沿用原租约 | 租约有效期间重复 `/checkin` 原样返回，`lease_id`、到期时间均不变（报到不续租） |
| 凑齐设定人数才发轮次号、固定名单和 rank | 候补池达到 `WORLD_SIZE` 才开轮；rank 按 `instance_id` 字典序确定，名单在该轮内冻结 |
| 组员租约有效时，新进程只候补 | 有活跃轮次时新实例进入 `standby`，不改变现有组 |
| 等组请求可以挂起，报到/续租照常受理 | `POST /wait` 长轮询；所有状态由单把异步锁保护，互不阻塞 |
| 任一组员租约到期，旧轮立即失效 | 后台 reaper 周期扫描，组员过期即整轮失效 |
| 存活组员从续租答复得知要退出旧组 | `/renew` 返回 `must_exit=true`、`event=reset`；挂起的 `/wait` 也会收到 `reset` |
| 退出后重新申请，才与有效候补一起参与新一轮 | `POST /leave` 回到候补池，池满即按规则开新轮 |
| 旧轮迟到分组请求不计入新轮 | `/wait` 携带 `last_round_id` 做 fencing：引用已失效旧轮且新轮已活跃时返回 `409 stale_round` |
| 迟到续租不能恢复过期租约 | 过期即清除记录，续租返回 `410`，只能重新 `/checkin` |

### 实例状态机

```
                 checkin
   (不存在/已过期) ───────────► standby ────池满开轮────► member
                                  ▲                        │
                                  │ leave                  │ 任一成员租约过期
                                  │                        ▼
                                  └────────────────── pending_exit
                                                          （must_exit=true）
```

- `standby`：候补池中的有效实例，可挂起等组。
- `member`：活跃轮次的正式组员，名单与 rank 固定。
- `pending_exit`：旧轮已失效，被要求退出；必须 `/leave` 后才能重新申请。

## 快速开始

### docker compose

```bash
docker compose up --build
# 服务监听 http://localhost:8000，交互式文档 http://localhost:8000/docs
```

调整规模与租约参数改 `docker-compose.yml` 的环境变量即可。

### 本地开发

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
pytest -q
```

## 配置（环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RENDEZVOUS_WORLD_SIZE` | `2` | 每轮需要的成员数 |
| `RENDEZVOUS_LEASE_TTL` | `30` | 租约有效期（秒），建议续租周期为 TTL 的 1/3 |
| `RENDEZVOUS_REAP_INTERVAL` | `2` | 后台扫描过期租约的间隔（秒） |
| `RENDEZVOUS_DEFAULT_WAIT` | `30` | `/wait` 缺省长轮询超时（秒） |
| `RENDEZVOUS_MAX_WAIT` | `300` | `/wait` 允许的最大超时（秒） |
| `RENDEZVOUS_DATA_DIR` | `data` | 检查点分片与已发布检查点的落盘根目录；compose 中挂载为持久卷 `/data` |
| `RENDEZVOUS_MAX_SHARD_BYTES` | `536870912`（512 MiB） | 单个分片体积上限（字节），`0` 表示不限制 |

## HTTP 接口

所有请求/响应均为 JSON。错误响应统一为 `{"error": <code>, "message": <text>}`。

### `POST /checkin` 报到

```json
// 请求
{"instance_id": "worker-1", "address": "10.0.0.1:7000"}
// 响应（首次）
{
  "event": "registered",
  "instance_id": "worker-1", "address": "10.0.0.1:7000",
  "lease_id": "9f2c…", "lease_ttl": 30.0, "expires_in": 30.0,
  "state": "standby", "member_of": null, "last_round_id": null,
  "must_exit": false,
  "group": null   // 若本次报到恰好凑齐开轮且自己入选，则为完整组信息
}
```

租约有效时重复报到：`event=renewed_existing`，其余字段（含 `lease_id`、`expires_in`）保持原租约。

### `POST /renew` 续租

请求 `{"lease_id": "…"}`。成功后 `expires_in` 重置为 TTL。

- 正常：`event=renewed`；组员还会带回当前 `group`。
- 旧轮已失效：`event=reset`、`must_exit=true`、`state=pending_exit`。
- 租约过期/未知：`410 lease_expired` / `410 invalid_lease`，**不可恢复**。

### `POST /wait` 等组长轮询

```json
{"lease_id": "…", "last_round_id": 1, "timeout": 30}
```

- `last_round_id`：本进程最近所知轮次号；首次申请留 `null`，重连时如实填写。
- 响应事件：
  - `{"event":"joined","group":{…}}`：已入组，组信息见下。
  - `{"event":"reset","round_id":1,"reason":"member_lease_expired",…}`：挂起期间旧轮失效。
  - `408 wait_timeout`：超时未组成，重新发起即可。
  - `409 stale_round`：引用的旧轮已失效且新轮已活跃（迟到请求，不计入新轮）。
  - `409 invalid_state`：处于 `pending_exit`，需先 `/leave`；或已有一个挂起请求。
  - `410`：租约已失效，重新 `/checkin`。

`group` 结构（轮次内固定）：

```json
{
  "round_id": 1,
  "world_size": 2,
  "rank_by_instance": {"worker-1": 0, "worker-2": 1},
  "members": [
    {"instance_id": "worker-1", "address": "10.0.0.1:7000", "rank": 0},
    {"instance_id": "worker-2", "address": "10.0.0.2:7000", "rank": 1}
  ]
}
```

### `POST /leave` 退出旧组

请求 `{"lease_id": "…"}`。仅 `pending_exit` 状态可调用；退出后回到 `standby`，若候补池随之凑齐会立即开新轮并在响应的 `group` 中返回。

## 检查点 API

训练组重组后各 rank 要从同一步恢复：当前轮组员凭**轮次号 + 有效租约**，按训练步上传各自的二进制分片；同轮同一步全部分片落盘、且发布瞬间轮次与全组租约仍有效，才能发布为不可变检查点。

### 语义与一致性保证

| 需求 | 实现 |
| --- | --- |
| 只有当前轮组员、凭有效租约才能写 | 上传/发布均校验 `lease_id` 有效、轮次仍活跃、持租约者是该轮组员且 rank 与身份一致 |
| 不同训练步的分片可交错到达 | 暂存目录按 `(round_id, training_step)` 隔离，各步独立收集 `rank-N` 分片 |
| 已收下的分片不能被重传覆盖 | 分片先写唯一临时文件，完成时原子改名为 `rank-N`；已落盘键再次上传返回 `409 shard_already_exists`，磁盘内容不变 |
| 同轮同一步全部分片落盘才能发布 | 发布时校验已落盘 rank 集合恰为 `0..world_size-1`，否则 `409 staging_incomplete` |
| 发布时该轮与全组租约仍有效 | 发布前后双重校验：提升前检查全组租约；磁盘提升完成后复核，失效则回滚本次发布 |
| 写盘期间报到/续租/已发布检查点读取照常 | 阻塞 I/O 全部经 `asyncio.to_thread` 在锁外执行，状态锁只保护内存元数据 |
| 恢复端查询最新检查点编号/训练步/rank | `GET /checkpoints/latest` |
| 凭编号 + rank 下载分片 | `GET /checkpoints/{id}/shards/{rank}`，返回原始字节 |
| 只有更高训练步才更新最新检查点 | 发布响应带 `updated_latest`；低训练步可发布但不移动最新指针 |
| 先前编号仍可下载 | 已发布检查点不可变，`GET /checkpoints` 列出全部 |
| 写盘失败保留已发布检查点 | 失败只清理本次临时文件；发布失败回滚半成品目录，其他检查点位于独立目录不受影响 |
| 重启后只恢复已发布检查点 | 启动时清空 `staging/`，扫描 `checkpoints/` 中带完整 `meta.json` 的目录加载 |

磁盘布局（`RENDEZVOUS_DATA_DIR` 根下）：

```
staging/round-{round_id}-step-{training_step}/   未发布分片，重启即清空
    tmp-{uuid}        写盘中的临时文件
    rank-{rank}       已落盘分片（不可变）
checkpoints/checkpoint-{id}/                     已发布检查点，重启恢复
    meta.json         编号/轮次/训练步/rank 列表/创建时间
    rank-{rank}       不可变分片（发布时 hard link，跨设备退化为拷贝）
```

### `PUT /rounds/{round_id}/steps/{training_step}/shards/{rank}` 上传分片

- 查询参数 `lease_id`：当前轮组员的有效租约；请求体为**任意二进制**（`application/octet-stream`）。
- 成功 `200`：
  ```json
  {"event":"shard_received","round_id":1,"training_step":100,"rank":0,
   "received_ranks":[0],"world_size":2,"complete":false}
  ```
- `409 shard_already_exists`：该 `(轮次, 训练步, rank)` 分片已落盘或正在写盘，重传不覆盖。
- `409 stale_round` / `409 invalid_state`：轮次已失效、持租约者不是该轮组员、或 rank 与身份不符。
- `410 invalid_lease` / `410 lease_expired`：租约无效或已过期。
- `413 shard_too_large`：超过 `RENDEZVOUS_MAX_SHARD_BYTES`。
- 写盘过程中客户端断连或出错，本次临时文件被清理，可重新上传；其他已落盘分片不受影响。

### `POST /checkpoints/publish` 发布

```json
// 请求
{"lease_id": "…", "round_id": 1, "training_step": 100}
// 响应
{"event":"checkpoint_published","checkpoint_id":1,"round_id":1,
 "training_step":100,"ranks":[0,1],"world_size":2,"created_at":1732…,
 "updated_latest":true}
```

- `409 staging_incomplete`：同轮同步分片未齐。
- `409 shard_already_exists`：该轮次/训练步已发布过。
- `409 publishing_in_progress`：同一 `(轮次, 训练步)` 已有发布在进行。
- `410`：发布前或发布完成复核时发现轮次已失效/有组员租约过期，本次发布回滚（不产生编号、不影响已有检查点）。

### 恢复端查询与下载（无需租约）

| 接口 | 说明 |
| --- | --- |
| `GET /checkpoints/latest` | 最新检查点的编号、训练步、rank 列表；无检查点时 `404` |
| `GET /checkpoints` | 全部已发布检查点（含 `latest` 指针） |
| `GET /checkpoints/{checkpoint_id}` | 指定检查点元数据；不存在 `404` |
| `GET /checkpoints/{checkpoint_id}/shards/{rank}` | 下载分片原始字节；编号或 rank 不存在 `404` |

恢复端典型流程：先 `GET /checkpoints/latest` 拿到编号、训练步与 rank 列表，再对每个 rank 调下载接口取回分片，从该训练步恢复训练。

### 轮次失效与重启的边界

- 轮次失效（组员租约过期）会作废该轮所有在途写盘会话并清理其暂存目录；**已发布检查点位于独立目录，不受影响、仍可下载**。
- 服务重启后内存状态（租约、轮次、暂存分片）全部清空，只从磁盘恢复已发布检查点；检查点编号在恢复的最大 id 之后继续递增。

### 观测接口

- `GET /healthz`：容器健康检查，恒返回 `{"status":"ok"}`。
- `GET /status`：当前轮次、全部实例（含状态/剩余时间）、挂起请求列表。
- 自动生成的交互式文档：`GET /docs`。

## 典型故障时序

```
轮次1 = {A(rank0), B(rank1)}，C 候补（wait 挂起中）
  │
  ├─ A 停止续租，TTL 到期 → reaper 清除 A，轮次1立即失效
  ├─ B 续租 → must_exit=true（pending_exit）；C 的挂起请求不受影响，继续等
  ├─ B 调用 /leave → 回到候补池，与有效候补 C 凑齐
  └─ 开轮次2 = {B(rank0), C(rank1)}，C 的长轮询被唤醒
```

## 参考客户端

`examples/worker_client.py` 仅用 Python 标准库实现完整协议（后台续租、长轮询等组、reset 后 leave 重申请、410 后重新报到），并提供检查点方法 `upload_shard` / `publish_checkpoint` / `latest_checkpoint` / `download_shard`：

```bash
python examples/worker_client.py --server http://127.0.0.1:8000 \
    --instance-id worker-1 --address 10.0.0.1:7000
```

另两个演示脚本：

- `scripts/e2e_demo.sh`：纯 curl 的会合 + 检查点全流程演示。
- `scripts/checkpoint_e2e.py`：真实 uvicorn 上的检查点端到端冒烟（含重启恢复校验）。

## 设计说明与边界

- 单进程内用 `asyncio.Lock` 保证内存状态一致性，适合单副本部署；会合状态保存在内存中，服务重启即清空（训练作业通常整体重跑会合）。多副本高可用需引入外部存储，不在当前范围内。
- 检查点分片落盘到 `RENDEZVOUS_DATA_DIR`：未发布暂存重启清空，已发布检查点（`meta.json` + 不可变分片）重启恢复；compose 通过命名卷持久化该目录。
- 所有阻塞磁盘 I/O（写分片、发布提升、清理）都经 `asyncio.to_thread` 在状态锁外执行，写盘与发布不会阻塞报到、续租和已发布检查点的读取。
- 发布采用「临时目录 + hard link/拷贝 + `meta.json` 原子改名」，崩溃时要么完整可见、要么不存在；失败回滚只删除本次半成品目录。
- 时间源使用 `time.monotonic`，不受系统时钟回拨影响；检查点的 `created_at` 仅用于观测，使用墙上时钟 `time.time`。
- 轮次号进程内单调递增，仅用于 fencing 与日志，不保证跨重启连续；检查点编号在重启恢复后于最大已发布 id 之后递增。
- 同一 `(轮次, 训练步, rank)` 只允许一个写盘会话，同一 `(轮次, 训练步)` 只允许一个发布在途，避免重复消费与覆盖。
- 同一 `lease_id` 只允许一个挂起的 `/wait`，避免重复消费组名额。
