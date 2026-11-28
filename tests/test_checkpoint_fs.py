"""CheckpointFS 磁盘布局与启动扫描的单元测试。"""

from __future__ import annotations

import json

from app.checkpoint_fs import CheckpointFS, CheckpointMeta


def test_promote_and_scan_roundtrip(tmp_path):
    fs = CheckpointFS(tmp_path / "data")
    fs.ensure_dirs()

    # 准备两个训练步的暂存分片
    for rank, blob in ((0, b"r0"), (1, b"r1")):
        tmp = fs.open_temp_shard(round_id=1, training_step=7)
        tmp.write_bytes(blob)
        fs.commit_shard(1, 7, rank, tmp)

    meta = fs.promote(
        checkpoint_id=1,
        round_id=1,
        training_step=7,
        ranks=[0, 1],
        created_at=1234.5,
    )
    assert meta.checkpoint_id == 1 and meta.training_step == 7
    # 已发布目录内容完整
    assert fs.shard_path(1, 0).read_bytes() == b"r0"
    assert fs.shard_path(1, 1).read_bytes() == b"r1"
    on_disk = json.loads((fs.checkpoint_dir(1) / "meta.json").read_text())
    assert on_disk["ranks"] == [0, 1]

    scanned = fs.scan_published()
    assert len(scanned) == 1
    assert scanned[0] == meta


def test_scan_skips_broken_and_half_finished_dirs(tmp_path):
    fs = CheckpointFS(tmp_path / "data")
    fs.ensure_dirs()

    # 一个完好的检查点
    tmp = fs.open_temp_shard(1, 3)
    tmp.write_bytes(b"ok")
    fs.commit_shard(1, 3, 0, tmp)
    good = fs.promote(checkpoint_id=1, round_id=1, training_step=3, ranks=[0], created_at=1.0)

    # 半成品目录：缺少 meta.json
    broken_dir = fs.checkpoint_dir(2)
    broken_dir.mkdir(parents=True)
    (broken_dir / "rank-0").write_bytes(b"orphan")

    # meta.json 损坏
    corrupt_dir = fs.checkpoint_dir(3)
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "meta.json").write_text("{not json")

    # meta 与目录名 id 不一致
    mismatch_dir = fs.checkpoint_dir(4)
    mismatch_dir.mkdir(parents=True)
    (mismatch_dir / "meta.json").write_text(
        json.dumps(
            CheckpointMeta(
                checkpoint_id=999, round_id=1, training_step=9,
                ranks=[0], created_at=1.0, world_size=1,
            ).to_dict()
        )
    )
    (mismatch_dir / "rank-0").write_bytes(b"x")

    scanned = fs.scan_published()
    assert [m.checkpoint_id for m in scanned] == [good.checkpoint_id]


def test_purge_staging_removes_unpublished_only(tmp_path):
    fs = CheckpointFS(tmp_path / "data")
    fs.ensure_dirs()
    tmp = fs.open_temp_shard(1, 5)
    tmp.write_bytes(b"unpublished")
    fs.commit_shard(1, 5, 0, tmp)
    fs.promote(checkpoint_id=1, round_id=1, training_step=5, ranks=[0], created_at=1.0)

    fs.purge_staging()
    assert fs.staged_shards(1, 5) == []
    assert not fs.staging_dir(1, 5).exists()
    # 已发布检查点不受影响
    assert fs.shard_path(1, 0).read_bytes() == b"unpublished"
    # purge 后扫描仍能恢复
    assert [m.checkpoint_id for m in fs.scan_published()] == [1]


def test_promote_failure_leaves_no_half_directory(tmp_path, monkeypatch):
    fs = CheckpointFS(tmp_path / "data")
    fs.ensure_dirs()
    tmp = fs.open_temp_shard(1, 1)
    tmp.write_bytes(b"x")
    fs.commit_shard(1, 1, 0, tmp)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("app.checkpoint_fs.shutil.copyfile", boom)
    monkeypatch.setattr("app.checkpoint_fs.os.link", boom)

    try:
        fs.promote(checkpoint_id=7, round_id=1, training_step=1, ranks=[0], created_at=1.0)
        assert False, "应当抛出磁盘错误"
    except OSError:
        pass
    # 半成品目标目录已回滚，扫描看不到任何检查点
    assert not fs.checkpoint_dir(7).exists()
    assert fs.scan_published() == []
    # 暂存分片仍在，可重试发布
    assert fs.staged_shards(1, 1) == [0]
