"""检查点分片的磁盘布局与原子落盘原语。

目录结构（``data_dir`` 根下）::

    staging/round-{round_id}-step-{step}/     未发布分片，重启即清空
        tmp-{uuid}                              写盘中的临时文件（complete 后改名 rank-N）
        rank-{rank}                             已落盘的分片（不可变）
    checkpoints/checkpoint-{checkpoint_id}/    已发布检查点，重启后恢复
        meta.json
        rank-{rank}

本模块只做文件系统操作，不持有任何内存状态，也不感知租约/轮次；
并发与授权规则全部在 :mod:`app.store` 中保证。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("rendezvous.checkpoint_fs")

META_FILENAME = "meta.json"
STAGING_DIRNAME = "staging"
CHECKPOINTS_DIRNAME = "checkpoints"


@dataclass(frozen=True)
class CheckpointMeta:
    """已发布检查点的元数据（与 meta.json 一一对应）。"""

    checkpoint_id: int
    round_id: int
    training_step: int
    ranks: list[int]
    created_at: float
    world_size: int

    def to_dict(self) -> dict:
        return {
            "checkpoint_id": self.checkpoint_id,
            "round_id": self.round_id,
            "training_step": self.training_step,
            "ranks": list(self.ranks),
            "world_size": self.world_size,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CheckpointMeta":
        return cls(
            checkpoint_id=int(data["checkpoint_id"]),
            round_id=int(data["round_id"]),
            training_step=int(data["training_step"]),
            ranks=[int(r) for r in data["ranks"]],
            world_size=int(data["world_size"]),
            created_at=float(data["created_at"]),
        )


class CheckpointFS:
    """检查点磁盘布局的薄封装；所有方法都是同步阻塞调用。

    调用方（store）负责把阻塞 I/O 放到锁外执行，避免拖慢报到与续租。
    """

    def __init__(self, data_dir: str | os.PathLike[str]) -> None:
        self.root = Path(data_dir)
        self.staging_root = self.root / STAGING_DIRNAME
        self.checkpoints_root = self.root / CHECKPOINTS_DIRNAME

    # ------------------------------------------------------------------ #
    # 启动期：建目录、清空暂存区、恢复已发布检查点
    # ------------------------------------------------------------------ #
    def ensure_dirs(self) -> None:
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.checkpoints_root.mkdir(parents=True, exist_ok=True)

    def purge_staging(self) -> None:
        """删除整个暂存区并重建。服务重启只恢复已发布检查点。"""
        if self.staging_root.exists():
            shutil.rmtree(self.staging_root)
        self.staging_root.mkdir(parents=True, exist_ok=True)

    def scan_published(self) -> list[CheckpointMeta]:
        """扫描 checkpoints/ 目录，加载所有可解析的已发布检查点元数据。

        缺少 meta.json 或解析失败的目录视为半成品（发布中途崩溃的残留），
        记录日志后跳过，不影响其他检查点。
        """
        metas: list[CheckpointMeta] = []
        if not self.checkpoints_root.exists():
            return metas
        for entry in sorted(self.checkpoints_root.iterdir()):
            if not entry.is_dir():
                continue
            meta_path = entry / META_FILENAME
            if not meta_path.is_file():
                logger.warning("跳过缺少 %s 的检查点目录: %s", META_FILENAME, entry)
                continue
            try:
                with meta_path.open("r", encoding="utf-8") as fh:
                    meta = CheckpointMeta.from_dict(json.load(fh))
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                logger.warning("跳过元数据损坏的检查点目录 %s: %s", entry, exc)
                continue
            # 元数据里的 id 必须与目录名一致，防止错配
            if entry.name != self._checkpoint_dirname(meta.checkpoint_id):
                logger.warning("跳过目录名与元数据 id 不一致的检查点: %s", entry)
                continue
            missing = [r for r in meta.ranks if not self.shard_path(meta.checkpoint_id, r).is_file()]
            if missing:
                logger.warning(
                    "检查点 %s 缺少分片 rank=%s，跳过", meta.checkpoint_id, missing
                )
                continue
            metas.append(meta)
        metas.sort(key=lambda m: m.checkpoint_id)
        return metas

    # ------------------------------------------------------------------ #
    # 暂存区：分片写盘
    # ------------------------------------------------------------------ #
    def staging_dir(self, round_id: int, training_step: int) -> Path:
        return self.staging_root / self._staging_dirname(round_id, training_step)

    def open_temp_shard(self, round_id: int, training_step: int) -> Path:
        """在暂存目录中创建一个唯一命名的空临时分片文件并返回其路径。

        调用方自行以 ``wb`` 打开写入、关闭后调用 :meth:`commit_shard`。
        """
        directory = self.staging_dir(round_id, training_step)
        directory.mkdir(parents=True, exist_ok=True)
        tmp_path = directory / f"tmp-{uuid.uuid4().hex}"
        tmp_path.touch(exist_ok=False)
        return tmp_path

    def commit_shard(self, round_id: int, training_step: int, rank: int, tmp_path: Path) -> Path:
        """把写好的临时分片原子改名为 rank-N；返回最终路径。"""
        target = self.staging_dir(round_id, training_step) / self._shard_filename(rank)
        os.replace(tmp_path, target)
        return target

    def remove_path(self, path: Path) -> None:
        """尽力删除一个临时文件/目录，失败只记录日志。"""
        try:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        except OSError as exc:  # pragma: no cover - 防御性日志
            logger.warning("删除 %s 失败: %s", path, exc)

    def remove_staging(self, round_id: int, training_step: int) -> None:
        self.remove_path(self.staging_dir(round_id, training_step))

    def staged_shards(self, round_id: int, training_step: int) -> list[int]:
        """列出暂存目录中已落盘（rank-N）的 rank。"""
        directory = self.staging_dir(round_id, training_step)
        if not directory.is_dir():
            return []
        ranks: list[int] = []
        for entry in directory.iterdir():
            if entry.is_file() and entry.name.startswith("rank-"):
                suffix = entry.name[len("rank-") :]
                if suffix.isdigit():
                    ranks.append(int(suffix))
        return sorted(ranks)

    # ------------------------------------------------------------------ #
    # 发布：暂存目录整体提升为不可变的已发布检查点
    # ------------------------------------------------------------------ #
    def promote(
        self,
        *,
        checkpoint_id: int,
        round_id: int,
        training_step: int,
        ranks: list[int],
        created_at: float,
    ) -> CheckpointMeta:
        """把暂存分片提升为已发布检查点。

        步骤：
          1. 逐分片 hard link 到目标目录（同盘原子且不重复占大块空间），
             跨设备退化为拷贝；
          2. ``meta.json`` 先写临时文件再 ``os.replace``，保证要么完整要么不存在；
          3. 校验目标分片齐全后返回元数据。

        任何一步失败都向上抛异常，由调用方决定回滚；此前已发布的检查点
        位于其他目录，不受影响。
        """
        source = self.staging_dir(round_id, training_step)
        target = self.root / CHECKPOINTS_DIRNAME / self._checkpoint_dirname(checkpoint_id)
        target.mkdir(parents=True, exist_ok=False)
        try:
            for rank in ranks:
                src_file = source / self._shard_filename(rank)
                dst_file = target / self._shard_filename(rank)
                try:
                    os.link(src_file, dst_file)
                except OSError:
                    # 跨文件系统等场景：退化为拷贝
                    shutil.copyfile(src_file, dst_file)

            meta = CheckpointMeta(
                checkpoint_id=checkpoint_id,
                round_id=round_id,
                training_step=training_step,
                ranks=list(ranks),
                created_at=created_at,
                world_size=len(ranks),
            )
            tmp_meta = target / f"tmp-{META_FILENAME}-{uuid.uuid4().hex}"
            with tmp_meta.open("w", encoding="utf-8") as fh:
                json.dump(meta.to_dict(), fh, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_meta, target / META_FILENAME)

            for rank in ranks:
                if not (target / self._shard_filename(rank)).is_file():
                    raise OSError(f"发布后校验缺少 rank-{rank} 分片")
            return meta
        except BaseException:
            # 发布失败：清掉半成品目标目录，已发布检查点与暂存区保持原样
            self.remove_path(target)
            raise

    def checkpoint_dir(self, checkpoint_id: int) -> Path:
        return self.checkpoints_root / self._checkpoint_dirname(checkpoint_id)

    def shard_path(self, checkpoint_id: int, rank: int) -> Path:
        return self.checkpoint_dir(checkpoint_id) / self._shard_filename(rank)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _staging_dirname(round_id: int, training_step: int) -> str:
        return f"round-{round_id}-step-{training_step}"

    @staticmethod
    def _checkpoint_dirname(checkpoint_id: int) -> str:
        return f"checkpoint-{checkpoint_id}"

    @staticmethod
    def _shard_filename(rank: int) -> str:
        return f"rank-{rank}"
