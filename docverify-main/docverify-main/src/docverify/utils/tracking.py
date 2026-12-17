"""Experiment tracking: W&B when available, else local CSV + TensorBoard.

Same interface either way so training code never branches on backend.
"""

from __future__ import annotations

import csv
import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Union

from docverify.utils.logging import get_logger

logger = get_logger(__name__)


class Tracker(ABC):
    """Minimal experiment tracker interface."""

    @abstractmethod
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None: ...

    @abstractmethod
    def log_summary(self, metrics: Dict[str, Any]) -> None: ...

    @abstractmethod
    def log_artifact(self, path: Union[str, Path], name: Optional[str] = None) -> None: ...

    @abstractmethod
    def finish(self) -> None: ...

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, *args: Any) -> None:
        self.finish()


class NullTracker(Tracker):
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        pass

    def log_summary(self, metrics: Dict[str, Any]) -> None:
        pass

    def log_artifact(self, path: Union[str, Path], name: Optional[str] = None) -> None:
        pass

    def finish(self) -> None:
        pass


class LocalTracker(Tracker):
    """CSV metrics + optional TensorBoard scalars. Always available offline."""

    def __init__(
        self,
        run_dir: Union[str, Path],
        config: Optional[Dict[str, Any]] = None,
        run_name: str = "run",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.csv_path = self.run_dir / "metrics.csv"
        self.summary_path = self.run_dir / "summary.json"
        self._fieldnames: Optional[list] = None
        self._tb_writer = None
        self._step = 0

        if config is not None:
            with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, default=str)

        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb_writer = SummaryWriter(log_dir=str(self.run_dir / "tb"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("TensorBoard unavailable (%s); CSV-only logging.", exc)

        logger.info("Local tracker writing to %s", self.run_dir)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if step is None:
            step = self._step
            self._step += 1
        else:
            self._step = max(self._step, step + 1)

        row = {"step": step, "timestamp": time.time(), **metrics}
        write_header = not self.csv_path.exists()
        fieldnames = list(row.keys())
        if self._fieldnames is None:
            self._fieldnames = fieldnames
        # Extend columns if new keys appear
        for k in fieldnames:
            if k not in self._fieldnames:
                self._fieldnames.append(k)

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        if self._tb_writer is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._tb_writer.add_scalar(k, float(v), step)

    def log_summary(self, metrics: Dict[str, Any]) -> None:
        existing: Dict[str, Any] = {}
        if self.summary_path.exists():
            with open(self.summary_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing.update(metrics)
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, default=str)

    def log_artifact(self, path: Union[str, Path], name: Optional[str] = None) -> None:
        path = Path(path)
        dest_dir = self.run_dir / "artifacts"
        dest_dir.mkdir(exist_ok=True)
        dest = dest_dir / (name or path.name)
        if path.exists() and path.resolve() != dest.resolve():
            import shutil

            if path.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(path, dest)
            else:
                shutil.copy2(path, dest)

    def finish(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None


class WandbTracker(Tracker):
    """Weights & Biases backend. Requires WANDB_API_KEY or interactive login."""

    def __init__(
        self,
        project: str,
        config: Optional[Dict[str, Any]] = None,
        run_name: Optional[str] = None,
        entity: Optional[str] = None,
        local_fallback_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        import wandb

        self._wandb = wandb
        self._local: Optional[LocalTracker] = None
        if local_fallback_dir is not None:
            self._local = LocalTracker(local_fallback_dir, config=config, run_name=run_name or "run")

        self._run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=config or {},
            reinit=True,
        )
        logger.info("W&B run: %s / %s", project, self._run.name)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        payload = dict(metrics)
        if step is not None:
            self._wandb.log(payload, step=step)
        else:
            self._wandb.log(payload)
        if self._local is not None:
            self._local.log(metrics, step=step)

    def log_summary(self, metrics: Dict[str, Any]) -> None:
        for k, v in metrics.items():
            self._wandb.run.summary[k] = v
        if self._local is not None:
            self._local.log_summary(metrics)

    def log_artifact(self, path: Union[str, Path], name: Optional[str] = None) -> None:
        path = Path(path)
        art = self._wandb.Artifact(name or path.stem, type="file")
        if path.is_dir():
            art.add_dir(str(path))
        else:
            art.add_file(str(path))
        self._wandb.log_artifact(art)
        if self._local is not None:
            self._local.log_artifact(path, name=name)

    def finish(self) -> None:
        self._wandb.finish()
        if self._local is not None:
            self._local.finish()


def create_tracker(
    experiment_name: str,
    config: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
    artifacts_root: Optional[Union[str, Path]] = None,
    force_local: bool = False,
) -> Tracker:
    """Create a tracker. Prefer W&B when WANDB_API_KEY is set; else local CSV+TB.

    Missing WANDB_API_KEY prints a clear message and continues offline.
    """
    artifacts_root = Path(
        artifacts_root
        or os.environ.get("DOCVERIFY_ARTIFACTS_ROOT", "artifacts")
    )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_name = (run_name or experiment_name).replace(" ", "_")
    run_dir = artifacts_root / "logs" / experiment_name / f"{safe_name}_{stamp}"

    api_key = os.environ.get("WANDB_API_KEY", "").strip()
    mode = os.environ.get("WANDB_MODE", "").strip().lower()

    if force_local or not api_key or mode in {"offline", "disabled", "dryrun"}:
        if not api_key and not force_local:
            logger.warning(
                "WANDB_API_KEY is not set. Falling back to local CSV + TensorBoard "
                "logging under %s. Set WANDB_API_KEY in the environment or .env "
                "to enable Weights & Biases.",
                run_dir,
            )
        return LocalTracker(run_dir, config=config, run_name=safe_name)

    try:
        project = os.environ.get("WANDB_PROJECT", "docverify")
        entity = os.environ.get("WANDB_ENTITY") or None
        return WandbTracker(
            project=project,
            config=config,
            run_name=safe_name,
            entity=entity,
            local_fallback_dir=run_dir,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "W&B init failed (%s). Falling back to local tracker. "
            "Check WANDB_API_KEY and network access.",
            exc,
        )
        return LocalTracker(run_dir, config=config, run_name=safe_name)
