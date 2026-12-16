"""Small sequential pipeline runner with stable, observable stage identifiers."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Generic, Protocol, TypeVar

ContextT = TypeVar("ContextT")


@dataclass(frozen=True)
class StageDefinition:
    id: str
    name: str
    description: str


class Stage(Protocol[ContextT]):
    definition: StageDefinition

    def run(self, context: ContextT) -> None:
        ...


@dataclass(frozen=True)
class FunctionStage(Generic[ContextT]):
    definition: StageDefinition
    function: Callable[[ContextT], None]

    def run(self, context: ContextT) -> None:
        self.function(context)


@dataclass(frozen=True)
class StageRun:
    stage_id: str
    name: str
    duration_seconds: float


@dataclass(frozen=True)
class PipelineReport:
    pipeline_name: str
    version: str
    success: bool
    completed: tuple[StageRun, ...] = field(default_factory=tuple)
    failed_stage_id: str | None = None
    error: str | None = None


class Pipeline(Generic[ContextT]):
    def __init__(
        self,
        name: str,
        version: str,
        stages: list[Stage[ContextT]],
        *,
        logger: logging.Logger | None = None,
    ):
        self.name = name
        self.version = version
        self.stages = tuple(stages)
        self.log = logger or logging.getLogger(__name__)
        self._validate_stage_ids()

    @property
    def stage_ids(self) -> tuple[str, ...]:
        return tuple(stage.definition.id for stage in self.stages)

    def run(self, context: ContextT) -> PipelineReport:
        completed: list[StageRun] = []
        total = len(self.stages)
        self.log.info("[%s %s] starting", self.name, self.version)
        for index, stage in enumerate(self.stages, start=1):
            definition = stage.definition
            self.log.info(
                "[%s %s/%d %s] %s",
                self.name,
                definition.id,
                total,
                definition.name,
                definition.description,
            )
            started = time.monotonic()
            try:
                stage.run(context)
            except Exception as exc:
                duration = time.monotonic() - started
                self.log.error(
                    "[%s %s/%d] failed after %.3fs: %s",
                    self.name,
                    definition.id,
                    total,
                    duration,
                    exc,
                )
                return PipelineReport(
                    pipeline_name=self.name,
                    version=self.version,
                    success=False,
                    completed=tuple(completed),
                    failed_stage_id=definition.id,
                    error=str(exc),
                )
            completed.append(StageRun(definition.id, definition.name, time.monotonic() - started))
        self.log.info("[%s %s] completed", self.name, self.version)
        return PipelineReport(self.name, self.version, True, tuple(completed))

    def _validate_stage_ids(self) -> None:
        values = self.stage_ids
        if len(values) != len(set(values)):
            raise ValueError(f"duplicate stage ids in {self.name}: {values}")
