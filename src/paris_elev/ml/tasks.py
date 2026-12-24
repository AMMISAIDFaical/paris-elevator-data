"""The prediction tasks. One registered model per task."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    target: str
    horizon: int                 # hours of future the target looks at
    registered_model: str
    primary_metrics: tuple[str, ...]   # model selection: compared in this order
    only_working: bool           # rows restricted to equipment working now
    description: str


STATUS = Task(
    name="status",
    target="y_state",
    horizon=6,
    registered_model="paris-elev-status-6h",
    primary_metrics=("change_accuracy", "balanced_accuracy"),
    only_working=False,
    description="Is the equipment down in 6 hours?",
)

ONSET = Task(
    name="onset",
    target="y_onset",
    horizon=12,
    registered_model="paris-elev-onset-12h",
    primary_metrics=("pr_auc", "roc_auc"),
    only_working=True,
    description="Will a working equipment fail within the next 12 hours?",
)

TASKS: dict[str, Task] = {t.name: t for t in (STATUS, ONSET)}
