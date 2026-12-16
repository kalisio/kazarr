"""Run a service as an ordered list of steps sharing a context.

A step is a function `step(ctx) -> None` that reads the context and completes
it. It is declared with the `step` decorator, which gives it:

- a label, logged with its duration (a string, or a function of the context
  when it depends on it, e.g. the type of grid). Without label, the step has
  no entry of its own in the logs: its duration counts in the previous step,
  or it logs its own sub-steps (e.g. one per variable);
- an optional condition (`when`), evaluated on the context just before the
  step: the step is skipped when it is false.

The runner checks before each step whether the request was cancelled (see
StepLoggerAndAborter). A step can log sub-steps itself with `ctx.log`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from src.utils.logging import StepLoggerAndAborter

C = TypeVar("C")


@dataclass(frozen=True)
class Step(Generic[C]):
    fn: Callable[[C], None]
    label: str | Callable[[C], str] | None
    when: Callable[[C], bool] | None = None

    def __call__(self, ctx: C) -> None:
        self.fn(ctx)

    @property
    def name(self) -> str:
        return self.fn.__name__

    def label_for(self, ctx: C) -> str | None:
        return self.label(ctx) if callable(self.label) else self.label


def step(
    label: str | Callable[[Any], str] | None = None,
    when: Callable[[Any], bool] | None = None,
):
    """Declare a pipeline step (label: its name in the logs, None for no entry
    of its own; when: condition to run it)."""

    def decorator(fn):
        return Step(fn, label, when)

    return decorator


def run_pipeline(steps: Sequence[Step[C]], ctx: C, log: StepLoggerAndAborter) -> C:
    """Run the steps in order on the context, logging the duration of each."""
    for current in steps:
        if current.when is not None and not current.when(ctx):
            continue
        label = current.label_for(ctx)
        if label is None:
            log.check_cancelled(step_name=current.name)
        else:
            log.step_start(label)
        current(ctx)
    log.end()
    return ctx
