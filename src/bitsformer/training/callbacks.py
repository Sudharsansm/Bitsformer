"""Hooks that run during training, in the style of Keras callbacks.

    Trainer(..., callbacks=[EarlyStopping(patience=3), CSVLogger("log.csv")])
    ai.learn(data, callbacks=[...])"""
from __future__ import annotations

import csv


class Callback:
    """Override any of these. Set ``trainer.stop = True`` to end training."""

    def on_start(self, trainer): ...

    def on_log(self, trainer, entry: dict): ...          # every logging_steps

    def on_evaluate(self, trainer, result: dict): ...    # every eval_steps

    def on_end(self, trainer): ...


class EarlyStopping(Callback):
    """Stop when ``monitor`` has not improved for ``patience`` checks, and bring back the best weights.

    monitor: "val_loss" (needs eval data and eval_steps) or "loss" (the training loss)."""

    def __init__(self, monitor: str = "val_loss", patience: int = 3, min_delta: float = 0.0,
                 restore_best: bool = True):
        self.monitor, self.patience, self.min_delta, self.restore_best = monitor, patience, min_delta, restore_best

    def on_start(self, trainer):
        self.best, self.waited, self.weights, self.seen = float("inf"), 0, None, False

    def _check(self, trainer, values):
        if self.monitor not in values:
            return
        self.seen = True
        if values[self.monitor] < self.best - self.min_delta:
            self.best, self.waited = values[self.monitor], 0
            if self.restore_best:
                self.weights = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
        else:
            self.waited += 1
            trainer.stop = trainer.stop or self.waited >= self.patience

    def on_log(self, trainer, entry):
        self._check(trainer, entry)

    def on_evaluate(self, trainer, result):
        self._check(trainer, result)

    def on_end(self, trainer):
        if not self.seen:
            print(f"EarlyStopping: {self.monitor!r} was never reported, so it did nothing")
        if self.weights is not None:
            trainer.model.load_state_dict(self.weights)


class CSVLogger(Callback):
    """One row per log or evaluation: step, name, value."""

    def __init__(self, path: str):
        self.path = path

    def on_start(self, trainer):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "name", "value"])

    def _write(self, step, values):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([step, k, v] for k, v in values.items() if k != "step")

    def on_log(self, trainer, entry):
        self._write(trainer.step, entry)

    def on_evaluate(self, trainer, result):
        self._write(trainer.step, result)


class TensorBoard(Callback):
    """Curves for TensorBoard. Needs ``pip install tensorboard``."""

    def __init__(self, folder: str = "runs"):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise ImportError("TensorBoard(...) needs: pip install tensorboard") from error
        self._make, self.folder, self.writer = SummaryWriter, folder, None

    def on_start(self, trainer):
        self.writer = self._make(self.folder)

    def _write(self, step, values):
        for name, value in values.items():
            if name != "step" and isinstance(value, (int, float)):
                self.writer.add_scalar(name, value, step)

    def on_log(self, trainer, entry):
        self._write(trainer.step, entry)

    def on_evaluate(self, trainer, result):
        self._write(trainer.step, result)

    def on_end(self, trainer):
        self.writer.close()
