"""Wall-clock scheduling. A synchronized wave takes as long as its slowest worker."""
import math
from dataclasses import dataclass

from v2_data import load_pins

HOUR = 3600
BLOCKS = (("main", 0), ("main", 1), ("curve", 0), ("main", 2))
PINS = load_pins()
FOLDS = PINS["folds"]
PILOT = next(f for f in FOLDS if f["name"] == PINS["pilot"]["fold"])
PILOT_FORWARDS = PILOT["n_eval"] + 3 * PILOT["matched_n"]
ROWS = {split: PINS["source_files"][f"opentslm/{split}.jsonl"]["n"] for split in ("train", "validation", "test")}
MAX_COMPUTE_USD = 86.40


def ceiling(hourly, extras, budget):
    if not all(map(math.isfinite, (hourly, extras, budget))) or not (hourly > 0 and 0 < extras < budget <= 100):
        raise ValueError("require a positive price and reserve, and a budget at most $100")
    return HOUR * min(16, MAX_COMPUTE_USD / hourly, (budget - extras) / hourly)


def batches(items, workers):
    return [items[i:i + workers] for i in range(0, len(items), workers)]


@dataclass(frozen=True)
class Forecast:
    workers: int
    step: float
    score: float
    overhead: float
    monitor: float
    transfer: float

    def __post_init__(self):
        if not 1 <= self.workers <= 7 or not all(math.isfinite(x) and x > 0 for x in vars(self).values()):
            raise ValueError("invalid timing measurement")

    def fit(self, rows):
        return 4 * rows * self.step + 5 * PINS["monitor_rows"] * self.monitor + self.overhead

    def fold(self, i):
        fold = FOLDS[i]
        return self.fit(fold["n_train"]) + (fold["n_eval"] + 3 * fold["matched_n"]) * self.score

    @property
    def waves(self):
        order = sorted(range(len(FOLDS)), key=self.fold, reverse=True)
        return batches(order, self.workers)

    @property
    def block(self):
        return 1.25 * sum(self.fold(w[0]) for w in self.waves)

    @property
    def finals(self):
        return 1.25 * math.ceil(3 / self.workers) * self.fit(ROWS["train"])

    @property
    def evaluation(self):
        return 1.25 * (math.ceil(3 / self.workers) * (2 * self.overhead + 5 * (ROWS["validation"] + ROWS["test"]) * self.score)
                       + self.transfer)

    def tier(self, setup, paid_limit):
        available = min(9.5 * HOUR, paid_limit - HOUR - setup - max(4 * HOUR, self.finals + self.evaluation))
        if 0 <= setup <= 1.5 * HOUR:
            for n in (4, 3, 2):
                if n * self.block <= available:
                    return 3 + 7 * n
        return 0
