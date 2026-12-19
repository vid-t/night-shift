"""Wall-clock scheduling. A synchronized wave takes as long as its slowest worker."""
import math
from dataclasses import dataclass

HOUR = 3600
BLOCKS = (("main", 0), ("main", 1), ("curve", 0), ("main", 2))
# (fit, all offsets, primary), in the pinned recording order
SIZES = ((2972, 2478, 1638), (3724, 408, 258), (3445, 1242, 732), (3625, 600, 360),
         (3664, 948, 768), (3493, 1008, 528), (3053, 3000, 2100))


def ceiling(hourly, extras, budget):
    if not all(map(math.isfinite, (hourly, extras, budget))) or not (hourly > 0 and 0 < extras < budget <= 100):
        raise ValueError("require a positive price and reserve, and a budget at most $100")
    return HOUR * min(16, 86.40 / hourly, (budget - extras) / hourly)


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
        return 4 * rows * self.step + 5 * 64 * self.monitor + self.overhead

    def fold(self, i):
        train, held, primary = SIZES[i]
        return self.fit(train) + (held + 3 * primary) * self.score

    @property
    def waves(self):
        order = sorted(range(7), key=self.fold, reverse=True)
        return batches(order, self.workers)

    @property
    def block(self):
        return 1.25 * sum(self.fold(w[0]) for w in self.waves)

    @property
    def finals(self):
        return 1.25 * math.ceil(3 / self.workers) * self.fit(3850)

    @property
    def evaluation(self):
        return 1.25 * (math.ceil(3 / self.workers) * (2 * self.overhead + 5 * (1092 + 1536) * self.score)
                       + self.transfer)

    def tier(self, setup, paid_limit):
        available = min(9.5 * HOUR, paid_limit - HOUR - setup - max(4 * HOUR, self.finals + self.evaluation))
        if 0 <= setup <= 1.5 * HOUR:
            for n in (4, 3, 2):
                if n * self.block <= available:
                    return 3 + 7 * n
        return 0
