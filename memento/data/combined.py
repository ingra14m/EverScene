import random

from torch.utils.data import IterableDataset, get_worker_info


class WeightedInterleave(IterableDataset):
    """Interleave several (infinite) IterableDatasets by sampling weights.

    Every component must yield the same per-sample structure / tensor shapes so the
    default collate can stack a mixed batch.
    """

    def __init__(self, datasets: list, weights: list[float], seed: int = 0) -> None:
        super().__init__()
        assert len(datasets) == len(weights) and len(datasets) > 0
        self.datasets = datasets
        total = float(sum(weights))
        self.weights = [w / total for w in weights]
        self.seed = seed

    def __iter__(self):
        from .datasets.dl3dv import _dist_rank_world

        rank, _ = _dist_rank_world()
        wid = get_worker_info().id if get_worker_info() else 0
        # Include rank so different ranks pick different components per step; a
        # rank-independent RNG would make every rank draw the same source each step.
        rng = random.Random(self.seed + 1000 * rank + wid)
        iters = [iter(d) for d in self.datasets]
        alive = list(range(len(iters)))          # component indices still producing data
        while alive:
            i = rng.choices(alive, weights=[self.weights[j] for j in alive], k=1)[0]
            try:
                item = next(iters[i])
            except StopIteration:
                # Component exhausted (finite epoch) OR empty for this rank/worker shard. Re-create
                # once; if it is STILL immediately empty (small dataset with no shard on this
                # worker), DROP it from the pool. A bare `yield next(...)` here would let the
                # StopIteration escape the generator -> PEP-479 RuntimeError. If every component
                # drains, end cleanly (the train loop re-creates the loader).
                iters[i] = iter(self.datasets[i])
                try:
                    item = next(iters[i])
                except StopIteration:
                    alive.remove(i)
                    # Loud, not silent: a dropped component skews the effective mix for the rest
                    # of this worker's life.
                    print(f"[interleave] rank={rank} worker={wid}: component {i} "
                          f"(weight {self.weights[i]:.2f}) empty after re-create; dropped from "
                          f"the mix — surviving components: {alive}", flush=True)
                    continue
            yield item
