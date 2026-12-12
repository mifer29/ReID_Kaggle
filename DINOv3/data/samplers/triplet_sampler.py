import copy
import random
from collections import defaultdict

import numpy as np
from torch.utils.data.sampler import Sampler


class RandomIdentitySampler(Sampler):
    """PK sampler (same logic as the PAT code): every batch holds
    P = batch_size // num_instances identities x K = num_instances images.
    Identities with fewer than K images are sampled with replacement.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        assert self.num_pids_per_batch >= 2, "need at least 2 identities per batch for the triplet loss"
        self.index_dic = defaultdict(list)
        for index, item in enumerate(self.data_source):
            self.index_dic[item[1]].append(index)
        self.pids = list(self.index_dic.keys())

        # estimated number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            num = max(len(self.index_dic[pid]), self.num_instances)
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(int(idx))
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []
        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
        return iter(final_idxs)

    def __len__(self):
        return self.length

    def _slots(self, pid):
        """This identity's K-image slots for one epoch (same rule as __iter__)."""
        idxs = list(self.index_dic[pid])
        if len(idxs) < self.num_instances:
            idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
        random.shuffle(idxs)
        k = self.num_instances
        return [[int(i) for i in idxs[j:j + k]] for j in range(0, len(idxs) - k + 1, k)]


class CrossDirectionSampler(Sampler):
    """PK sampler that makes opposite-direction positives appear in the batches.

    Direction of an image: camera == cross_cam (c004, the query direction) or not.
    * Identities with images from BOTH directions ("cross identities", e.g. 169 of the 479 UrbAM train
      objects): every K-image slot holds K/2 images from each direction (drawn without replacement while
      possible), and they get `repeat` times as many slots per epoch as their size alone would give.
    * All other identities: exactly as RandomIdentitySampler.
    A batch never holds the same identity twice.
    """

    def __init__(self, data_source, batch_size, num_instances, cross_cam=4, repeat=3):
        if num_instances % 2:
            raise ValueError("CrossDirectionSampler needs an even DATALOADER.NUM_INSTANCE")
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.half = num_instances // 2
        self.num_pids_per_batch = batch_size // num_instances
        assert self.num_pids_per_batch >= 2, "need at least 2 identities per batch for the triplet loss"
        self.repeat = max(1, int(repeat))
        by_dir = defaultdict(lambda: ([], []))
        for index, item in enumerate(data_source):
            by_dir[item[1]][1 if int(item[2]) == int(cross_cam) else 0].append(index)
        self.by_dir = dict(by_dir)
        self.pids = list(self.by_dir.keys())
        self.cross_pids = [p for p, (a, b) in self.by_dir.items() if a and b]
        self.length = sum(self._n_slots(p) * self.num_instances for p in self.pids)

    def _n_slots(self, pid):
        a, b = self.by_dir[pid]
        if a and b:
            return self.repeat * max(1, min(len(a), len(b)) // self.half)
        n = max(len(a) + len(b), self.num_instances)
        return n // self.num_instances

    @staticmethod
    def _stream(idxs):
        """Endless shuffled passes over idxs."""
        while True:
            pool = list(idxs)
            random.shuffle(pool)
            for i in pool:
                yield int(i)

    def _slots(self, pid):
        a, b = self.by_dir[pid]
        if a and b:
            sa, sb = self._stream(a), self._stream(b)
            return [[next(sa) for _ in range(self.half)] + [next(sb) for _ in range(self.half)]
                    for _ in range(self._n_slots(pid))]
        idxs = a + b
        if len(idxs) < self.num_instances:
            idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
        idxs = list(idxs)
        random.shuffle(idxs)
        k = self.num_instances
        return [[int(i) for i in idxs[j:j + k]] for j in range(0, len(idxs) - k + 1, k)]

    def __iter__(self):
        slots = {pid: self._slots(pid) for pid in self.pids}
        avai_pids = [p for p in self.pids if slots[p]]
        final_idxs = []
        while len(avai_pids) >= self.num_pids_per_batch:
            # weight by remaining slots so upsampled identities are spread over the whole epoch
            weights = np.array([len(slots[p]) for p in avai_pids], dtype=np.float64)
            chosen = np.random.choice(len(avai_pids), size=self.num_pids_per_batch, replace=False,
                                      p=weights / weights.sum())
            selected = [avai_pids[i] for i in chosen]
            for pid in selected:
                final_idxs.extend(slots[pid].pop())
                if not slots[pid]:
                    avai_pids.remove(pid)
        return iter(final_idxs)

    def __len__(self):
        return self.length


class ClassBatchSampler(Sampler):
    """Single-class PK batches on top of RandomIdentitySampler or CrossDirectionSampler.

    The base sampler decides each identity's K-image slots (incl. the cross-direction upsampling); this one
    builds every batch from P identities of ONE class: the class is drawn with probability proportional to its
    remaining slots, then P of its identities (weighted by their remaining slots). A class with fewer than P
    identities left stops contributing. Yields a flat index list in batch order (batch_size = P * K).
    """

    def __init__(self, base, pid_classes, batch_size):
        self.base = base
        self.P, self.K = base.num_pids_per_batch, base.num_instances
        if self.P * self.K != batch_size:
            raise ValueError("DATALOADER.CLASS_BATCHES needs SOLVER.IMS_PER_BATCH divisible by NUM_INSTANCE")
        self.pid_classes = pid_classes
        self.classes = sorted({pid_classes[p] for p in base.pids}, key=str)
        self.length = base.length

    def class_counts(self):
        """class -> number of identities."""
        out = defaultdict(int)
        for p in self.base.pids:
            out[self.pid_classes[p]] += 1
        return dict(out)

    def __iter__(self):
        slots = {pid: self.base._slots(pid) for pid in self.base.pids}
        by_cls = defaultdict(list)
        for p in self.base.pids:
            if slots[p]:
                by_cls[self.pid_classes[p]].append(p)
        final_idxs = []
        while True:
            ok = [c for c, ps in by_cls.items() if len(ps) >= self.P]
            if not ok:
                break
            w = np.array([sum(len(slots[p]) for p in by_cls[c]) for c in ok], dtype=np.float64)
            pids = by_cls[ok[np.random.choice(len(ok), p=w / w.sum())]]
            pw = np.array([len(slots[p]) for p in pids], dtype=np.float64)
            for i in sorted(np.random.choice(len(pids), size=self.P, replace=False, p=pw / pw.sum()),
                            reverse=True):
                pid = pids[i]
                final_idxs.extend(slots[pid].pop())
                if not slots[pid]:
                    pids.pop(i)
        return iter(final_idxs)

    def __len__(self):
        return self.length
