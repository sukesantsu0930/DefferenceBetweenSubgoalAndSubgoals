from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Transition:
    s: np.ndarray
    c: Optional[np.ndarray]  # Deprecated: use c_uni or c_multi instead
    c_uni: Optional[np.ndarray]  # Unimodal goal (single-mode target state)
    c_multi: Optional[
        np.ndarray
    ]  # Multimodal goal (sampled from multimodal distribution)
    a_self: np.ndarray
    a_opp: np.ndarray  # shape [n_predators]
    s_next: np.ndarray
    r: float
    done: bool


class ReplayBuffer:
    """
    Simple circular replay buffer D with capacity N.

    Phase 1:
        store (s_t, a_t^self, a_t^opp, s_{t+1}, r_t)
        (c is None)
    Phase 2:
        store (s_t, c_t, a_t^self, a_t^opp, s_{t+1}, r_t)
    """

    def __init__(self, capacity: int = 5000):
        self.capacity = capacity
        self.storage = [None] * capacity
        self.idx = 0
        self.size = 0

    def add(
        self,
        s: np.ndarray,
        a_self: np.ndarray,
        a_opp: np.ndarray,
        s_next: np.ndarray,
        r: float,
        done: bool,
        c: Optional[np.ndarray] = None,
        c_uni: Optional[np.ndarray] = None,
        c_multi: Optional[np.ndarray] = None,
    ) -> None:
        self.storage[self.idx] = Transition(
            s=s,
            c=c,  # For backward compatibility
            c_uni=c_uni,
            c_multi=c_multi,
            a_self=a_self,
            a_opp=a_opp,
            s_next=s_next,
            r=r,
            done=done,
        )
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        assert self.size > 0, "ReplayBuffer is empty"
        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = [self.storage[i] for i in idxs]
        # Pad c with zeros if None
        has_c = any(b.c is not None for b in batch)
        s = np.stack([b.s for b in batch], axis=0)
        a_self = np.stack([b.a_self for b in batch], axis=0)
        a_opp = np.stack([b.a_opp for b in batch], axis=0)
        s_next = np.stack([b.s_next for b in batch], axis=0)
        r = np.array([b.r for b in batch], dtype=np.float32)
        done = np.array([b.done for b in batch], dtype=np.float32)
        if has_c:
            c = np.stack(
                [
                    (
                        b.c
                        if b.c is not None
                        else np.zeros_like(batch[0].c, dtype=np.float32)
                    )
                    for b in batch
                ],
                axis=0,
            )
        else:
            c = None
        return s, c, a_self, a_opp, s_next, r, done

    def sample_goal_trajectories(
        self,
        batch_size: int,
        history_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a batch of trajectory prefixes for GoalNet training.

        For each sampled transition index t with a non-None c_t, we construct
        a variable-length history consisting of transitions
            (s_{t-L}, a_opp_{t-L}), ..., (s_{t-1}, a_opp_{t-1})
        where L <= history_len and we stop when we hit an episode boundary
        (a transition with done=True) in the past.

        Returns:
            states_seq:      [B, T_max, state_dim]  (left-padded with zeros)
            opp_actions_seq: [B, T_max] int64      (left-padded with zeros)
            lengths:         [B] lengths per sequence (<= T_max)
            targets_c:       [B, latent_dim] rollout-based target c_t for each sequence
        """
        assert self.size > 0, "ReplayBuffer is empty"
        sequences_s = []
        sequences_a_opp = []
        targets_c = []

        # Try more indices than strictly necessary to cope with early steps
        # that may not have any usable history (e.g., just after reset).
        max_trials = batch_size * 10
        trials = 0
        while len(sequences_s) < batch_size and trials < max_trials:
            trials += 1
            idx = np.random.randint(0, self.size)
            tr = self.storage[idx]
            if tr is None:
                continue
            # Use c_multi if available, otherwise c_uni, otherwise c (backward compatibility)
            target_c = None
            if tr.c_multi is not None:
                target_c = tr.c_multi
            elif tr.c_uni is not None:
                target_c = tr.c_uni
            elif tr.c is not None:
                target_c = tr.c
            if target_c is None:
                continue

            # Build history from idx-1 backwards until episode boundary or history_len.
            hist = []
            steps_back = 0
            cur = (idx - 1 + self.capacity) % self.capacity
            while steps_back < history_len and steps_back < self.size:
                prev = self.storage[cur]
                if prev is None:
                    break
                # Stop at episode boundary: we do not cross transitions where done=True.
                if prev.done:
                    break
                hist.append(prev)
                steps_back += 1
                cur = (cur - 1 + self.capacity) % self.capacity

            if not hist:
                # No usable history for this index; skip.
                continue

            hist = hist[::-1]  # chronological order
            states_seq = np.stack([h.s for h in hist], axis=0)  # [T, state_dim]
            # a_opp is stored as array of shape [1]; take scalar index.
            opp_actions_seq = np.stack([h.a_opp for h in hist], axis=0).astype(
                np.int64
            )  # [T, n_predators]

            sequences_s.append(states_seq)
            sequences_a_opp.append(opp_actions_seq)
            targets_c.append(target_c.astype(np.float32))

        if not sequences_s:
            raise RuntimeError(
                "Unable to sample any goal trajectories from replay buffer."
            )

        # Pad sequences on the left to the same length.
        lengths = np.array([len(seq) for seq in sequences_s], dtype=np.int64)
        T_max = int(lengths.max())
        B = len(sequences_s)

        state_dim = sequences_s[0].shape[-1]
        n_pred = sequences_a_opp[0].shape[-1]
        states_padded = np.zeros((B, T_max, state_dim), dtype=np.float32)
        opp_actions_padded = np.zeros((B, T_max, n_pred), dtype=np.int64)

        for i, (seq_s, seq_a) in enumerate(zip(sequences_s, sequences_a_opp)):
            L = len(seq_s)
            states_padded[i, -L:, :] = seq_s
            opp_actions_padded[i, -L:, :] = seq_a

        targets_c_arr = np.stack(targets_c, axis=0)  # [B, latent_dim]

        return states_padded, opp_actions_padded, lengths, targets_c_arr

    def __len__(self) -> int:  # pragma: no cover - trivial
        return self.size
