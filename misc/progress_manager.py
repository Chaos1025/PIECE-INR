"""
ProgressManager: Unified progress-bar manager for multi-GPU block-wise processing.
"""

from tqdm import tqdm
from typing import Dict
import threading


class ProgressManager:
    """Unified progress-bar manager on the main process.

    Manages console progress bars across all active GPUs:
    - One cumulative block progress bar per GPU
    - One per-block iteration progress bar per GPU (refreshed as blocks advance)
    """

    def __init__(self):
        self.gpu_pbars: Dict[int, tqdm] = {}  # Per-GPU cumulative block progress bar
        self.block_pbars: Dict[int, tqdm] = {}  # Per-GPU active block iteration progress bar
        self.block_counts: Dict[int, int] = {}  # Number of started blocks per GPU
        self.total_blocks: Dict[int, int] = {}  # Total assigned blocks per GPU
        # Track active (block_id, phase) per GPU to ignore stale progress updates
        self.current_block: Dict[int, tuple] = {}  # gpu_id -> (block_id, phase)
        self._lock = threading.Lock()

    def create_gpu_progress(self, gpu_id: int, total_blocks: int):
        """Create block-level and iteration-level progress bars for a GPU.

        Args:
            gpu_id: GPU device index
            total_blocks: Total number of blocks assigned to this GPU
        """
        with self._lock:
            self.block_counts[gpu_id] = 0
            self.total_blocks[gpu_id] = total_blocks
            self.current_block[gpu_id] = (None, None)

            # Block progress bar (position=0, 2, 4...)
            self.gpu_pbars[gpu_id] = tqdm(
                total=total_blocks,
                desc=f"GPU {gpu_id}",
                position=gpu_id * 2,
                leave=True,
                colour="cyan",
                ascii=True,
            )

            # Per-block iteration progress bar (position=1, 3, 5...)
            self.block_pbars[gpu_id] = tqdm(desc="Block -", position=gpu_id * 2 + 1, leave=False)

    def start_block(self, gpu_id: int, block_id: int, total_iter: int, phase: str):
        """Start tracking a new block ('pretrain' or 'train' phase).

        Args:
            gpu_id: GPU device index
            block_id: Linear block index
            total_iter: Total iterations in this phase
            phase: Phase name ('pretrain' or 'train')
        """
        with self._lock:
            self.block_counts[gpu_id] += 1
            self.gpu_pbars[gpu_id].update(1)

            self.current_block[gpu_id] = (block_id, phase)

            pbar = self.block_pbars[gpu_id]
            pbar.reset(total=total_iter)
            pbar.n = 0
            pbar.set_description(f"Block {block_id} ({phase})")

    def switch_phase(self, gpu_id: int, block_id: int, total_iter: int, new_phase: str):
        """Switch phase for the active block (pretrain -> train).

        Args:
            gpu_id: GPU device index
            block_id: Linear block index
            total_iter: Total iterations in the new phase
            new_phase: New phase name ('train')
        """
        with self._lock:
            old_block_id, _ = self.current_block.get(gpu_id, (block_id, None))
            self.current_block[gpu_id] = (old_block_id, new_phase)

            pbar = self.block_pbars[gpu_id]
            pbar.reset(total=total_iter)
            pbar.n = 0
            pbar.set_description(f"Block {block_id} ({new_phase})")

    def update_iter_progress(
        self, gpu_id: int, block_id: int, phase: str, step: int, total: int, desc: str = ""
    ):
        """Update iteration progress for the active block if it matches current state.

        Args:
            gpu_id: GPU device index
            block_id: Linear block index
            phase: Phase name ('pretrain' or 'train')
            step: Current iteration step
            total: Total iteration count
            desc: Status summary string (e.g., loss values)
        """
        with self._lock:
            current = self.current_block.get(gpu_id)
            if current is None:
                return

            current_block_id, current_phase = current
            # Skip delayed updates from a previous block or phase
            if current_block_id != block_id or current_phase != phase:
                return

            if gpu_id in self.block_pbars:
                pbar = self.block_pbars[gpu_id]
                pbar.n = step
                pbar.total = total
                pbar.refresh()
                if desc:
                    pbar.set_description(f"Block {block_id} ({phase}): {desc}")

    def close(self):
        """Close all progress bars."""
        for pbar in self.block_pbars.values():
            try:
                pbar.close()
            except Exception:
                pass
        for pbar in self.gpu_pbars.values():
            try:
                pbar.close()
            except Exception:
                pass
