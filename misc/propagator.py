"""Finite object extension and zero-extended optical propagation."""

import torch
import torch.nn.functional as F
from scipy.fft import next_fast_len
from torch.fft import fftn, ifftn, fftshift, ifftshift


class ObjectBoundary:
    """All modes share one physical grid. Only DEFAULT fits the margins."""

    def __init__(self, shape, padding, mode, device):
        if mode not in ("DEFAULT", "ZERO", "REFLECT", "REPEAT"):
            raise ValueError(f"Unknown boundary mode: {mode}")
        if any(p < 0 or p % 2 for p in padding):
            raise ValueError("Total padding on each axis must be nonnegative and even")
        self.mode = mode
        self.full_shape = tuple(n + p for n, p in zip(shape, padding))
        self.center = tuple(slice(p // 2, p // 2 + n) for n, p in zip(shape, padding))
        self.inr_shape = self.full_shape if mode == "DEFAULT" else tuple(shape)
        self.pad = tuple(p // 2 for p in reversed(padding) for _ in range(2))
        self.indices = []
        if mode in ("DEFAULT", "ZERO"):
            return

        # Precompute the extension, including multiple wraps and singleton axes.
        for axis, (n, p) in enumerate(zip(shape, padding)):
            if p == 0:
                continue
            i = torch.arange(-p // 2, n + p // 2, device=device)
            if mode == "REPEAT" or n == 1:
                i = i.remainder(n)
            else:
                i = (n - 1) - (i.remainder(2 * (n - 1)) - (n - 1)).abs()
            self.indices.append((axis, i))

    def inr_grid(self, grid):
        """Keep the physical coordinates of the center identical across modes."""
        return grid if self.mode == "DEFAULT" else grid[self.center]

    def measured(self, inr):
        return inr[self.center] if self.mode == "DEFAULT" else inr

    def extend(self, inr):
        if self.mode == "ZERO":
            return F.pad(inr, self.pad)
        for axis, indices in self.indices:
            inr = inr.index_select(axis, indices)
        return inr


class PhysicalPropagator:
    """Convolve an already extended object and return the same spatial extent."""

    def __init__(self, psf: torch.Tensor, obj_shape: tuple, psf_shape: tuple, compact=False):
        self.obj_shape = tuple(obj_shape)
        self.compact = compact
        if tuple(psf_shape) != tuple(psf.shape):
            raise ValueError("Expected the PSF to be resized to psf_shape before propagation")
        if not compact:
            # Align both origins at floor(fft_length / 2), even for mixed parity.
            self.fft_shape = tuple(n + k for n, k in zip(obj_shape, psf.shape))
            self.obj_pad = self._center_pad(obj_shape)
            self.output_region = tuple(
                slice(left, left + n) for left, n in zip(self.obj_pad[-2::-2], obj_shape)
            )
        self.otf = self.psf2otf(psf)

    def _center_pad(self, shape):
        pad = []
        for m, n in zip(reversed(self.fft_shape), reversed(shape)):
            left = m // 2 - n // 2
            pad.extend((left, m - n - left))
        return tuple(pad)

    def psf2otf(self, psf: torch.Tensor) -> torch.Tensor:
        """Build the OTF on the grid used for propagation."""
        if self.compact:
            # Only offsets -(n-1) through n-1 can connect object and output.
            support, output, lengths = [], [], []
            for n, k in zip(self.obj_shape, psf.shape):
                center = k // 2
                radius = min(center, n - 1)
                support.append(slice(center - radius, center + n))
                # A period >= n+radius keeps wraparound outside the output.
                output.append(slice(radius, radius + n))
                lengths.append(next_fast_len(n + radius, real=True))
            self.fft_shape = tuple(lengths)
            self.output_region = tuple(output)
            return torch.fft.rfftn(psf[tuple(support)], s=self.fft_shape)

        return fftshift(fftn(ifftshift(F.pad(psf, self._center_pad(psf.shape)))))

    def propagate(self, obj: torch.Tensor, y_max=1):
        if tuple(obj.shape) != self.obj_shape:
            raise ValueError(f"Expected extended object shape {self.obj_shape}, got {obj.shape}")
        if self.compact:
            spectrum = torch.fft.rfftn(obj, s=self.fft_shape)
            result = torch.fft.irfftn(spectrum * self.otf, s=self.fft_shape)
        else:
            spectrum = fftshift(fftn(ifftshift(F.pad(obj, self.obj_pad))))
            result = fftshift(ifftn(ifftshift(spectrum * self.otf))).real
        return result[self.output_region] / y_max
