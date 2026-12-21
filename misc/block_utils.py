import torch
import numpy as np
import torch.nn as nn
from typing import Union

from misc.block_layout import LateralBlockLayout


def _effective_lateral_params(height: int, width: int, lateral_view: int, lateral_overlap: int):
    eff_view = min(lateral_view, height, width)
    if eff_view < lateral_view:
        if eff_view <= 1:
            eff_overlap = 0
        else:
            eff_overlap = min(max(1, lateral_overlap), eff_view - 1)
    else:
        eff_overlap = lateral_overlap
    return eff_view, eff_overlap


class Block_Scheduler(nn.Module):
    """Scheduler for block-wise reconstruction"""

    TOP_EDGE = 1
    BOTTOM_EDGE = 2
    LEFT_EDGE = 4
    RIGHT_EDGE = 8

    def __init__(
        self,
        whole_stack: np.array,
        axial_view: int,
        lateral_view: int,
        lateral_overlap: int,
        mask_mode: str = "smooth",
    ):
        """
        whole_stack: whole measurement stack, corresponding to the area for reconstruction
        axial_view: axial view size for a single reconstruction block, in stack domain
        lateral_view: lateral view size for a single reconstruction block, in stack domain
        lateral_overlap: overlap size between adjacent blocks, in stack domain
        mask_mode: mask mode for the overlap region, "smooth" or "steep"

        """
        super(Block_Scheduler, self).__init__()
        if whole_stack.ndim != 3:
            raise ValueError("whole_stack must be a 3D array with shape (Z, H, W)")
        d, h, w = whole_stack.shape
        eff_view, eff_overlap = _effective_lateral_params(h, w, lateral_view, lateral_overlap)
        self.layout = LateralBlockLayout.build(
            h,
            w,
            eff_view,
            eff_overlap,
        )
        self.stack = whole_stack.astype(np.float32) / whole_stack.max()
        self.mask_mode = mask_mode
        self.axial_view = whole_stack.shape[0] if axial_view > whole_stack.shape[0] else axial_view
        self.lateral_view = eff_view
        self.requested_lateral_overlap = lateral_overlap
        self.lateral_overlap = self.layout.preferred_overlap
        self.step_size = self.lateral_view - self.lateral_overlap
        self.row_starts = self.layout.row_starts
        self.col_starts = self.layout.col_starts
        self.height_block_num, self.width_block_num = self.layout.grid_shape
        self.layout_signature = self.layout.layout_signature
        self.is_nominal_uniform_layout = self.layout.is_nominal_uniform_layout

        self.rec_stack = np.zeros_like(whole_stack, np.float32)
        self.weight_sum = np.zeros_like(whole_stack, np.float32)

    def _validate_block_index(self, row_index: int, col_index: int):
        if not 0 <= row_index < self.height_block_num:
            raise IndexError(
                "row_index {} outside [0, {})".format(
                    row_index,
                    self.height_block_num,
                )
            )
        if not 0 <= col_index < self.width_block_num:
            raise IndexError(
                "col_index {} outside [0, {})".format(
                    col_index,
                    self.width_block_num,
                )
            )

    def _block_region(self, row_index: int, col_index: int):
        self._validate_block_index(row_index, col_index)
        row_start = self.row_starts[row_index]
        col_start = self.col_starts[col_index]
        return (
            row_start,
            row_start + self.lateral_view,
            col_start,
            col_start + self.lateral_view,
        )

    def get_global_mask(self):
        """Return the summed dynamic block masks for the whole stack."""
        global_mask = np.zeros_like(self.rec_stack, np.float32)
        for row_index in range(self.height_block_num):
            for col_index in range(self.width_block_num):
                row_start, row_end, col_start, col_end = self._block_region(
                    row_index,
                    col_index,
                )
                mask = self.get_single_mask(row_index, col_index)
                global_mask[:, row_start:row_end, col_start:col_end] += mask[None, :, :]
        return global_mask

    def check_position(self, row_index: int, col_index: int):
        """Get blocks position in the whole stack
        Return position code, 4 bits, from right to left, [top, bottom, left, right]
        """
        position_flag = 0
        if row_index == 0:
            position_flag += self.TOP_EDGE
        if row_index == self.height_block_num - 1:
            position_flag += self.BOTTOM_EDGE
        if col_index == 0:
            position_flag += self.LEFT_EDGE
        if col_index == self.width_block_num - 1:
            position_flag += self.RIGHT_EDGE
        return position_flag

    def _side_overlaps(self, row_index: int, col_index: int):
        self._validate_block_index(row_index, col_index)
        top = 0 if row_index == 0 else self.layout.row_overlaps[row_index - 1]
        bottom = (
            0
            if row_index == self.height_block_num - 1
            else self.layout.row_overlaps[row_index]
        )
        left = 0 if col_index == 0 else self.layout.col_overlaps[col_index - 1]
        right = (
            0
            if col_index == self.width_block_num - 1
            else self.layout.col_overlaps[col_index]
        )
        return top, bottom, left, right

    def get_single_mask(self, row_index: int, col_index: int):
        """Get mask for a single block
        For both `smooth` and `steep` mode
        """
        top, bottom, left, right = self._side_overlaps(row_index, col_index)
        row_weight = np.ones(self.lateral_view, np.float32)
        col_weight = np.ones(self.lateral_view, np.float32)

        # Gradual transition in boundary regions
        if self.mask_mode == "smooth":
            if top:
                row_weight[:top] *= (
                    0.5 if top == 1 else np.linspace(0, 1, top, dtype=np.float32)
                )
            if bottom:
                row_weight[-bottom:] *= (
                    0.5 if bottom == 1 else np.linspace(1, 0, bottom, dtype=np.float32)
                )
            if left:
                col_weight[:left] *= (
                    0.5 if left == 1 else np.linspace(0, 1, left, dtype=np.float32)
                )
            if right:
                col_weight[-right:] *= (
                    0.5 if right == 1 else np.linspace(1, 0, right, dtype=np.float32)
                )
        elif self.mask_mode == "steep":
            if top:
                row_weight[:top] *= 1 / 2
            if bottom:
                row_weight[-bottom:] *= 1 / 2
            if left:
                col_weight[:left] *= 1 / 2
            if right:
                col_weight[-right:] *= 1 / 2
        return row_weight[:, None] * col_weight[None, :]

    def forward(self, row_index: int, col_index: int):
        """Get a single block by its row and column index"""
        row_start, row_end, col_start, col_end = self._block_region(
            row_index,
            col_index,
        )
        current_block = self.stack[:, row_start:row_end, col_start:col_end]
        return current_block

    def feedback_recovered_block(self, row_index: int, col_index: int, recovered_block: np.array):
        """Feedback the recovered block to the stored recovery"""
        row_start, row_end, col_start, col_end = self._block_region(
            row_index,
            col_index,
        )
        expected_shape = (
            self.stack.shape[0],
            self.lateral_view,
            self.lateral_view,
        )
        if recovered_block.shape != expected_shape:
            raise ValueError(
                "recovered block shape {} does not match {}".format(
                    recovered_block.shape,
                    expected_shape,
                )
            )
        # generate mask with smooth transition
        mask = self.get_single_mask(row_index, col_index)
        self.rec_stack[:, row_start:row_end, col_start:col_end] += (
            recovered_block * mask[None, :, :]
        )
        self.weight_sum[:, row_start:row_end, col_start:col_end] += mask[None, :, :]
        return None

    def clear_recovered_blocks(self):
        self.rec_stack.fill(0)
        self.weight_sum.fill(0)
        return None

    def get_reconstructed_stack(self):
        result = np.zeros_like(self.rec_stack)
        np.divide(
            self.rec_stack,
            self.weight_sum,
            out=result,
            where=self.weight_sum > 0,
        )
        return result


class Block_wise_Maker:
    """Split the whole stack into blocks using LateralBlockLayout and apply a function to each block"""

    def __init__(
        self,
        stack: np.array,
        axial_view: int,
        lateral_view: int,
        lateral_overlap: int,
    ):
        super(Block_wise_Maker, self).__init__()
        if stack.ndim != 3:
            raise ValueError("stack must be a 3D array with shape (Z, H, W)")
        d, h, w = stack.shape
        eff_view, eff_overlap = _effective_lateral_params(h, w, lateral_view, lateral_overlap)
        self.layout = LateralBlockLayout.build(h, w, eff_view, eff_overlap)
        self.axial_view = stack.shape[0] if axial_view > stack.shape[0] else axial_view
        self.lateral_view = eff_view
        self.lateral_overlap = self.layout.preferred_overlap
        self.step_size = self.lateral_view - self.lateral_overlap
        self.row_starts = self.layout.row_starts
        self.col_starts = self.layout.col_starts
        self.height_block_num, self.width_block_num = self.layout.grid_shape
        self.stack = stack

    def make(self, func):
        ret_mat = np.zeros((self.height_block_num, self.width_block_num), np.float32)
        for i in range(self.height_block_num):
            r0 = self.row_starts[i]
            for j in range(self.width_block_num):
                c0 = self.col_starts[j]
                current_block = self.stack[
                    :,
                    r0 : r0 + self.lateral_view,
                    c0 : c0 + self.lateral_view,
                ]
                ret_mat[i, j] = func(current_block)
        return ret_mat

    def print(self, func):
        for i in range(self.height_block_num):
            r0 = self.row_starts[i]
            for j in range(self.width_block_num):
                c0 = self.col_starts[j]
                current_block = self.stack[
                    :,
                    r0 : r0 + self.lateral_view,
                    c0 : c0 + self.lateral_view,
                ]
                print(func(current_block))
        return None


class Global_Block_Scheduler:
    def __init__(
        self,
        stack: np.array,
        padding_array: Union[list, tuple],
        lateral_view: int,
        lateral_overlap: int,
    ):
        super(Global_Block_Scheduler, self).__init__()
        self.stack = stack
        self.padding_array = padding_array
        self.sample_range = stack.shape
        self.coord_range = [self.sample_range[i] + self.padding_array[i] for i in range(3)]
        self.lateral_view = lateral_view
        self.lateral_overlap = lateral_overlap
        self.step_size = self.lateral_view - self.lateral_overlap
        self.lateral_block_num = (stack.shape[1] - lateral_overlap) // self.step_size
