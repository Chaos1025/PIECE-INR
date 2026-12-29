"""Main program for reconstruction
Both single and multi-process reconstruction are supported.
"""

import os
import multiprocessing as mp
import time
import warnings
import random
from argparse import Namespace
import copy
import json
import tifffile as tiff
import numpy as np

from misc.utils import *
import misc.visualize as vis
import misc.loading_data as ld
from misc.block_utils import Block_Scheduler
from misc.metrics import reconstruction_metric
from misc.physics_params import PhysicsParamsManager
from misc.progress_manager import ProgressManager

from opt import init_opts, load_opts, save_opts
from fluor_rec3d import Micro3DReconstructor, Logger

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
random.seed(77)


def index2ij(idx, row_num, col_num):
    return idx // col_num, idx % col_num


def ij2index(i, j, row_num, col_num):
    return i * col_num + j


def assert_matching_block_layout(measurement_splitter, other_splitter, label):
    if measurement_splitter.layout_signature != other_splitter.layout_signature:
        raise ValueError(
            "{} stack block layout {} does not match measurement layout {}".format(
                label,
                other_splitter.layout_signature,
                measurement_splitter.layout_signature,
            )
        )


def block_data_stack_name(
    original_name,
    row_index,
    col_index,
    block_splitter,
):
    base_name = os.path.splitext(os.path.basename(original_name))[0].split("-")[0]
    if not block_splitter.is_nominal_uniform_layout:
        base_name += "-layout{}".format(block_splitter.layout_signature)
    return "{}-{}-{}.tif".format(base_name, row_index, col_index)


def save_block_layout(block_splitter, save_dir):
    path = os.path.join(save_dir, "block_layout.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            block_splitter.layout.to_dict(block_splitter.stack.shape),
            file,
            indent=2,
            sort_keys=True,
        )
    return path


def null_func(*args, **kwargs):
    pass


def warmup_gpu(gpu_id):
    # just warm up
    torch.cuda.set_device(gpu_id)
    torch.zeros(1).cuda()
    return


def progress_monitor(
    progress_state,
    completed_count,
    total_gpus,
    row_num,
    col_num,
    progress_manager: ProgressManager,
    block_counts,
):
    """Main-process monitoring thread that refreshes multi-GPU progress bars.

    Args:
        progress_state: Shared multiprocessing progress dictionary
        completed_count: Shared counter of finished GPU workers
        total_gpus: Total number of active GPUs
        progress_manager: ProgressManager instance
        block_counts: Assigned block count per GPU {gpu_id: count}
    """
    import time

    while completed_count.value < total_gpus:
        # Handle block-start event
        if "block_start" in progress_state:
            info = progress_state.pop("block_start")
            progress_manager.start_block(
                info["gpu_id"], info["block_id"], info["total_iter"], info["phase"]
            )

        # Handle phase-switch event (pretrain -> train)
        if "phase_switch" in progress_state:
            info = progress_state.pop("phase_switch")
            i, j = (info["i_index"], info["j_index"])
            block_id = ij2index(i, j, row_num, col_num)
            progress_manager.switch_phase(
                info["gpu_id"], block_id, info["total_iter"], info["new_phase"]
            )

        # Refresh per-block iteration progress
        for key, info in list(progress_state.items()):
            if isinstance(key, tuple) and len(key) == 4:
                gpu_id, i_idx, j_idx, phase = key
                block_id = ij2index(i_idx, j_idx, row_num, col_num)
                step = info.get("step", 0)
                total = info.get("total", 1)
                desc = info.get("desc", "")

                progress_manager.update_iter_progress(gpu_id, block_id, phase, step, total, desc)

        time.sleep(0.1)  # Refresh every 100 ms

    # Close all progress bars when finished
    progress_manager.close()


def process_image_block(
    block_list,
    gpu_id,
    block_splitter,
    initial_splitter,
    refrence_splitter,
    args,
    physics_manager,
    progress_state=None,
    progress_manager=None,
):

    pretraining_num_iter = args.pretraining_num_iter
    training_num_iter = args.training_num_iter

    row_num = block_splitter.height_block_num
    col_num = block_splitter.width_block_num

    device = torch.device(f"cuda:{gpu_id}")
    rec_blocks = {}
    # Keep the cache local to this worker and this reconstruction.
    psf_cache = {} if getattr(args, "acceleration", "off") == "on" else None
    original_data_stack_name = args.data_stack_name
    for block_id in block_list:
        i, j = index2ij(block_id, row_num, col_num)
        block = block_splitter(i, j)
        init_block = initial_splitter(i, j)
        ref_block = refrence_splitter(i, j)
        block_var = block.var()
        block_mean = block.mean()
        args.data_stack_name = block_data_stack_name(
            original_data_stack_name,
            i,
            j,
            block_splitter,
        )

        if (
            block_var < args.pure_background_variance_gate
            and block_mean < args.pure_background_mean_gate
        ):
            args.pretraining_num_iter = int(pretraining_num_iter / 10)
            args.training_num_iter = int(training_num_iter / 10)
            args.pretrain_loss = "mse"
        else:
            args.pretraining_num_iter = pretraining_num_iter
            args.training_num_iter = training_num_iter
            args.pretrain_loss = "hybrid"

        loader = ld.MicroDataLoader(
            args,
            physics_manager.PSF_params(),
            measurement=block,
            init_guess=init_block,
            ref=ref_block,
            external_psf_cache=psf_cache,
        )

        # Signal of processing new blocks
        if progress_state is not None:
            if args.pretraining == "True":
                progress_state["block_start"] = {
                    "gpu_id": gpu_id,
                    "block_id": block_id,
                    "phase": "pretrain",
                    "total_iter": args.pretraining_num_iter,
                }
            else:
                progress_state["block_start"] = {
                    "gpu_id": gpu_id,
                    "block_id": block_id,
                    "phase": "train",
                    "total_iter": args.training_num_iter,
                }

        ReConstructor = Micro3DReconstructor(args, loader, physics_manager, device, progress_state)

        rec_block, i, j = ReConstructor()
        rec_blocks[block_id] = rec_block

        block_splitter.feedback_recovered_block(i, j, rec_block)
        merge_block = block_splitter.get_reconstructed_stack()
        vis.display_stack_MIP(
            merge_block, f"Whole_FOV-merge-GPU{gpu_id}", "max", "gray", args.save_dir
        )

    return rec_blocks


def main(args, i_index: list = [], j_index: list = [], gpu_list: list = []):
    """
    Receive a large FOV measurements, reconstruct it split and merge strategy.
    """
    args.save_dir = os.path.join(args.exp_dir, args.exp_name)
    args.step_image_dir = os.path.join(args.save_dir, "step_images")
    args.blocks_dir = os.path.join(args.save_dir, "blocks")
    physics_manager = PhysicsParamsManager(args)

    os.makedirs(args.exp_dir, exist_ok=True)
    os.makedirs(args.step_image_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.blocks_dir, exist_ok=True)
    save_opts(args, args.save_dir)

    # title: Read in whole FOV measurement
    whole_FOV = tiff.imread(os.path.join(args.root_dir, args.data_stack_name))
    whole_FOV = whole_FOV.astype(np.float32) / whole_FOV.max()
    block_splitter = Block_Scheduler(
        whole_FOV,
        args.axial_view,
        args.lateral_view,
        args.lateral_overlap,
        mask_mode=args.mask_mode,
    )
    save_block_layout(block_splitter, args.save_dir)

    if (  # check whether need another splitter to schedule initialization
        os.path.exists(os.path.join(args.root_dir, args.init_stack_name))
        and args.init_stack_name != args.data_stack_name
    ):
        init_FOV = tiff.imread(os.path.join(args.root_dir, args.init_stack_name))
        init_FOV = init_FOV.astype(np.float32) / init_FOV.max()
        initial_splitter = Block_Scheduler(
            init_FOV,
            args.axial_view,
            args.lateral_view,
            args.lateral_overlap,
            mask_mode=args.mask_mode,
        )
        assert_matching_block_layout(
            block_splitter,
            initial_splitter,
            "initial",
        )
    else:
        init_FOV = whole_FOV.copy()
        initial_splitter = block_splitter

    # if GT exists
    if os.path.exists(os.path.join(args.root_dir, args.ref_name)):
        whole_ref = tiff.imread(os.path.join(args.root_dir, args.ref_name))
        whole_ref = whole_ref.astype(np.float32) / whole_ref.max()
        reference_splitter = Block_Scheduler(
            whole_ref,
            args.axial_view,
            args.lateral_view,
            args.lateral_overlap,
            mask_mode=args.mask_mode,
        )
        assert_matching_block_layout(
            block_splitter,
            reference_splitter,
            "reference",
        )
        metric_device = (
            torch.device("cuda:{}".format(gpu_list[0]))
            if len(gpu_list) > 0
            else torch.device("cpu")
        )
    else:
        reference_splitter = null_func

    row_num = block_splitter.height_block_num
    col_num = block_splitter.width_block_num

    row_iter_num = len(i_index) if len(i_index) != 0 else row_num
    col_iter_num = len(j_index) if len(j_index) != 0 else col_num

    i_index_iterable = range(row_num) if len(i_index) == 0 else i_index
    j_index_iterable = range(col_num) if len(j_index) == 0 else j_index

    start_time = time.time()

    psf_preview_loader = ld.MicroDataLoader(
        args,
        physics_manager.PSF_params(),
        measurement=block_splitter(0, 0),
        init_guess=initial_splitter(0, 0),
    )
    global_psf = psf_preview_loader.load(PSF_shape=args.psf_shape)["psf"]
    vis.display_stack_MIP(
        np.log(global_psf + 1e-3), "PSF", "max", "gray", args.save_dir
    )
    vis.display_stack_MIP(
        np.log(np.abs(np.fft.fftshift(np.fft.fftn(global_psf))) + 1e-3),
        "OTF",
        "max",
        "gray",
        args.save_dir,
    )

    block_args = Namespace(**copy.deepcopy(vars(args)))
    block_args.save_global_psf_otf = False

    global_block_list = []  # global block index need to be processed
    for i in i_index_iterable:
        for j in j_index_iterable:
            global_block_list.append(ij2index(i, j, row_num, col_num))

    blocks_process_indicator = np.zeros((row_num, col_num), dtype=np.int8) - 1
    for block_id in global_block_list:
        i, j = index2ij(block_id, row_num, col_num)
        block = block_splitter(i, j)
        block_var = block.var()
        block_mean = block.mean()
        if (
            block_var < args.pure_background_variance_gate
            and block_mean < args.pure_background_mean_gate
        ):  # pure background block
            blocks_process_indicator[i, j] = 0
        else:
            blocks_process_indicator[i, j] = 1
    np.savetxt(
        os.path.join(args.save_dir, "blocks_process_indicator.txt"),
        np.c_[blocks_process_indicator],
        fmt="%d",
        delimiter="\t",
    )

    # title: Multi-processing initialization
    num_gpus = len(gpu_list)
    num_blocks = row_iter_num * col_iter_num
    # randomly shuffle the block list, for load balance
    random.shuffle(global_block_list)

    blocks_per_gpu = num_blocks // num_gpus  # ignore the remainder temporarily
    results = []
    # distribute the blocks to GPUs
    gpu_block_dict = {}
    for gpu_idx, gpu_id in enumerate(gpu_list):
        start_block = gpu_idx * blocks_per_gpu
        end_block = start_block + blocks_per_gpu
        gpu_block_dict[gpu_id] = [global_block_list[idx] for idx in range(start_block, end_block)]
    # remaining blocks for the last GPU
    remaining_blocks = num_blocks % num_gpus
    if remaining_blocks > 0:
        for idx in range(remaining_blocks):
            gpu_block_dict[gpu_list[idx]].append(
                global_block_list[num_blocks - remaining_blocks + idx]
            )

    with open(os.path.join(args.save_dir, "blocks_distribution.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(gpu_block_dict))

    # title: Multi-processing
    if num_gpus > 1:
        print("Start Multi-thread Processing")

        progress_manager = ProgressManager()
        for gpu_id in gpu_list:
            progress_manager.create_gpu_progress(gpu_id, len(gpu_block_dict[gpu_id]))

        # Share progress bar
        with mp.Manager() as manager:
            progress_state = manager.dict()
            completed_count = mp.Value("i", 0)
            block_counts = {gpu_id: len(gpu_block_dict[gpu_id]) for gpu_id in gpu_list}

            # Launch monitor thread
            import threading

            monitor_thread = threading.Thread(
                target=progress_monitor,
                args=(
                    progress_state,
                    completed_count,
                    num_gpus,
                    row_num,
                    col_num,
                    progress_manager,
                    block_counts,
                ),
            )
            monitor_thread.start()

            pool = mp.Pool(processes=num_gpus)
            for gpu_id in gpu_list:
                pool.apply(warmup_gpu, (gpu_id,))

            for gpu_id in gpu_list:
                current_block_list = gpu_block_dict[gpu_id]

                results.append(
                    pool.apply_async(
                        process_image_block,
                        (
                            current_block_list,
                            gpu_id,
                            block_splitter,
                            initial_splitter,
                            reference_splitter,
                            block_args,
                            physics_manager,
                            progress_state,
                        ),
                    )
                )

            pool.close()
            pool.join()

            # All tasks of GPU are completed
            with completed_count.get_lock():
                completed_count.value = num_gpus

            monitor_thread.join()

            # merge blocks
            for r in results:
                blocks = r.get()
                for block_id, block in blocks.items():
                    i, j = index2ij(block_id, row_num, col_num)
                    block_splitter.feedback_recovered_block(i, j, block)

    elif num_gpus == 1:
        print("Start with Single Process")
        gpu_id = gpu_list[0]
        rec_blocks = process_image_block(
            gpu_block_dict[gpu_id],
            gpu_id,
            block_splitter,
            initial_splitter,
            reference_splitter,
            block_args,
            physics_manager,
            progress_state=None,
        )
        for block_id, block in rec_blocks.items():
            i, j = index2ij(block_id, row_num, col_num)
            block_splitter.feedback_recovered_block(i, j, block)

    # title: Post processing
    whole_FOV_rec = block_splitter.get_reconstructed_stack()
    vis.display_stack_MIP(
        whole_FOV_rec, "Whole FOV Reconstruction", "max", "gray", block_args.save_dir
    )
    if os.path.exists(os.path.join(args.root_dir, args.ref_name)):
        try:
            recon_metric = reconstruction_metric(metric_device)
            recon_metric.get_metric(whole_ref, whole_FOV_rec / whole_FOV_rec.max(), "Whole FOV")
        except Exception as e:
            print(f"{e} occurs, skips metric calculation.")

    whole_FOV_rec_8b = whole_FOV_rec / whole_FOV_rec.max() * 255
    whole_FOV_rec_8b = whole_FOV_rec_8b.astype(np.uint8)
    tiff.imwrite(
        os.path.join(block_args.save_dir, "rec_whole_FOV_8b.tif"),
        whole_FOV_rec_8b,
    )
    print("Max value of whole FOV reconstruction: ", whole_FOV_rec.max())
    whole_FOV_rec_16b = whole_FOV_rec / whole_FOV_rec.max() * 65535
    whole_FOV_rec_16b = whole_FOV_rec_16b.astype(np.uint16)
    tiff.imwrite(
        os.path.join(block_args.save_dir, "rec_whole_FOV_16b.tif"),
        whole_FOV_rec_16b,
    )
    print("Total time consuming: {:.2f}min".format((time.time() - start_time) / 60))

    return None


if __name__ == "__main__":
    mp.set_start_method("spawn")
    # Suppress tinycudann compute capability warning
    warnings.filterwarnings(
        "ignore", message="System has multiple GPUs with different compute capabilities"
    )

    warnings.filterwarnings("ignore")
    gfp = custom_div_cmap(2**16 - 1, mincol="#000000", midcol="#00FF00", maxcol="#FFFFFF")

    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    args = init_opts()
    if args.acceleration == "off":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:32")
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise RuntimeError("CUDA GPU is required for reconstruction, but no CUDA device was found.")
    device_count = torch.cuda.device_count()
    requested_gpus = list(args.gpu_list) if len(args.gpu_list) > 0 else [0]
    usable_gpus = [g for g in requested_gpus if 0 <= g < device_count]
    invalid_gpus = [g for g in requested_gpus if g < 0 or g >= device_count]
    if not usable_gpus:
        raise ValueError(
            f"Requested --gpu_list {requested_gpus} contains no valid CUDA device IDs "
            f"(available device count: {device_count})."
        )
    if invalid_gpus:
        print(
            f"Warning: Requested GPU IDs {invalid_gpus} exceed available CUDA devices "
            f"(count={device_count}); falling back to {usable_gpus}."
        )
    args.gpu_list = usable_gpus
    print("Usable GPUs ID: ", usable_gpus)
    args.psf_path = os.path.join(args.root_dir, args.psf_name)
    args.ref_path = os.path.join(args.root_dir, args.ref_name)
    args.pretrain_loss = "mse"
    os.makedirs(args.net_obj_save_path_pretrained_prefix, exist_ok=True)
    os.makedirs(args.net_obj_save_path_trained_prefix, exist_ok=True)

    # Set default steps to save intermediate results, just for checking
    #   - Early stage (steps 0–500): Save every 100 steps to capture rapid initial changes
    #   - Later stage (steps 1000–2000): Save every 500 steps as the optimization stabilizes
    args.save_step_list = [100 * i for i in range(6)] + [500 * i for i in range(2, 20)]

    if args.log_option == "False":
        Logger.get_instance().set_ability(False)
    else:
        Logger.get_instance().set_ability(True)

    main(args, i_index=args.row_picker, j_index=args.col_picker, gpu_list=usable_gpus)
