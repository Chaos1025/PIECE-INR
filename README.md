<h1 align="center">PIECE-INR</h1>

<p align="center">
  <strong>Physics-Informed Ellipsoidal Coordinate Encoding Implicit Neural Representation<br>
  for high-resolution volumetric wide-field microscopy</strong>
</p>

<p align="center">
  You Zhou<sup>†</sup>, Chenyu Xu<sup>†</sup>, Zhouyu Jin<sup>†</sup>, Yanqin Chen, Bei Zheng, Meiyue Wang,
  Bo Xiong<sup>*</sup>, Xun Cao<sup>*</sup>, Ning Gu<sup>*</sup><br>
  <sup>†</sup> Equal contribution &nbsp; · &nbsp; <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.1101/2024.10.17.618813v1.full.pdf">
    <img src="https://img.shields.io/badge/Paper-PDF-red?style=for-the-badge&logo=Adobe%20Acrobat%20Reader&logoColor=white" alt="Paper PDF">
  </a>
  <a href="https://www.biorxiv.org/content/10.1101/2024.10.17.618813v1">
    <img src="https://img.shields.io/badge/bioRxiv-Preprint-blue?style=for-the-badge&logo=read-the-docs&logoColor=white" alt="bioRxiv Preprint">
  </a>
  <a href="https://github.com/Chaos1025/PIECE-INR">
    <img src="https://img.shields.io/badge/Code-GitHub-black?style=for-the-badge&logo=github&logoColor=white" alt="Code Repository">
  </a>
</p>

PIECE-INR performs **self-supervised 3D deconvolution** of wide-field fluorescence z-stacks.
It uses the microscope's spatial frequency limits to encode 3D coordinates and fits a neural network to each overlapping block.
The network learns by comparing its prediction, blurred by the point spread function (PSF), with the measured block.
The method requires no paired training data or pretrained weights.

<p align="center">
  <img src="pic/PIECE-INR_pipeline.svg" width="640" alt="Ellipsoidal coordinate encoding and block-wise reconstruction with a PSF-based forward model">
</p>

## Updates

- **2026.12.28** — Added an [accelerated reconstruction mode](#acceleration-and-multiple-gpus). Enable it with `--acceleration on`.
- **2026.12.21** — Added adaptive block layouts and an interactive [preview notebook](block_wise-preview.ipynb). Corrected the learning rate schedule after warmup and updated the `HashGrid` baseline.
- **2026.02.01** — Improved progress monitoring for multi-process reconstruction.
- **2025.07.08** — Added a baseline for comparison with [Instant-NGP](https://github.com/NVlabs/instant-ngp).

## Quick start

### Install

The [Conda environment](environment.yml) targets **Linux x86-64** with Python 3.9 and PyTorch 2.6.
Reconstruction requires an NVIDIA GPU and a driver compatible with the CUDA 12.4 runtime.

```bash
git clone https://github.com/Chaos1025/PIECE-INR.git
cd PIECE-INR
conda env create -f environment.yml
conda activate piece_inr
python -c "import torch; print(torch.cuda.is_available())"
```
(On Windows or macOS, please create a Python 3.9+ environment with CUDA-enabled PyTorch and install the core packages listed above via `pip`.)

***Note that***: If you want to run the baseline of [InstantNGP](https://github.com/NVlabs/instant-ngp), an additional [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) package is needed.

The last command should print `True`. Run the commands below from the repository root.

### Run the Purkinje cell demo

The [Purkinje dataset](source/purkinje/) from Fig. 2 of the preprint includes a simulated wide-field stack, a Born–Wolf PSF, and a reference volume.
The [demo script](scripts/purkinje.sh) reconstructs the **50 × 500 × 500** stack on GPU 0 in a 6 × 6 grid of overlapping blocks.

```bash
bash scripts/purkinje.sh
```

Open **`exp/purkinje-demo_test/rec_whole_FOV_16b.tif`** to view the stitched volume.
The reference volume is used only for evaluation. The first LPIPS evaluation may download VGG and AlexNet weights.

### Find the outputs

By default, [`main.py`](main.py) writes results to `exp/<exp_name>/`.

| Output | Contents |
| --- | --- |
| `rec_whole_FOV_16b.tif`, `rec_whole_FOV_8b.tif` | Stitched volume normalized by its maximum and exported at two bit depths |
| `blocks/` | Floating-point block reconstructions when logging is enabled |
| `step_images/` | Per-block projections and loss curves |
| `args.yml`, `block_layout.json` | Run settings, block positions, and overlaps |

**Checkpoints** go to `rec/` by default, independent of `--exp_name`. To save each run's weights separately, set
`--net_obj_save_path_pretrained_prefix` and `--net_obj_save_path_trained_prefix` to a new directory.
Use `--saving_model False` to skip saving weights.

## Reconstruct your own data

### Prepare the input stacks

Place single-channel 3D TIFF stacks in **Z, Y, X** order in one dataset directory.

```text
source/my_sample/
├── measurement.tif    Wide-field z-stack
├── psf.tif            Centered PSF sampled at the measurement's voxel spacing
├── config.yaml        Optical parameters
└── sample.tif         Optional reference volume for evaluation
```

Use a measured PSF or generate one with [Deconwolf](https://github.com/elgw/deconwolf)'s `dw_bw` tool.
If you supply a reference, align it with the measurement and use the same volume dimensions.

### Set the optical parameters

Start from the [Purkinje configuration](source/purkinje/config.yaml) and replace the example values with your acquisition settings.
All lengths are in **micrometers**.

```yaml
NA: 1.4         # Objective numerical aperture
ni: 1.518       # Refractive index of the immersion medium
wl: 0.525       # Emission wavelength
psf_dz: 0.20    # Axial step
psf_dy: 0.07    # Pixel size along Y
psf_dx: 0.07    # Pixel size along X
```

Values in `config.yaml` override matching command-line arguments. Command-line arguments override the defaults in [`opt.py`](opt.py).

### Run a reconstruction

```bash
python main.py \
  --root_dir source/my_sample \
  --config source/my_sample/config.yaml \
  --psf_shape 50 500 500 \
  --exp_name my_sample \
  --gpu_list 0
```

Set `--psf_shape Z Y X` to the desired PSF dimensions in voxels. The loader crops or zero-pads the PSF to this shape and normalizes its total intensity.
For example, the Purkinje demo pads the supplied 49 × 499 × 499 PSF to 50 × 500 × 500.

Run `python main.py --help` for all arguments. For repeated runs, copy [`scripts/demo.sh`](scripts/demo.sh) and fill in its placeholders.

## Reconstruction options

### Acceleration and multiple GPUs

Use `--acceleration` to select a reconstruction mode. Both modes use the same loss functions and training schedule.

| Mode | When to use it | Coordinate encoding (`PIEE`) | PSF convolution in the forward model |
| --- | --- | --- | --- |
| `off` (default) | Reproduce the results reported in the paper. | Recompute the full 3D coordinate encoding at each optimization step. | Use complex FFTs on the full padded grid. |
| `on` | Speed up reconstruction with nearly unchanged image quality. | Use a mathematically equivalent factorization to precompute and reuse the lateral (XY) and axial (Z) terms. | Accelerate convolution with real FFTs on a smaller grid. |

In our simulation tests, PSNR differed between the `off` and `on` modes by a few hundredths of a decibel or less.

The following command enables acceleration for the Purkinje demo.

```bash
bash scripts/purkinje.sh --acceleration on --exp_name purkinje-on
```

Append `--gpu_list 0 1` to distribute blocks across GPUs 0 and 1. This works with either acceleration setting.

### Block layout and boundaries

Each block spans the full depth of the stack. Use `--lateral_view` and `--lateral_overlap` to set the block width and preferred overlap in pixels.
Use the [preview notebook](block_wise-preview.ipynb) to inspect the grid on a maximum-intensity projection.
Blocks whose mean and variance both fall below `--pure_background_mean_gate` and `--pure_background_variance_gate`, respectively, receive a shorter fitting schedule.

For PSF convolution, `--axial_pad_length` and `--lateral_pad_length` set the **total** extension per axis.
Use nonnegative even values. For example, `--lateral_pad_length 20` adds 10 voxels on each side along X and Y.

| `--boundary_holding_mode` | Values in the margins |
| --- | --- |
| `DEFAULT` | Learn the margins jointly with the measured region. |
| `ZERO` | Fill the margins with zeros. |
| `REFLECT` | Mirror the data without duplicating the edge voxel. |
| `REPEAT` | Wrap the data periodically. |

All four modes support both acceleration settings. The forward model treats values outside the extended block as zero and compares only the central prediction with the measurement.

### Alternative networks

The default network uses `--inr_act_type ReLU` with `--encoding_option PIEE`.
Other choices for `--inr_act_type` are `SIREN`, `WIRE`, and `HashGrid`.
Both `HashGrid` and the [Instant-NGP demo](ngp_demo.py) require the [tiny-cuda-nn PyTorch bindings](https://github.com/NVlabs/tiny-cuda-nn) and an [`ngp.yaml`](source/purkinje/ngp.yaml) file in the dataset directory.

## Citation

If you use PIECE-INR in your research, please cite our [bioRxiv preprint](https://doi.org/10.1101/2024.10.17.618813).

```bibtex
@misc{zhou_physics-informed_2024,
  title  = {{Physics-Informed Ellipsoidal Coordinate Encoding Implicit Neural
             Representation for high-resolution volumetric wide-field microscopy}},
  author = {Zhou, You and Xu, Chenyu and Jin, Zhouyu and Chen, Yanqin and
            Zheng, Bei and Wang, Meiyue and Xiong, Bo and Cao, Xun and Gu, Ning},
  year   = {2024},
  note   = {bioRxiv preprint},
  doi    = {10.1101/2024.10.17.618813},
  url    = {https://doi.org/10.1101/2024.10.17.618813}
}
```

The Purkinje cell reference is derived from [Cell Image Library dataset CIL:40021](https://doi.org/10.7295/W9CIL40021) by Maryann Martone, Diana Price, Andrea Thor, Hiro Hakozaki, and Masako Terada (2012).

## License

The PIECE-INR code is available under the [MIT License](LICENSE).
