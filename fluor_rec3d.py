"""
Logger: manage logging and visualization.
WarmupCosineAnnealingLR: customized warm-up cosine annealing learning rate scheduler.
Micro3DReconstructor: 3D reconstruction class of wide-field fluorescence microscopy imaging.
"""

# title: Load Packages and Define Functions
import math
import os
import tifffile as tiff
import yaml

import torch
import numpy as np
import torch.nn as nn

from misc.models import *
from misc.utils import *
from misc.losses import *
from misc.architechture import SIREN, WIRE, HashGridNeRF

data_fidelity_fun = {"mse": mse_loss, "mae": mae_loss, "ssim": ssim_loss}
import misc.visualize as vis
import misc.loading_data as ld
from misc.model_namer import pretrain_model_path, trained_model_path
from misc.propagator import ObjectBoundary, PhysicalPropagator as PP
from misc.physics_params import PhysicsParamsManager

from tqdm import tqdm
from torch.optim.lr_scheduler import (
    _LRScheduler,
    CosineAnnealingLR,
)

dtype = torch.float32
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

torch.manual_seed(77)
np.random.seed(77)


class Logger:
    # class for logging and visualization
    _instance = None

    @staticmethod
    def get_instance():
        if Logger._instance is None:
            Logger()
        return Logger._instance

    def __init__(self):
        if Logger._instance is not None:
            raise Exception("This class is a singleton!")
        else:
            Logger._instance = self
        self.enabled = True

    def set_ability(self, enable=True):
        self.enabled = enable

    def dispaly_MIP(self, obj, title, mode, cmap, save_dir):
        if not self.enabled:
            return
        vis.display_stack_MIP(obj=obj, title=title, mode=mode, cmap=cmap, save_dir=save_dir)

    def display_multiMIP(self, objs, title, mode, cmap, save_dir):
        if not self.enabled:
            return
        vis.display_multistack_MIP(objs=objs, title=title, mode=mode, cmap=cmap, save_dir=save_dir)

    def display_curve(self, data, title, save_dir, metric):
        if not self.enabled:
            return
        vis.display_curve(loss=data, title=title, save_dir=save_dir, metric=metric)

    def save_stack(self, obj, title, save_dir):
        if not self.enabled:
            return
        tiff.imwrite(os.path.join(save_dir, title + ".tif"), obj)


class WarmupCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=0, last_epoch=-1):
        """
        Args:
            optimizer: Wrapped optimizer.
            warmup_epochs: How many epochs for warming up.
            total_epochs: Total training epochs.
            min_lr: Minimal LR.
            last_epoch: Last updated epoch, to retrieve training
        """
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            return [base_lr * (self.last_epoch / self.warmup_epochs) for base_lr in self.base_lrs]
        decay_epochs = self.total_epochs - self.warmup_epochs
        decay_step = min(self.last_epoch - self.warmup_epochs, decay_epochs)
        cosine = (1 + math.cos(math.pi * decay_step / decay_epochs)) / 2
        return [self.min_lr + (base_lr - self.min_lr) * cosine for base_lr in self.base_lrs]


class Micro3DReconstructor(nn.Module):
    """
    Class for wide-field 3D reconstruction.

    Args:
        args: Namespace containing the arguments for the reconstructor.
        DataLoader: class for loading data
        PhysManager: class for managing physical parameters
        device: CUDA device name

    Attributes:
        args: An object containing the arguments for the reconstructor.
        projection_type: The projection type.
        net_obj_save_path_pretrained: The path to save the pretrained network object.
        net_obj_save_path_trained: The path to save the trained network object.
        ref_exist: A boolean indicating if the reference exists.
    """

    def __init__(
        self,
        args,
        DataLoader: ld.MicroDataLoader,
        PhysManager: PhysicsParamsManager,
        device=DEVICE,
        progress_state=None,
    ):
        super().__init__()
        self.DataLoader = DataLoader
        self.args = args
        self.PhysManager = PhysManager
        self.projection_type = args.projection_type
        self.net_obj_save_path_pretrained_prefix = args.net_obj_save_path_pretrained_prefix
        self.device = device
        self.progress_state = progress_state
        self.accelerated = getattr(args, "acceleration", "off") == "on"
        self.progress_interval = 25 if self.accelerated else (10 if progress_state is not None else 1)

        if args.log_option == "False":
            Logger.get_instance().set_ability(False)
        else:
            Logger.get_instance().set_ability(True)

        def name2index(name):
            basename = name.split(".")[-2]
            i_index = basename.split("-")[-2]
            j_index = basename.split("-")[-1]
            return int(i_index), int(j_index)

        self.i_index, self.j_index = name2index(args.data_stack_name)
        self.block_log_dir = os.path.join(
            args.step_image_dir, f"block_{self.i_index}_{self.j_index}"
        )
        os.makedirs(self.block_log_dir, exist_ok=True)

        model_name = "Seminerf_on" if self.accelerated else "Seminerf"
        if args.boundary_holding_mode != "DEFAULT":
            model_name += "_" + args.boundary_holding_mode
        self.net_obj_save_path_pretrained = pretrain_model_path(args, model_name)
        self.net_obj_save_path_trained = trained_model_path(args, model_name)
        self.psf_shape = args.psf_shape

        data_pack = self.load_data()
        self.y_max = data_pack["y_max"]
        self.y_min = data_pack["y_min"]
        self.init_max = data_pack["init_max"]
        self.recover_shape = tuple(data_pack["y_shape"])
        padding = (args.axial_pad_length, args.lateral_pad_length, args.lateral_pad_length)
        self.boundary = ObjectBoundary(self.recover_shape, padding, args.boundary_holding_mode, device)
        self.coord_shape = self.boundary.inr_shape
        self.res = (args.psf_dz, args.psf_dx, args.psf_dy)
        grid = input_space_3d(*self.boundary.full_shape, hash_grid=args.inr_act_type == "HashGrid")
        self.coordinates = space2coord(self.boundary.inr_grid(grid)).to(self.device)

        # Load model
        inr_omega = 30
        inr_scale = 50
        if args.inr_act_type == "ReLU":
            freq_logscale = True if args.freq_logscale == "True" else False
            self.net = Seminerf(
                D=args.nerf_num_layers,
                W=args.nerf_num_filters,
                skips=args.nerf_skips,
                out_channels=1,
                encoding_mode=args.encoding_option,
                radial_encoding_angle=args.radial_encoding_angle,
                radial_encoding_depth=args.radial_encoding_depth,
                cartesian_encoding_depth=args.cartesian_encoding_depth,
                zenith_encoding_angle=args.zenith_encoding_angle,
                gaussian_scale=args.gaussian_scale,
                gaussian_num=args.gaussian_encoding_num,
                freq_logscale=freq_logscale,
                phys_params=self.PhysManager.ENC_params(self.boundary.full_shape),
                device=self.device,
            ).to(self.device)
        elif args.inr_act_type == "SIREN":
            self.net = SIREN(
                in_channels=3,
                out_channels=1,
                hidden_features=args.inr_num_filters,
                hidden_layers=args.inr_num_layers,
                out_activation="none",
                first_omega_0=inr_omega,
                hidden_omega_0=inr_omega,
            ).to(self.device)
        elif args.inr_act_type == "WIRE":
            self.net = WIRE(
                in_channels=3,
                out_channels=1,
                hidden_features=args.inr_num_filters,
                hidden_layers=args.inr_num_layers,
                out_activation="none",
                first_omega_0=inr_omega,
                hidden_omega_0=inr_omega,
                scale=inr_scale,
            ).to(self.device)
        elif args.inr_act_type == "HashGrid":

            def load_config(file: str):
                assert os.path.exists(file), "File not found: {}".format(file)
                assert file.endswith("yml") or file.endswith(
                    "yaml"
                ), f"Should load config from yaml file, but given .{file.split('.')[-1]} file"
                with open(file, "r") as f:
                    config = yaml.safe_load(f)
                return config

            config = load_config(os.path.join(args.root_dir, "ngp.yaml"))
            self.net = HashGridNeRF(config, args.inr_num_layers, args.inr_num_filters).to(
                self.device
            )
        else:
            raise ValueError("Invalid activation type in Micro3DReconstructor.__init__")

        if not self.accelerated:
            torch.cuda.empty_cache()  # Release useless GPU memory

    def load_data(self):
        """
        Load the data for the reconstructor.

        Returns:
            data_pack: A dictionary containing the loaded data.
        """
        data_pack = self.DataLoader.load(
            invert_ref=False,
            invert_sample=False,
            psf_constraint=False,
            PSF_shape=self.psf_shape,
        )
        psf_ = data_pack["psf"]
        y_ = data_pack["y"]
        init_data_ = data_pack["init_data"]

        self.ref_exist = False
        if "ref" in data_pack.keys():
            ref_ = data_pack["ref"]
            self.ref_exist = True
        elif os.path.exists(self.args.ref_path):
            ref_ = tiff.imread(self.args.ref_path).astype(np.float32)
            ref_ = ref_ / ref_.max()
            data_pack["ref"] = ref_
            self.ref_exist = True
        else:
            ref_ = None
        self.ref = ref_

        if getattr(self.args, "save_global_psf_otf", True):
            vis.display_stack_MIP(
                obj=np.log(psf_ + 1e-3),
                title="PSF",
                mode="max",
                cmap="gray",
                save_dir=self.args.save_dir,
            )
            vis.display_stack_MIP(
                obj=np.log(np.abs(np.fft.fftshift(np.fft.fftn(psf_))) + 1e-3),
                title="OTF",
                mode="max",
                cmap="gray",
                save_dir=self.args.save_dir,
            )
        vis.display_stack_MIP(
            obj=y_,
            title="Measurement",
            mode=self.projection_type,
            cmap="gray",
            save_dir=self.block_log_dir,
        )

        self.psf = torch.from_numpy(psf_).to(device=self.device, dtype=dtype)
        self.y = torch.from_numpy(y_).to(device=self.device, dtype=dtype)
        self.init_data = torch.from_numpy(init_data_).to(device=self.device, dtype=dtype)

        if self.ref_exist:
            self.ref = torch.from_numpy(ref_).to(device=self.device, dtype=dtype)
        else:
            self.ref = None

        return data_pack

    def _fixed_features(self, pretrain=False):
        if not self.accelerated or not isinstance(self.net, Seminerf):
            return None
        grid = self.coordinates.view(*self.coord_shape, 3)
        if pretrain:
            # Crop the original coordinates. Rebuilding a smaller grid would
            # change both the sampling interval and the physical frequencies.
            grid = self.boundary.measured(grid)
        return self.net.encode_grid(grid)

    def infer(self, coord=None, *, features=None, shape=None):
        if features is None:
            out_x = self.net(self.coordinates if coord is None else coord)
        else:
            out_x = self.net.nerf.forward_grid(features)
        if self.args.inr_act_type == "HashGrid":
            out_x *= self.args.nerf_max_val
        elif self.args.nerf_beta is None:
            out_x = self.args.nerf_max_val * nn.Sigmoid()(out_x)
        else:
            out_x = nn.Softplus(beta=self.args.nerf_beta)(out_x)
            out_x = torch.minimum(torch.full_like(out_x, self.args.nerf_max_val), out_x)

        out_x = out_x.view(shape or self.coord_shape)

        return out_x

    def set_optim(self, state="train"):
        args = self.args
        if state == "pretrain":
            lr = args.pretraining_lr
            num_iter = args.pretraining_num_iter
        elif state == "train":
            lr = args.training_lr_obj
            num_iter = args.training_num_iter
        else:
            raise ValueError("Invalid state in func `Micro3DReconstructor.set_optim`")

        optimizer = torch.optim.Adam(
            [{"params": self.net.parameters(), "lr": lr}],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        if state == "pretrain":
            scheduler = CosineAnnealingLR(optimizer, num_iter, lr / 25)
        elif state == "train":
            scheduler = WarmupCosineAnnealingLR(
                optimizer,
                num_iter // 20,
                num_iter,
                lr / 25,
            )
        else:
            raise ValueError("Invalid state in func `Micro3DReconstructor.set_optim`")

        return optimizer, scheduler

    def pretrain(self):
        """
        Pretrain the network to fit the measurement.
        Just fitting, no physical propagation after network output.
        """
        # pretraining control
        if not self.args.pretraining == "True":
            return None
        elif self.args.loading_pretrained_model == "True" and os.path.exists(
            self.net_obj_save_path_pretrained
        ):
            try:
                self.net.load_state_dict(torch.load(self.net_obj_save_path_pretrained))
                return None
            except Exception as e:
                print(
                    f"{e} occurs when try to load pretrained model {self.net_obj_save_path_pretrained}"
                )

        args = self.args
        optimizer, scheduler = self.set_optim(state="pretrain")

        loss_list = self.y.new_empty(1 + args.pretraining_num_iter)

        init_data = self.init_data
        if args.pretrain_loss == "hybrid":
            win_params = self.PhysManager.WIN_params(self.recover_shape)
            fdmae_loss = GFDMAE_Loss(self.recover_shape, win_params, device=self.device)
            fdmae = fdmae_loss.for_target(init_data, cache=self.accelerated)
            pretrain_loss = lambda x: (ssim_loss(x, init_data) + fdmae(x)) / 2
        else:
            criterion = {"mse": mse_loss, "ssim_loss": ssim_loss}[args.pretrain_loss]
            pretrain_loss = lambda x: criterion(x, init_data)

        if self.progress_state is None:
            tbar = tqdm(
                range(args.pretraining_num_iter + 1),
            )
        else:
            tbar = range(args.pretraining_num_iter + 1)

        features = self._fixed_features(pretrain=True)
        for step in tbar:
            if features is None:
                out_x_m = self.boundary.measured(self.infer())
            else:
                out_x_m = self.infer(features=features, shape=self.recover_shape)
            loss = pretrain_loss(out_x_m)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            loss_list[step] = loss.detach()
            if step % self.progress_interval and step != args.pretraining_num_iter:
                continue
            out_x_max = out_x_m.max().detach().cpu().numpy()
            out_x_min = out_x_m.min().detach().cpu().numpy()

            desc_str = "Loss: %.3e|x_max: %.4f|x_min: %.4f" % (loss.item(), out_x_max, out_x_min)

            if self.progress_state is None:
                tbar.set_description(desc_str)
                tbar.refresh()
            else:
                self.progress_state[(self.device.index, self.i_index, self.j_index, "pretrain")] = {
                    "step": step,
                    "total": args.pretraining_num_iter,
                    "desc": desc_str,
                }

        loss_list = loss_list.cpu().double().numpy()
        fit_y_np = out_x_m.detach().cpu().numpy()
        vis.display_stack_MIP(
            fit_y_np, "Pretrain Fit", self.projection_type, "gray", self.block_log_dir
        )
        vis.display_curve(
            -10 * np.log10(loss_list), "-log10 of Pretrain Loss", self.block_log_dir, "loss"
        )

        if self.args.saving_model == "True":
            torch.save(self.net.state_dict(), self.net_obj_save_path_pretrained)

        return None

    def train(self):
        """
        Formal training process. No explicit return value, outputs are saved in the class.

        Outputs:
            self.recover_obj: The recovered object.
            self.pred_meas: The predicted measurement.
            self.full_obj: The full recovered area, bigger than object.
            self.full_pred_meas: The full predicted propagation measurement.
        """
        # Formal training process
        args = self.args
        optimizer, scheduler = self.set_optim(state="train")

        loss_list = self.y.new_empty(1 + args.training_num_iter)
        loss_val_list = torch.empty_like(loss_list)

        propagator = PP(
            self.psf,
            psf_shape=self.psf_shape,
            obj_shape=self.boundary.full_shape,
            compact=self.accelerated,
        )
        win_params = self.PhysManager.WIN_params(self.recover_shape)
        fdmae_loss = GFDMAE_Loss(self.recover_shape, win_params, device=self.device)
        fdmae = fdmae_loss.for_target(self.y, cache=self.accelerated)
        sigma = self.y.new_tensor([args.hessian_z_scale])

        self.net.train()
        if self.progress_state is None:
            tbar = tqdm(
                range(args.training_num_iter + 1),
            )
        else:
            tbar = range(args.training_num_iter + 1)

        features = self._fixed_features()
        for step in tbar:
            inr = self.infer(features=features)
            obj = self.boundary.extend(inr)

            meas_pred = propagator.propagate(obj)
            useful_meas_pred = meas_pred[self.boundary.center]
            useful_obj = self.boundary.measured(inr)

            epsilon = 1e-6
            pred = (useful_meas_pred + self.y_min) / self.y_max
            data_loss = (
                data_fidelity_fun[args.data_fidelity_term](pred, self.y)
                + fdmae(pred) * args.fdmae_loss_weight
            )
            # Regularize learned voxels only, never the synthetic margins.
            reg_loss = hessian_loss(inr, sigma) * args.hessian_weight
            loss = data_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                if step in args.save_step_list:
                    Logger.get_instance().dispaly_MIP(
                        useful_obj.detach().cpu().numpy(),
                        "network_output,step-%d" % step,
                        self.projection_type,
                        "gray",
                        self.block_log_dir,
                    )
                    Logger.get_instance().dispaly_MIP(
                        useful_meas_pred.detach().cpu().numpy(),
                        "conv_output,step-%d" % step,
                        self.projection_type,
                        "gray",
                        self.block_log_dir,
                    )
                loss_list[step] = data_loss
                if self.ref_exist:
                    val_loss = torch.mean(
                        torch.square(useful_obj / useful_obj.max() - self.ref)
                    )
                    loss_val_list[step] = val_loss
                if step % self.progress_interval and step != args.training_num_iter:
                    continue
                obj_max = torch.max(useful_obj).item()
                obj_min = torch.min(useful_obj).item()
                if self.ref_exist:
                    tbar_str = "loss=%.3e|data=%.3e|max_x=%.3e|min_x=%.3e|val_psnr=%.2fdB" % (
                        loss.item(),
                        data_loss.item(),
                        obj_max,
                        obj_min,
                        -10 * np.log10(val_loss.item()),
                    )
                else:
                    pred_max = torch.max(useful_meas_pred).item()
                    pred_min = torch.min(useful_meas_pred).item()
                    tbar_str = "loss=%.3e|data=%.3e|xx=%.1f|nx=%.1e|xy=%.2f|ny=%.1e" % (
                        loss.item(),
                        data_loss.item(),
                        obj_max,
                        obj_min,
                        pred_max,
                        pred_min,
                    )
            if self.progress_state is None:
                tbar.set_description(tbar_str)
                tbar.refresh()
            else:
                self.progress_state[(self.device.index, self.i_index, self.j_index, "train")] = {
                    "step": step,
                    "total": args.training_num_iter,
                    "desc": tbar_str,
                }

        loss_list = loss_list.cpu().double().numpy()
        vis.display_curve(
            -10 * np.log10(loss_list), "Training Loss Log10", self.block_log_dir, "loss"
        )
        if self.ref_exist:
            loss_val_list = loss_val_list.cpu().double().numpy()
            vis.display_curve(
                -10 * np.log10(loss_val_list), "Validation PSNR", self.block_log_dir, "PSNR"
            )
            val_loss = torch.mean(torch.square(useful_obj / useful_obj.max() - self.ref)).item()
            # print("Validation PSNR: %.3fdB" % (-10 * np.log10(val_loss)))
        else:
            loss = torch.mean(
                torch.square((useful_meas_pred + self.y_min) / self.y_max - self.y)
            ).item()
            # print("PSNR comparing with measurement: %.3fdB" % (-10 * np.log10(loss)))

        self.recover_obj = useful_obj.detach().cpu().numpy() + self.y_min
        self.pred_meas = useful_meas_pred.detach().cpu().numpy()
        self.full_obj = obj.detach().cpu().numpy()
        self.full_pred_meas = meas_pred.detach().cpu().numpy()

        if self.args.saving_model == "True":
            torch.save(self.net.state_dict(), self.net_obj_save_path_trained)

        return None

    def post_process(self):
        # Post process: visualization, save results, etc.
        args = self.args
        y = self.y.detach().cpu().numpy()
        # Visualization: MIP along z, y, x-axes. Comparing the input image stack and the reconstructed structure.
        if self.ref_exist:
            ref = self.ref.detach().cpu().numpy()
            vis.display_multistack_MIP(
                [y, self.pred_meas, self.recover_obj, ref],
                "meas-pred_meas-obj-ref",
                self.projection_type,
                "gray",
                self.block_log_dir,
            )
            # print the PSNR between the recovered object and the reference object
            psnr = -10 * np.log10(
                np.mean(np.square(self.recover_obj / self.recover_obj.max() - ref))
            )
            # print("Validation PSNR: %.3fdB on block (%d, %d)" % (psnr, self.i_index, self.j_index))
        else:
            vis.display_multistack_MIP(
                [y, self.pred_meas, self.recover_obj],
                "meas-pred_meas-obj",
                self.projection_type,
                "viridis",
                self.block_log_dir,
            )
        save_rec = self.recover_obj
        Logger.get_instance().save_stack(
            save_rec, "rec_" + args.data_stack_name.split(".")[0], args.blocks_dir
        )
        return None

    def forward(self):
        self.pretrain()

        # Switch to training phase
        if self.progress_state is not None and self.args.pretraining == "True":
            self.progress_state["phase_switch"] = {
                "gpu_id": self.device.index,
                "i_index": self.i_index,
                "j_index": self.j_index,
                "new_phase": "train",
                "total_iter": self.args.training_num_iter,
            }

        self.train()

        self.post_process()

        return self.recover_obj, self.i_index, self.j_index
