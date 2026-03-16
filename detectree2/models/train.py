"""Train a model.

Classes and functions to train a model based on othomosaics and corresponding
manual crown data.
"""
from __future__ import annotations
import datetime
import json
import logging
import os
import pickle
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import cv2
import detectron2.data.transforms as T  # noqa:N812
import detectron2.utils.comm as comm
import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import shapely.geometry as geom
import torch
import torch.nn as nn
from detectron2 import model_zoo
from detectron2.checkpoint import DetectionCheckpointer  # noqa:F401
from detectron2.config import get_cfg
from detectron2.data import (
    DatasetCatalog,
    DatasetMapper,
    MetadataCatalog,
    build_detection_test_loader,
    build_detection_train_loader,
)
from detectron2.data import detection_utils as utils
from detectron2.engine import DefaultPredictor, DefaultTrainer
from detectron2.engine.hooks import HookBase
from detectron2.evaluation import COCOEvaluator, verify_results
from detectron2.evaluation.coco_evaluation import instances_to_coco_json
from detectron2.layers.wrappers import Conv2d
from detectron2.structures import BoxMode
from detectron2.utils.events import (  # noqa:F401
    EventStorage,
    get_event_storage,
)
from detectron2.utils.logger import log_every_n_seconds
from detectron2.utils.visualizer import ColorMode, Visualizer
from tqdm import tqdm

from detectree2.models.outputs import clean_crowns
from detectree2.preprocessing.tiling import load_class_mapping


class FlexibleDatasetMapper(DatasetMapper):
    """
    A flexible dataset mapper that extends the standard DatasetMapper to handle
    multi-band images and custom augmentations.

    This class is designed to work with datasets that may contain images with
    more than three channels (e.g., multispectral images) and allows for custom
    augmentations to be applied. It also handles semantic segmentation data if
    provided in the dataset.

    Args:
        cfg (CfgNode): Configuration object containing dataset and model configurations.
        is_train (bool): Flag indicating whether the mapper is being used for training. Default is True.
        augmentations (list, optional): List of augmentations to be applied. Default is an empty list.

    Attributes:
        cfg (CfgNode): Stores the configuration object for later use.
        is_train (bool): Indicates whether the mapper is in training mode.
        logger (Logger): Logger instance for logging messages.
    """

    def __init__(self, cfg, is_train=True, augmentations=None, recompute_boxes=False):
        if augmentations is None:
            augmentations = []

        # Initialize the base DatasetMapper class with provided parameters
        super().__init__(is_train=is_train,
                         augmentations=augmentations,
                         image_format=cfg.INPUT.FORMAT,
                         use_instance_mask=cfg.MODEL.MASK_ON,
                         use_keypoint=cfg.MODEL.KEYPOINT_ON,
                         instance_mask_format=cfg.INPUT.MASK_FORMAT,
                         keypoint_hflip_indices=None,
                         precomputed_proposal_topk=None,
                         recompute_boxes=recompute_boxes)
        self.cfg = cfg
        self.is_train = is_train
        self.logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        self.logger.info(f"[FlexibleDatasetMapper] Augmentations used in {mode}: {augmentations}")

    def __call__(self, dataset_dict):
        """
        Process a single dataset dictionary, applying the necessary transformations and augmentations.

        Args:
            dataset_dict (dict): A dictionary containing data for a single dataset item, including
                                 file names and metadata.

        Returns:
            dict: The processed dataset dictionary, or None if there was an error.
        """
        if dataset_dict is None:
            self.logger.warning("Received None for dataset_dict, skipping this entry.")
            return None

        if self.cfg.IMGMODE == "rgb":
            return super().__call__(dataset_dict)

        try:
            # Handle multi-band image loading using rasterio
            with rasterio.open(dataset_dict["file_name"]) as src:
                img = src.read()
                if img is None:
                    raise ValueError(f"Image data is None for file: {dataset_dict['file_name']}")
                # Transpose image dimensions to match expected format (H, W, C)
                img = np.transpose(img, (1, 2, 0)).astype("float32")

            # Basic band-count guard for multispectral inputs
            expected_bands = int(getattr(self.cfg.INPUT, "NUM_IN_CHANNELS", img.shape[2]))
            if img.shape[2] != expected_bands:
                self.logger.warning(
                    f"Loaded image has {img.shape[2]} bands but cfg expects {expected_bands}. "
                    "This may cause a model input mismatch."
                )

            # Size check similar to utils.check_image_size
            if img.shape[:2] != (dataset_dict.get("height"), dataset_dict.get("width")):
                self.logger.warning(
                    f"""Image size {img.shape[:2]} does not match expected size {(dataset_dict.get('height'),
                                                                                dataset_dict.get('width'))}.""")

            # Otherwise, handle custom multi-band logic
            aug_input = T.AugInput(img)
            transforms = self.augmentations(aug_input)  # Apply the augmentations
            img = aug_input.image

            dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)))

            # Handle semantic segmentation if present
            if "sem_seg_file_name" in dataset_dict:
                sem_seg_gt = utils.read_image(dataset_dict.pop("sem_seg_file_name"), "L").squeeze(2)
                dataset_dict["sem_seg"] = torch.as_tensor(sem_seg_gt.astype("long"))

            if not self.is_train:
                # If not in training mode, remove annotations and segmentation file names
                dataset_dict.pop("annotations", None)
                dataset_dict.pop("sem_seg_file_name", None)
                return dataset_dict

            if "annotations" in dataset_dict:
                # Apply the transformations to the annotations
                self._transform_annotations(dataset_dict, transforms, img.shape[:2])

            return dataset_dict

        except Exception as e:
            file_name = dataset_dict.get('file_name', 'unknown') if dataset_dict else 'unknown'
            self.logger.error(f"Error processing {file_name}: {e}")
            return None


class LossEvalHook(HookBase):
    """
    A custom hook for evaluating loss during training and managing model checkpoints based on evaluation metrics.

    This hook is designed to:
    - Perform inference on a dataset similarly to an Evaluator.
    - Calculate and log the loss metric during training.
    - Save the best model checkpoint based on a specified evaluation metric (e.g., AP50).
    - Implement early stopping if the evaluation metric does not improve over a specified number of evaluations.

    Attributes:
        _model: The model to evaluate.
        _period: Number of iterations between evaluations.
        _data_loader: The data loader used for evaluation.
        patience: Number of evaluation periods to wait before early stopping.
        iter: Tracks the number of evaluations since the last improvement in the evaluation metric.
        max_ap: The best evaluation metric (e.g., AP50) achieved during training.
        best_iter: The iteration at which the best evaluation metric was achieved.
    """

    def __init__(self, eval_period, model, data_loader, patience):
        """
        Initialize the LossEvalHook.

        Args:
            eval_period (int): The number of iterations between evaluations.
            model (torch.nn.Module): The model to evaluate.
            data_loader (torch.utils.data.DataLoader): The data loader for evaluation.
            patience (int): The number of evaluation periods to wait for improvement before early stopping.
        """
        self._model = model
        self._period = eval_period
        self._data_loader = data_loader
        self.patience = patience
        self.iter = 0
        self.max_ap = 0
        self.best_iter = 0

    def _do_loss_eval(self):
        """
        Perform inference on the dataset and calculate the average loss.

        This method is adapted from `inference_on_dataset` in Detectron2's evaluator.
        It also calculates and logs the AP50 metric and updates the best model checkpoint if needed.

        Returns:
            list: A list of loss values for each batch in the dataset.
        """
        total = len(self._data_loader)
        num_warmup = min(5, total - 1)

        start_time = time.perf_counter()
        total_compute_time = 0
        losses = []
        for idx, inputs in enumerate(self._data_loader):
            if idx == num_warmup:
                # Reset the start time after the warm-up phase
                start_time = time.perf_counter()
                total_compute_time = 0
            start_compute_time = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_compute_time += time.perf_counter() - start_compute_time
            iters_after_start = idx + 1 - num_warmup * int(idx >= num_warmup)
            seconds_per_img = total_compute_time / iters_after_start
            if idx >= num_warmup * 2 or seconds_per_img > 5:
                # Log progress and estimated time remaining
                total_seconds_per_img = (time.perf_counter() - start_time) / iters_after_start
                eta = datetime.timedelta(seconds=int(total_seconds_per_img * (total - idx - 1)))
                log_every_n_seconds(
                    logging.INFO,
                    "Loss on Validation  done {}/{}. {:.4f} s / img. ETA={}".format(idx + 1, total, seconds_per_img,
                                                                                    str(eta)),
                    n=5,
                )
            # Calculate loss for the current batch
            loss_batch = self._get_loss(inputs)
            losses.append(loss_batch)

        mean_loss = np.mean(losses)

        # Calculate the average AP50 across datasets if multiple datasets are used for testing
        if len(self.trainer.cfg.DATASETS.TEST) > 1:
            APs = []
            for dataset in self.trainer.cfg.DATASETS.TEST:
                APs.append(self.trainer.test(self.trainer.cfg, self.trainer.model)[dataset]["segm"]["AP50"])
            AP = sum(APs) / len(APs)
        else:
            AP = self.trainer.test(self.trainer.cfg, self.trainer.model)["segm"]["AP50"]

        print("Av. segm AP50 =", AP)

        # Store the calculated loss and AP50 in the trainer's storage
        self.trainer.APs.append(AP)
        self.trainer.storage.put_scalar("validation_loss", mean_loss)
        self.trainer.storage.put_scalar("validation_ap", AP)
        comm.synchronize()

        return losses

    def _get_loss(self, data):
        """
        Compute the loss for a given batch of data.

        Args:
            data (dict): A batch of input data.

        Returns:
            float: The total loss for the batch.
        """
        metrics_dict = self._model(data)
        # Detach and move to CPU for logging
        metrics_dict = {
            k: v.detach().cpu().item() if isinstance(v, torch.Tensor) else float(v)
            for k, v in metrics_dict.items()
        }
        total_losses_reduced = sum(loss for loss in metrics_dict.values())
        return total_losses_reduced

    def after_step(self):
        """
        Hook to be called after each training iteration to evaluate the model and manage checkpoints.

        - Evaluates the model at regular intervals.
        - Saves the best model checkpoint based on the AP50 metric.
        - Implements early stopping if the AP50 does not improve after a set number of evaluations.
        """
        next_iter = self.trainer.iter + 1
        is_final = next_iter == self.trainer.max_iter
        if is_final or (self._period > 0 and next_iter % self._period == 0):
            self._do_loss_eval()
            # Check if the current AP50 is the best so far
            if self.max_ap < self.trainer.APs[-1]:
                self.iter = 0
                self.max_ap = self.trainer.APs[-1]
                # Save the current best model
                self.trainer.checkpointer.save("model_" + str(len(self.trainer.APs)))
                self.best_iter = self.trainer.iter
            else:
                self.iter += 1
        if self.iter == self.patience:
            # Early stopping condition met
            self.trainer.early_stop = True
            print("Early stopping occurs in iter {}, max ap is {}".format(self.best_iter, self.max_ap))
        self.trainer.storage.put_scalars(timetest=12)

    def after_train(self):
        """
        Hook to be called after training is complete to load the best model checkpoint based on AP50.

        - Selects and loads the model checkpoint with the best AP50.
        """
        if not self.trainer.APs:
            print("No APs were recorded during training. Skipping model selection.")
            return
        # Select the model with the best AP50
        index = self.trainer.APs.index(max(self.trainer.APs)) + 1
        # Error handling for checkpoint loading, with a sleep to ensure file availability in CI environments
        time.sleep(15)
        self.trainer.checkpointer.load(self.trainer.cfg.OUTPUT_DIR + '/model_' + str(index) + '.pth')


class VisualizerHook(HookBase):

    def __init__(self, eval_period, model, data_loader, img_per_dataset=6):
        """
        Initialize the VisualizerHook.

        Args:
            eval_period (int): The number of iterations between evaluations.
            model (torch.nn.Module): The model to evaluate.
            data_loader (torch.utils.data.DataLoader): The data loader for evaluation.
            patience (int): The number of evaluation periods to wait for improvement before early stopping.
        """
        self._model = model
        self._period = eval_period
        self._data_loader = data_loader
        self.img_per_dataset = img_per_dataset
        self.iter = 0
        self.time_wasted = 0

    def after_step(self):
        """
        Hook to be called after each training iteration to evaluate the model and manage checkpoints.

        - Evaluates the model at regular intervals.
        - Saves the best model checkpoint based on the AP50 metric.
        - Implements early stopping if the AP50 does not improve after a set number of evaluations.
        """
        next_iter = self.trainer.iter + 1
        is_final = next_iter == self.trainer.max_iter
        if is_final or (self._period > 0 and next_iter % self._period == 0):
            storage = get_event_storage()
            start_time = time.perf_counter()
            with torch.no_grad():
                self._model.eval()
                amounts = {}
                for batched_inputs in self._data_loader:
                    for img_data in batched_inputs:
                        folder_path = "/".join(img_data["file_name"].split('/')[:-1])
                        if folder_path not in amounts:
                            amounts[folder_path] = 0
                        if amounts[folder_path] >= self.img_per_dataset:
                            continue
                        amounts[folder_path] += 1

                        output = self._model.inference([img_data])[0]
                        img = img_data["image"]
                        img = nn.functional.interpolate(img.unsqueeze(0),
                                                        size=output["instances"].image_size).squeeze(0)
                        img = np.transpose(img[:3], (1, 2, 0))
                        metadata = MetadataCatalog.get(self.trainer.cfg.DATASETS.TEST[0])
                        v = Visualizer(img, metadata=metadata, scale=1)
                        # v = v.draw_instance_predictions(output['instances'][output['instances'].scores > 0.5].to("cpu"))

                        masks = output["instances"].pred_masks.to("cpu").numpy()
                        scores = output["instances"].scores.to("cpu").numpy()

                        geoms = []
                        for m in masks:
                            shapes = list(rasterio.features.shapes(m.astype("uint8")))
                            polygons = [geom.shape(s[0]) for s in shapes if s[1] == 1]
                            if len(polygons) > 0:
                                geoms.append(geom.MultiPolygon(polygons) if len(polygons) > 1 else polygons[0])
                            else:
                                geoms.append(None)

                        gdf = gpd.GeoDataFrame(
                            data={
                                "Confidence_score": scores,
                                "indices": list(range(len(scores)))
                            },
                            geometry=geoms,
                            crs="EPSG:3857")

                        gdf = clean_crowns(gdf, iou_threshold=0.3, confidence=0.3, area_threshold=0, verbose=False)

                        v = v.draw_instance_predictions(output['instances'][list(gdf["indices"])].to("cpu"))

                        image = cv2.cvtColor(v.get_image(), cv2.COLOR_BGR2RGB)

                        if self.trainer.cfg.IMGMODE == "rgb":
                            image = np.transpose(image.astype("uint8"), (2, 0, 1))
                        else:  # ms
                            image = np.transpose(image.astype("uint8"), (2, 0, 1))[[1, 0, 2]]

                        storage.put_image(f"val/prediction/{img_data['file_name'].split('/')[-1]}", image)

                self._model.train()
            total_time = time.perf_counter() - start_time
            self.time_wasted += total_time
            print("Visualizing sample validation images took", total_time, "seconds")
            storage.put_scalar("time/visualizing_val_imgs", total_time)
            storage.put_scalar("time/visualizing_val_imgs_total", self.time_wasted)


# See https://jss367.github.io/data-augmentation-in-detectron2.html for data augmentation advice
class MyTrainer(DefaultTrainer):
    """
    Custom Trainer class that extends the DefaultTrainer.

    This trainer adds flexibility for handling different image types (e.g., RGB and multi-band images)
    and custom training behavior, such as early stopping and specialized data augmentation strategies.

    Args:
        cfg (CfgNode): Configuration object containing the model and dataset configurations.
        patience (int): Number of evaluation periods to wait for improvement before early stopping.
    """

    def __init__(self, cfg, patience):  # noqa: D107
        self.patience = patience
        super().__init__(cfg)

    def train(self):
        """
        Run the training loop.

        This method overrides the DefaultTrainer's train method to include early stopping and
        custom logging of Average Precision (AP) metrics.

        Returns:
            OrderedDict: Results from evaluation, if evaluation is enabled. Otherwise, None.
        """

        start_iter = self.start_iter
        max_iter = self.max_iter
        logger = logging.getLogger(__name__)
        logger.info("Starting training from iteration {}".format(start_iter))

        self.iter = self.start_iter = start_iter
        self.max_iter = max_iter
        self.early_stop = False
        self.APs = []

        with EventStorage(start_iter) as self.storage:
            try:
                self.before_train()
                for self.iter in range(start_iter, max_iter):
                    self.before_step()
                    self.run_step()
                    self.after_step()
                    if self.early_stop:
                        break
                # self.iter == max_iter can be used by `after_train` to
                # tell whether the training successfully finished or failed
                # due to exceptions.
                self.iter += 1
            except Exception:
                logger.exception("Exception during training:")
                raise
            finally:
                self.after_train()
        # Verify the results if testing is enabled and this is the main process
        if len(self.cfg.TEST.EXPECTED_RESULTS) and comm.is_main_process():
            assert hasattr(self, "_last_eval_results"), "No evaluation results obtained during training!"
            verify_results(self.cfg, self._last_eval_results)
            return self._last_eval_results

    def resume_or_load(self, resume=True):
        """
        If `resume==True` and `cfg.OUTPUT_DIR` contains the last checkpoint (defined by
        a `last_checkpoint` file), resume from the file. Resuming means loading all
        available states (eg. optimizer and scheduler) and update iteration counter
        from the checkpoint. ``cfg.MODEL.WEIGHTS`` will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `cfg.MODEL.WEIGHTS` (but will not load other states) and start
        from iteration 0.

        Args:
            resume (bool): whether to do resume or not
        """
        self.checkpointer.resume_or_load(self.cfg.MODEL.WEIGHTS, resume=resume)
        if resume and self.checkpointer.has_checkpoint():
            # The checkpoint stores the training iteration that just finished, thus we start
            # at the next iteration
            self.start_iter = self.iter + 1

        # The conv1 channel-check and weight-patching logic below only applies to
        # ResNet-based backbones.  ViT backbones (e.g. DINOv2 ViTDet) do not have
        # backbone.bottom_up.stem.conv1, so we skip this block for them.
        _is_resnet_backbone = hasattr(self.model, "backbone") and hasattr(
            getattr(self.model.backbone, "bottom_up", None), "stem"
        )

        if _is_resnet_backbone:
            # Early guard for MS: expected channels vs model conv1
            try:
                desired_channels = int(getattr(self.cfg.INPUT, "NUM_IN_CHANNELS", 3))
                model_in_channels = int(self.model.backbone.bottom_up.stem.conv1.weight.shape[1])
            except Exception:
                desired_channels = 3
                model_in_channels = 3

            if self.cfg.IMGMODE == "ms" and desired_channels != model_in_channels:
                raise RuntimeError(
                    f"Input channel mismatch: cfg expects {desired_channels} bands for multispectral input, "
                    f"but model conv1 expects {model_in_channels}. Please adapt the backbone's first conv to "
                    f"{desired_channels} channels or use 3-band inputs."
                )

        if self.cfg.MODEL.WEIGHTS and _is_resnet_backbone:
            device = self.model.backbone.bottom_up.stem.conv1.weight.device
            req_grad = self.model.backbone.bottom_up.stem.conv1.weight.requires_grad
            d_type = self.model.backbone.bottom_up.stem.conv1.weight.dtype

            path = self.checkpointer.path_manager.get_local_path(
                urlparse(self.cfg.MODEL.WEIGHTS)._replace(query="").geturl())
            print("Path to model weights to be loaded: ", path)

            if path.endswith(".pth"):
                checkpoint = torch.load(
                    path, map_location=torch.device('cpu'))['model']['backbone.bottom_up.stem.conv1.weight'].to(
                        self.model.backbone.bottom_up.stem.conv1.weight.device)
            elif path.endswith(".pkl"):
                with open(path, "rb") as f:
                    raw_contents = pickle.load(f)
                    checkpoint = torch.tensor(raw_contents["model"]["backbone.bottom_up.stem.conv1.weight"],
                                              dtype=d_type,
                                              device=device,
                                              requires_grad=req_grad)
            else:
                raise FileNotFoundError(f"Checkpoint file {path} ending not recognized.")

            input_channels_in_checkpoint = checkpoint.shape[1]
            input_channels_in_model = self.model.backbone.bottom_up.stem.conv1.weight.shape[1]
            if input_channels_in_checkpoint != input_channels_in_model:
                logger = logging.getLogger("detectree2")
                if input_channels_in_checkpoint != 3:
                    logger.warning(
                        "Input channel modification only works if checkpoint was trained on RGB images (3 channels). "
                        "The first three channels will be copied and then repeated in the model."
                    )
                logger.warning(
                    "Mismatch in input channels in checkpoint and model, meaning fvcommon would not have been able "
                    "to automatically load them. Adjusting weights for 'backbone.bottom_up.stem.conv1.weight' manually."
                )
                with torch.no_grad():
                    self.model.backbone.bottom_up.stem.conv1.weight[:, :3] = checkpoint[:, :3]
                # Do not silently expand conv1 here; rely on explicit model adaptation for MS
                self.model.backbone.bottom_up.stem.conv1.weight.to(device)
                self.model.backbone.bottom_up.stem.conv1.weight.requires_grad = req_grad

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Build the evaluator for the model.

        Args:
            cfg (CfgNode): Configuration object.
            dataset_name (str): Name of the dataset to evaluate.
            output_folder (str, optional): Directory to save evaluation results. Defaults to "eval".

        Returns:
            COCOEvaluator: An evaluator for COCO-style datasets.
        """
        if output_folder is None:
            os.makedirs("eval", exist_ok=True)
            output_folder = "eval"
        return COCOEvaluator(dataset_name, cfg, True, output_folder)

    def build_hooks(self):
        """
        Build the training hooks, including the custom LossEvalHook.

        This method adds a custom hook for evaluating the model's loss during training, with support for
        early stopping based on the AP50 metric.

        Returns:
            list: A list of hooks to be used during training.
        """
        hooks = super().build_hooks()

        # Validation always uses a deterministic, config-based resize
        eval_min = getattr(self.cfg.INPUT, "MIN_SIZE_TRAIN", 1000)
        if isinstance(eval_min, (list, tuple)):
            eval_min = eval_min[0] if len(eval_min) > 0 else 1000
        eval_max = getattr(self.cfg.INPUT, "MAX_SIZE_TRAIN", int(eval_min * 1.333))
        augmentations = [T.ResizeShortestEdge([eval_min, eval_min], eval_max)]

        if self.cfg.VALIDATION_VIS_PERIOD != 0:
            hooks.insert(
                -1,
                VisualizerHook(
                    self.cfg.VALIDATION_VIS_PERIOD,
                    self.model,
                    build_detection_test_loader(self.cfg, self.cfg.DATASETS.TEST,
                                                FlexibleDatasetMapper(self.cfg, True, augmentations=augmentations)),
                ),
            )

        # Insert the custom LossEvalHook before the last hook (typically the evaluation hook)
        hooks.insert(
            -1,
            LossEvalHook(
                self.cfg.TEST.EVAL_PERIOD,
                self.model,
                build_detection_test_loader(self.cfg, self.cfg.DATASETS.TEST,
                                            FlexibleDatasetMapper(self.cfg, True, augmentations=augmentations)),
                self.patience,
            ),
        )
        return hooks

    @classmethod
    def build_train_loader(cls, cfg):
        """
        Build the training data loader with support for custom augmentations and image types.

        This method configures the data loader to apply specific augmentations depending on the image mode
        (RGB or multi-band) and resize strategy defined in the configuration.

        Args:
            cfg (CfgNode): Configuration object.

        Returns:
            DataLoader: A data loader for the training dataset.
        """

        # Define basic augmentations including rotation and flipping
        augmentations = [
            T.RandomRotation(angle=[0, 360], expand=False),
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
        ]

        # Additional augmentations for RGB images
        if cfg.IMGMODE == "rgb":
            augmentations.extend([
                T.RandomBrightness(0.7, 1.5),
                T.RandomLighting(0.7),
                T.RandomContrast(0.6, 1.3),
                T.RandomSaturation(0.8, 1.4)
            ])

        # Add resizing augmentations based on the resize strategy
        min_size = getattr(cfg.INPUT, "MIN_SIZE_TRAIN", 1000)
        if isinstance(min_size, (list, tuple)):
            min_size = min_size[0] if len(min_size) > 0 else 1000
        max_size = getattr(cfg.INPUT, "MAX_SIZE_TRAIN", int(min_size * 1.333))

        is_vitdet = cfg.MODEL.BACKBONE.NAME == "build_vitdet_dinov2_backbone"
        recompute_boxes = False

        if cfg.RESIZE == "fixed":
            augmentations.append(T.ResizeShortestEdge([min_size, min_size], max_size))
        elif cfg.RESIZE in ("random", "rand_fixed"):
            if cfg.RESIZE == "random":
                size = None
                for i, datas in enumerate(DatasetCatalog.get(cfg.DATASETS.TRAIN[0])):
                    location = datas['file_name']
                    try:
                        img = cv2.imread(location)
                        if img is not None:
                            size = img.shape[0]
                        else:
                            with rasterio.open(location) as src:
                                size = src.height
                    except Exception as e:
                        print(f"Error loading image {location}: {e}")
                        continue
                    break
                if size is None:
                    raise ValueError("Failed to determine image size for random resize")
                target = size
            else:
                target = min_size

            augmentations.append(T.ResizeScale(0.6, 1.4, target, target))

            if is_vitdet:
                augmentations.append(
                    T.FixedSizeCrop(crop_size=(min_size, min_size), pad=False)
                )
                recompute_boxes = True

        return build_detection_train_loader(
            cfg,
            mapper=FlexibleDatasetMapper(
                cfg,
                is_train=True,
                augmentations=augmentations,
                recompute_boxes=recompute_boxes,
            ),
        )

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """
        Build the test data loader.

        This method configures the data loader for evaluation, using the FlexibleDatasetMapper
        to handle custom augmentations and image types.

        Args:
            cfg (CfgNode): Configuration object.
            dataset_name (str): Name of the dataset to load for testing.

        Returns:
            DataLoader: A data loader for the test dataset.
        """
        return build_detection_test_loader(cfg, dataset_name, mapper=FlexibleDatasetMapper(cfg, is_train=False))


def get_tree_dicts(directory: str | Path, class_mapping: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    """Get the tree dictionaries.

    Args:
        directory: Path to directory
        classes: List of classes to include
        classes_at: Signifies which column (if any) corresponds to the class labels

    Returns:
        List of dictionaries corresponding to segmentations of trees. Each dictionary includes
        bounding box around tree and points tracing a polygon around a tree.
    """

    dataset_dicts = []

    for json_file in Path(directory).glob("*.geojson"):
        with open(json_file) as f:
            img_anns = json.load(f)

        record: Dict[str, Any] = {}
        file_path = Path(img_anns["imagePath"])

        # Make sure we have the correct height and width
        # If image path ends in .png use cv2 to get height and width else if image path ends in .tif use rasterio
        if file_path.suffix == ".png":
            img = cv2.imread(str(file_path))
            if img is None:
                continue
            height, width = img.shape[:2]
        elif file_path.suffix == ".tif":
            with rasterio.open(str(file_path)) as src:
                height, width = src.shape

        record["file_name"] = str(file_path)
        record["height"] = height
        record["width"] = width
        record["image_id"] = str(file_path)[0:400]
        record["annotations"] = {}
        # print(filename[0:400])

        objs = []
        for features in img_anns["features"]:
            anno = features["geometry"]
            if anno["type"] != "Polygon" and anno["type"] != "MultiPolygon":
                print("Skipping annotation of type", anno["type"], "in file", file_path)
                continue
            px = [a[0] for a in anno["coordinates"][0]]
            py = [height - a[1] for a in anno["coordinates"][0]]
            poly = [(x, y) for x, y in zip(px, py)]
            poly = [p for x in poly for p in x]

            # If class mapping is provided, use it; otherwise, default to "tree"
            if class_mapping:
                category_id = class_mapping[features["properties"]["status"]]
            else:
                category_id = 0  # Default to "tree" if no class mapping is provided

            obj = {
                "bbox": [
                    np.min(np.array(px)),
                    np.min(np.array(py)),
                    np.max(np.array(px)),
                    np.max(np.array(py)),
                ],
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": [poly],
                "category_id": category_id,
                "iscrowd": 0,
            }

            objs.append(obj)

        record["annotations"] = objs if objs else []
        dataset_dicts.append(record)

    return dataset_dicts


def combine_dicts(root_dir: str | Path,
                  val_dir: int,
                  mode: str = "train",
                  class_mapping: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    """
    Combine dictionaries from different directories based on the specified mode.

    This function aggregates tree dictionaries from multiple directories within a root directory.
    Depending on the mode, it either combines dictionaries from all directories,
    all except a specified validation directory, or only from the validation directory.

    Args:
        root_dir (str | Path): The root directory containing subdirectories with tree dictionaries.
        val_dir (int): The index (1-based) of the validation directory to exclude or use depending on the mode.
        mode (str, optional): The mode of operation. Can be "train", "val", or "full".
                              "train" excludes the validation directory,
                              "val" includes only the validation directory,
                              and "full" includes all directories. Defaults to "train".
        class_mapping: A dictionary mapping class labels to category indices (optional).

    Returns:
        List of combined dictionaries from the specified directories.
    """
    # Get the list of directories within the root directory
    root_dir = Path(root_dir)
    train_dirs = [d for d in root_dir.iterdir() if d.is_dir()]
    # Handle the different modes for combining dictionaries
    if mode == "train":
        # Exclude the validation directory from the list of directories
        del train_dirs[(val_dir - 1)]
        tree_dicts = []
        for d in train_dirs:
            # Combine dictionaries from all directories except the validation directory
            tree_dicts += get_tree_dicts(d, class_mapping=class_mapping)
    elif mode == "val":
        # Use only the validation directory
        tree_dicts = get_tree_dicts(train_dirs[(val_dir - 1)], class_mapping=class_mapping)
    elif mode == "full":
        # Combine dictionaries from all directories, including the validation directory
        tree_dicts = []
        for d in train_dirs:
            tree_dicts += get_tree_dicts(d, class_mapping=class_mapping)
    return tree_dicts


def get_filenames(directory: str | Path):
    """Get the file names from the directory, handling both RGB (.png) and multispectral (.tif) images.

    Args:
        directory (str | Path): Directory of images to be predicted on.

    Returns:
        tuple: A tuple containing:
            - dataset_dicts (list): List of dictionaries with 'file_name' keys.
            - mode (str): 'rgb' if .png files are used, 'ms' if .tif files are used.
    """
    directory = Path(directory)

    # Get list of .png and .tif files
    png_files = list(directory.glob("*.png"))
    tif_files = list(directory.glob("*.tif"))

    if png_files and tif_files:
        # Both .png and .tif files are present, select only .png files
        files = png_files
        mode = "rgb"
    elif png_files:
        # Only .png files are present
        files = png_files
        mode = "rgb"
    elif tif_files:
        # Only .tif files are present
        files = tif_files
        mode = "ms"
    else:
        # No image files found
        files = []
        mode = None

    dataset_dicts = [{"file_name": str(f)} for f in files]
    return dataset_dicts, mode


def register_train_data(train_location, name: str = "tree", val_fold=None, class_mapping_file=None):
    """Register data for training and (optionally) validation.

    Args:
        train_location: Directory containing training folds.
        name: Name to register the dataset.
        val_fold: Validation fold index (optional).
        class_mapping_file: Path to the class mapping file (json or pickle).
    """
    # Load the class mapping from file if provided
    class_mapping = None
    if class_mapping_file:
        class_mapping = load_class_mapping(class_mapping_file)
        thing_classes = list(class_mapping.keys())  # Convert dictionary to list of class names
        print(f"Class mapping loaded: {class_mapping}")  # Debugging step
    else:
        thing_classes = ["tree"]

    if val_fold is not None:
        for d in ["train", "val"]:
            DatasetCatalog.register(name + "_" + d,
                                    lambda d=d: combine_dicts(train_location, val_fold, d, class_mapping=class_mapping))
            MetadataCatalog.get(name + "_" + d).set(thing_classes=thing_classes)
    else:
        DatasetCatalog.register(name + "_" + "full",
                                lambda d=d: combine_dicts(train_location, 0, "full", class_mapping=class_mapping))
        MetadataCatalog.get(name + "_" + "full").set(thing_classes=thing_classes)


def get_classes(out_dir):
    """Function that will read the classes that are recorded during tiling.

    Args:
        out_dir: directory where classes.txt is located

    Returns:
        list of classes
    """
    list = []
    classes_txt = out_dir + 'classes.txt'
    # open file and read the content in a list
    with open(classes_txt, 'r') as fp:
        for line in fp:
            # remove linebreak from a current name
            # linebreak is the last character of each line
            x = line[:-1]
            # add current item to the list
            list.append(x)
    return (list)


def remove_registered_data(name="tree"):
    """Remove registered data from catalog.

    Args:
        name: string of named registered data
    """
    for d in ["train", "val"]:
        DatasetCatalog.remove(name + "_" + d)
        MetadataCatalog.remove(name + "_" + d)


def register_test_data(test_location, name="tree"):
    """Register data for testing.

    Args:
        test_location: directory containing test data
        name: string to name data
    """
    d = "test"

    class_mapping = None
    if class_mapping_file:
        class_mapping = load_class_mapping(class_mapping_file)
        thing_classes = list(class_mapping.keys())  # Convert dictionary to list of class names
        print(f"Class mapping loaded: {class_mapping}")  # Debugging step
    else:
        thing_classes = ["tree"]

    DatasetCatalog.register(name + "_" + d, lambda d=d: get_tree_dicts(test_location, class_mapping))
    MetadataCatalog.get(name + "_" + d).set(thing_classes=thing_classes)


def load_json_arr(json_path):
    """Load json array.

    Args:
        json_path: path to json file
    """
    lines = []
    with open(json_path, "r") as f:
        for line in f:
            lines.append(json.loads(line))
    return lines


def setup_cfg(
    base_model: str = "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml",
    trains=("trees_train", ),
    tests=("trees_val", ),
    update_model=None,
    workers=2,
    ims_per_batch=2,
    gamma=0.1,
    backbone_freeze=3,
    warm_iter=120,
    momentum=0.9,
    batch_size_per_im=1024,
    base_lr=0.0003389,
    weight_decay=0.001,
    max_iter=1000,
    eval_period=100,
    out_dir="./train_outputs",
    resize="fixed",  # "fixed" or "random" or "rand_fixed"
    imgmode="rgb",
    num_bands=3,
    class_mapping_file=None,
    visualize_training=False,
    backbone: str = "resnet",
    vitdet_img_size: int = 1008,
):
    """Set up config object # noqa: D417.

    Args:
        base_model: base pre-trained model from detectron2 model_zoo
        trains: names of registered data to use for training
        tests: names of registered data to use for evaluating models
        update_model: updated pre-trained model from detectree2 model_garden
        workers: number of workers for dataloader
        ims_per_batch: number of images per batch
        gamma: gamma for learning rate scheduler
        backbone_freeze: backbone layer to freeze
        warm_iter: number of iterations for warmup
        momentum: momentum for optimizer
        batch_size_per_im: batch size per image
        base_lr: base learning rate
        weight_decay: weight decay for optimizer
        max_iter: maximum number of iterations
        num_classes: number of classes
        eval_period: number of iterations between evaluations
        out_dir: directory to save outputs
        resize: resize strategy for images
        imgmode: image mode (rgb or multispectral)
        num_bands: number of bands in the image
        class_mapping_file: path to class mapping file
        visualize_training: whether to visualize training. Images can be accessed via TensorBoard
        backbone: backbone architecture to use. "resnet" for the default R-101-FPN,
            or "vitdet_dinov2" for DINOv2 ViT-L/14 with SimpleFeaturePyramid.
        vitdet_img_size: input resolution for the ViTDet backbone. Must be a
            multiple of 16.  Default 1008 (nearest multiple of 16 to 1000).
            Gradient checkpointing is auto-enabled when >= 1008.
    """

    # Load the class mapping if provided
    if class_mapping_file:
        class_mapping = load_class_mapping(class_mapping_file)
        num_classes = len(class_mapping)  # Set the number of classes based on the mapping
    else:
        num_classes = 1  # Default to 1 class if no mapping is provided

    # Validate the resize parameter
    if resize not in {"fixed", "random", "rand_fixed"}:
        raise ValueError(f"Invalid resize option '{resize}'. Must be 'fixed', 'random', or 'rand_fixed'.")

    if backbone not in {"resnet", "vitdet_dinov2"}:
        raise ValueError(f"Invalid backbone '{backbone}'. Must be 'resnet' or 'vitdet_dinov2'.")

    if backbone == "vitdet_dinov2":
        if vitdet_img_size % 16 != 0:
            raise ValueError(
                f"vitdet_img_size must be divisible by the patch size (16), "
                f"got {vitdet_img_size}."
            )
        if vitdet_img_size % 112 != 0:
            logging.getLogger(__name__).warning(
                "vitdet_img_size=%d is not a multiple of 112 (lcm of patch_size=16 "
                "and window_size=14). Recommended values: 672, 784, 896, 1008, 1120.",
                vitdet_img_size,
            )

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(base_model))
    cfg.DATASETS.TRAIN = trains
    cfg.DATASETS.TEST = tests
    cfg.DATALOADER.NUM_WORKERS = workers
    cfg.SOLVER.IMS_PER_BATCH = ims_per_batch
    cfg.SOLVER.GAMMA = gamma
    cfg.MODEL.BACKBONE.FREEZE_AT = backbone_freeze
    cfg.SOLVER.WARMUP_ITERS = warm_iter
    cfg.SOLVER.MOMENTUM = momentum
    cfg.MODEL.RPN.BATCH_SIZE_PER_IMAGE = batch_size_per_im
    cfg.SOLVER.WEIGHT_DECAY = weight_decay
    cfg.SOLVER.BASE_LR = base_lr
    cfg.OUTPUT_DIR = out_dir
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    if update_model is not None:
        cfg.MODEL.WEIGHTS = update_model
    else:
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(base_model)

    cfg.SOLVER.IMS_PER_BATCH = ims_per_batch
    cfg.SOLVER.BASE_LR = base_lr
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.TEST.EVAL_PERIOD = eval_period
    cfg.RESIZE = resize
    cfg.INPUT.MIN_SIZE_TRAIN = 1000
    cfg.INPUT.MAX_SIZE_TRAIN = 1333
    cfg.INPUT.MIN_SIZE_TEST = 1000
    cfg.INPUT.MAX_SIZE_TEST = 1333
    cfg.IMGMODE = imgmode  # "rgb" or "ms" (multispectral)
    # Track intended input channels for early validation
    cfg.INPUT.NUM_IN_CHANNELS = num_bands

    # --- DINOv2 ViTDet backbone configuration ---
    if backbone == "vitdet_dinov2":
        # Trigger backbone registration
        import detectree2.models.backbone_dinov2  # noqa: F401

        cfg.MODEL.BACKBONE.NAME = "build_vitdet_dinov2_backbone"
        cfg.MODEL.BACKBONE.FREEZE_AT = 0  # Not applicable to ViT

        # DINOv2 uses ImageNet RGB normalisation (0-255 scale)
        cfg.MODEL.PIXEL_MEAN = [123.675, 116.28, 103.53]
        cfg.MODEL.PIXEL_STD = [58.395, 57.12, 57.375]
        cfg.INPUT.FORMAT = "RGB"

        # Keep MODEL.WEIGHTS pointing to the COCO checkpoint so that the
        # RPN, box head, and mask head are initialized from COCO-pretrained
        # weights (the checkpointer will skip mismatched backbone keys).
        # DINOv2 backbone weights are loaded separately by the builder.
        # Only override MODEL.WEIGHTS if the user explicitly provides one.
        if update_model is not None:
            cfg.MODEL.WEIGHTS = update_model

        # ViT config keys consumed by build_vitdet_dinov2_backbone
        import types

        cfg.MODEL.VIT = types.SimpleNamespace(
            IMG_SIZE=vitdet_img_size,
            DROP_PATH=0.4,
            WINDOW_SIZE=14,
            USE_ACT_CHECKPOINT=vitdet_img_size >= 1008,
        )

        # Input resolution
        cfg.INPUT.MIN_SIZE_TRAIN = vitdet_img_size
        cfg.INPUT.MAX_SIZE_TRAIN = vitdet_img_size
        cfg.INPUT.MIN_SIZE_TEST = vitdet_img_size
        cfg.INPUT.MAX_SIZE_TEST = vitdet_img_size

        # Keep the default ROI head architecture (2FC box head, 4conv mask head)
        # so it's compatible with COCO-pretrained head weights.

        # Memory management: force batch_size=1 at high resolution
        if vitdet_img_size >= 1008:
            cfg.SOLVER.IMS_PER_BATCH = 1
        else:
            cfg.SOLVER.IMS_PER_BATCH = min(ims_per_batch, 2)

    if num_bands > 3:
        # Adjust PIXEL_MEAN and PIXEL_STD for the number of bands
        default_pixel_mean = cfg.MODEL.PIXEL_MEAN
        default_pixel_std = cfg.MODEL.PIXEL_STD
        # Extend or truncate the PIXEL_MEAN and PIXEL_STD based on num_bands
        cfg.MODEL.PIXEL_MEAN = (
            default_pixel_mean * (num_bands // len(default_pixel_mean))
            + default_pixel_mean[:num_bands % len(default_pixel_mean)])
        cfg.MODEL.PIXEL_STD = (
            default_pixel_std * (num_bands // len(default_pixel_std))
            + default_pixel_std[:num_bands % len(default_pixel_std)])
    if visualize_training:
        cfg.VALIDATION_VIS_PERIOD = eval_period
    else:
        cfg.VALIDATION_VIS_PERIOD = 0

    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False

    return cfg


def predictions_on_data(
    directory=None,
    predictor=DefaultPredictor,
    trees_metadata=None,
    save=True,
    scale=1,
    geos_exist=True,
    num_predictions=0,
):
    """Make predictions on test data and output them to the predictions folder.

    Args:
        directory (str): Directory containing test data.
        predictor (DefaultPredictor): The predictor object.
        trees_metadata: Metadata for trees.
        save (bool): Whether to save the predictions.
        scale (float): Scale of the image for visualization.
        geos_exist (bool): Determines if geojson files exist.
        num_predictions (int): Number of predictions to make.

    Returns:
        None
    """
    directory = Path(directory)
    pred_dir = directory / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    test_location = directory / "test"

    if geos_exist:
        dataset_dicts = get_tree_dicts(test_location)
        if len(dataset_dicts) > 0:
            sample_file = Path(dataset_dicts[0]["file_name"])
            _, mode = get_filenames(sample_file.parent)
        else:
            mode = None
    else:
        dataset_dicts, mode = get_filenames(test_location)

    # Decide how many items to predict on
    num_to_pred = len(dataset_dicts) if num_predictions == 0 else num_predictions

    for d in tqdm(random.sample(dataset_dicts, num_to_pred), desc='Predicting'):
        file_name = Path(d["file_name"])
        file_ext = file_name.suffix.lower()
        if file_ext == ".png":
            # RGB image, read with cv2
            img = cv2.imread(str(file_name))
            if img is None:
                print(f"Failed to read image {file_name} with cv2.")
                continue
            # Convert BGR to RGB for visualization
            img_vis = img[:, :, ::-1]
        elif file_ext == ".tif":
            # Multispectral image, read with rasterio
            with rasterio.open(file_name) as src:
                img = src.read()
                # Transpose to match expected format (H, W, C)
                img = np.transpose(img, (1, 2, 0))
            # For visualization, convert to RGB if possible
            img_vis = img[:, :, :3] if img.shape[2] >= 3 else img
        else:
            print(f"Unsupported file extension {file_ext} for file {file_name}")
            continue

        outputs = predictor(img)
        v = Visualizer(
            img_vis,
            metadata=trees_metadata,
            scale=scale,
            instance_mode=ColorMode.SEGMENTATION,
        )
        v = v.draw_instance_predictions(outputs["instances"].to("cpu"))

        # Create the output file name
        output_file = pred_dir / f"Prediction_{file_name.stem}.json"

        if save:
            # Save predictions to JSON file
            evaluations = instances_to_coco_json(outputs["instances"].to("cpu"), str(file_name))
            with output_file.open("w") as dest:
                json.dump(evaluations, dest)


def multiply_conv1_weights(model):
    """
    Modify the weights of the first convolutional layer (conv1) to accommodate a different number of input channels.

    This function adjusts the weights of the `conv1` layer in the model's backbone to support a custom number
    of input channels. It creates a new weight tensor with the desired number of input channels,
    and initializes it by repeating the weights of the original channels.

    Args:
        model (torch.nn.Module): The model containing the convolutional layer to modify.

    """
    with torch.no_grad():

        old_conv = model.backbone.bottom_up.stem.conv1
        old_weights = old_conv.weight.clone()  # shape: (out_channels, in_channels, height, width)

        # Preserve device + dtype
        device = old_weights.device
        dtype = old_weights.dtype
        out_channels, in_channels, kh, kw = old_weights.shape

        # Create a new weight tensor on the same device/dtype
        new_weights = torch.zeros((out_channels, in_channels, kh, kw), device=device, dtype=dtype)

        # Multiply weights round-robin
        for i in range(in_channels):
            new_weights[:, i, :, :] = old_weights[:, (i + 1) % 3, :, :] / (
                (in_channels // 3) + (1 if i % 3 < in_channels % 3 else 0))

        # Create a fresh Conv2d that has the correct shape
        new_conv = Conv2d(in_channels=in_channels,
                          out_channels=out_channels,
                          kernel_size=old_conv.kernel_size,
                          stride=old_conv.stride,
                          padding=old_conv.padding,
                          bias=old_conv.bias,
                          norm=old_conv.norm)
        new_conv.activation = old_conv.activation

        # Move the new conv onto the same device just to be sure....
        new_conv = new_conv.to(device, dtype)
        new_conv.weight.copy_(new_weights)

        # Replace conv1 in the model
        model.backbone.bottom_up.stem.conv1 = new_conv


def get_latest_model_path(output_dir: str | Path) -> str:
    """
    Find the model file with the highest index in the specified output directory.

    Args:
        output_dir (str | Path): The directory where the model files are stored.

    Returns:
        str: The path to the model file with the highest index.
    """
    # Regular expression to match model files with the pattern "model_X.pth"
    model_pattern = re.compile(r"model_(\d+)\.pth")

    # Find all files that match the pattern and extract their indices
    model_files = []
    output_dir = Path(output_dir)  # ADD THIS
    for f in output_dir.iterdir():
        match = model_pattern.match(f.name)
        if match:
            model_files.append((f, int(match.group(1))))

    if not model_files:
        raise FileNotFoundError(f"No model files found in the directory {output_dir}")

    # Sort the files by index in descending order and select the highest one
    latest_model_file = max(model_files, key=lambda x: x[1])[0]

    # Return the full path to the latest model file
    return str(latest_model_file)


if __name__ == "__main__":
    # Define paths to training data and optional class mapping file
    train_location = "/path/to/your/train/location"
    class_mapping_file = "/path/to/your/class_to_idx.json"  # Optional, can be None

    # Register the training and validation datasets using the class mapping
    # If class_mapping_file is not provided, defaults to "tree"
    register_train_data(train_location, "MyDataset", val_fold=1, class_mapping_file=class_mapping_file)

    # Set up model configuration, using the class mapping to determine the number of classes
    cfg = setup_cfg(
        base_model="COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml",
        trains=("MyDataset_train", ),
        tests=("MyDataset_val", ),
        max_iter=3000,
        out_dir="/path/to/output",
        class_mapping_file=class_mapping_file  # Optional
    )

    # Train the model
    trainer = MyTrainer(cfg, patience=4)
    trainer.resume_or_load(resume=False)
    trainer.train()
