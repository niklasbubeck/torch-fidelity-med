import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvmodels

from torch_fidelity.feature_extractor_base import FeatureExtractorBase
from torch_fidelity.helpers import vassert, text_to_dtype


# MedMNIST benchmark normalization: transforms.Normalize(mean=[.5], std=[.5]) on [0,1]
# tensors, i.e. mapping to [-1, 1]. Applied per channel (the 224 models are trained with
# as_rgb=True, so all datasets use a 3-channel stem regardless of native modality).
MEDMNIST_NORM_MEAN = 0.5
MEDMNIST_NORM_STD = 0.5

# Registered name -> (torchvision constructor, penultimate feature dimension).
MEDMNIST_BACKBONES = {
    "medmnist-resnet18": (tvmodels.resnet18, 512),
    "medmnist-resnet50": (tvmodels.resnet50, 2048),
}


class FeatureExtractorMedMNISTResNet(FeatureExtractorBase):
    INPUT_IMAGE_SIZE = 224

    def __init__(
        self,
        name,
        features_list,
        feature_extractor_weights_path=None,
        feature_extractor_internal_dtype=None,
        **kwargs,
    ):
        """
        MedMNIST ResNet feature extractor for 2D medical images (224x224 models).

        Wraps the official MedMNIST benchmark ResNet-18/50 checkpoints (the ``_224``
        variants), which are standard torchvision ResNets trained with ``as_rgb=True``
        (3-channel stem for every dataset). The classifier head is removed and the
        global-average-pooled penultimate features are exposed as a 1D vector for use in
        FID, KID, PRC, ISC -- i.e. a domain-appropriate ("MedFID") alternative to the
        ImageNet Inception-V3 features.

        Args:

            name (str): Unique name of the feature extractor; selects the backbone depth.
                One of ``medmnist-resnet18`` (512-d) or ``medmnist-resnet50`` (2048-d).

            features_list (list): Provided features; only ``feature_vec`` is supported.

            feature_extractor_weights_path (str): Path to a per-dataset MedMNIST checkpoint
                (e.g. ``.../medmnist_weights/pathmnist/resnet18_224_1.pth``). Required --
                these weights are dataset-specific and are not auto-downloaded. The file is
                expected to hold the state dict under the ``net`` key.

            feature_extractor_internal_dtype (str): ``float32`` or ``float64``.
        """
        super().__init__(name, features_list)
        vassert(
            feature_extractor_internal_dtype in ("float32", "float64", None),
            "Only 32 and 64 bit floats are supported for internal dtype of this feature extractor",
        )
        self.feature_extractor_internal_dtype = text_to_dtype(feature_extractor_internal_dtype, "float32")

        vassert(
            name in MEDMNIST_BACKBONES,
            f"Unknown MedMNIST feature extractor '{name}'; expected one of {tuple(MEDMNIST_BACKBONES)}",
        )
        vassert(
            feature_extractor_weights_path is not None,
            "The MedMNIST feature extractor requires 'feature_extractor_weights_path' pointing to a "
            "per-dataset checkpoint (e.g. .../<dataset>/resnet18_224_1.pth); it is not auto-downloaded.",
        )

        builder, self.feature_dim = MEDMNIST_BACKBONES[name]

        ckpt = torch.load(feature_extractor_weights_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt

        in_channels = state_dict["conv1.weight"].shape[1]
        vassert(
            in_channels == 3,
            f"Expected a 3-channel (224, as_rgb) MedMNIST ResNet, got conv1 with {in_channels} input "
            f"channels at {feature_extractor_weights_path}. Only the _224 checkpoints are supported.",
        )

        model = builder(weights=None)
        model.fc = nn.Identity()
        # Drop the classifier weights; everything else matches torchvision's naming exactly.
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        vassert(len(unexpected) == 0, f"Unexpected keys while loading MedMNIST weights: {list(unexpected)[:5]}")
        vassert(len(missing) == 0, f"Missing keys while loading MedMNIST weights: {list(missing)[:5]}")
        self.model = model

        self.register_buffer("norm_mean", torch.tensor(MEDMNIST_NORM_MEAN).view(1, 1, 1, 1))
        self.register_buffer("norm_std", torch.tensor(MEDMNIST_NORM_STD).view(1, 1, 1, 1))

        self.to(self.feature_extractor_internal_dtype)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        vassert(
            torch.is_tensor(x) and x.dtype == torch.uint8,
            f"Expecting image as torch.Tensor with dtype=torch.uint8, got {x.dtype}",
        )
        vassert(x.dim() == 4 and x.shape[1] == 3, f"Input is not Bx3xHxW: {x.shape}")

        x = x.to(self.feature_extractor_internal_dtype) / 255.0
        # B x 3 x ? x ?  in [0, 1], RGB

        if x.shape[-1] != self.INPUT_IMAGE_SIZE or x.shape[-2] != self.INPUT_IMAGE_SIZE:
            x = F.interpolate(
                x,
                size=(self.INPUT_IMAGE_SIZE, self.INPUT_IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )

        x = (x - self.norm_mean.to(x.dtype)) / self.norm_std.to(x.dtype)

        out = self.model(x)
        # With fc=Identity, torchvision ResNet returns the pooled [B, C] vector; guard anyway.
        if out.dim() == 4:
            out = F.adaptive_avg_pool2d(out, 1).flatten(1)

        out = out.to(torch.float32)
        return tuple(out for _ in self.features_list)

    @staticmethod
    def get_provided_features_list():
        return ("feature_vec",)

    @staticmethod
    def get_default_feature_layer_for_metric(metric):
        return {
            "isc": "feature_vec",
            "fid": "feature_vec",
            "kid": "feature_vec",
            "prc": "feature_vec",
        }[metric]

    @staticmethod
    def can_be_compiled():
        return True

    @staticmethod
    def get_dummy_input_for_compile():
        return (torch.rand([1, 3, 4, 4]) * 255).to(torch.uint8)
