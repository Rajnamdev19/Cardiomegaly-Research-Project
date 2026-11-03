"""Unit tests for Torchvision transfer-learning model construction."""

import unittest
from collections.abc import Callable
from unittest.mock import patch

import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    mobilenet_v2,
    resnet18,
)

from cardiomegaly.models.efficientnet import build_efficientnet_b0
from cardiomegaly.models.factory import create_model
from cardiomegaly.models.information import get_model_info
from cardiomegaly.models.mobilenet import build_mobilenet_v2
from cardiomegaly.models.resnet18 import build_resnet18
from cardiomegaly.models.trainability import configure_phase1, configure_phase2

ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")


def _constructor_without_pretrained_weights(
    constructor: Callable[..., nn.Module],
    requested_weights: list[object],
) -> Callable[..., nn.Module]:
    def build(*, weights: object) -> nn.Module:
        requested_weights.append(weights)
        return constructor(weights=None)

    return build


class ModelFactoryTests(unittest.TestCase):
    def test_pretrained_builders_select_architecture_specific_weight_enums(
        self,
    ) -> None:
        cases = (
            (
                "cardiomegaly.models.resnet18.resnet18",
                resnet18,
                ResNet18_Weights.DEFAULT,
                build_resnet18,
            ),
            (
                "cardiomegaly.models.efficientnet.efficientnet_b0",
                efficientnet_b0,
                EfficientNet_B0_Weights.DEFAULT,
                build_efficientnet_b0,
            ),
            (
                "cardiomegaly.models.mobilenet.mobilenet_v2",
                mobilenet_v2,
                MobileNet_V2_Weights.DEFAULT,
                build_mobilenet_v2,
            ),
        )
        for target, constructor, expected_weights, builder in cases:
            with self.subTest(target=target):
                requested_weights: list[object] = []
                builder_without_download = _constructor_without_pretrained_weights(
                    constructor, requested_weights
                )
                with patch(target, side_effect=builder_without_download):
                    builder(pretrained=True)
                self.assertEqual(requested_weights, [expected_weights])

    def test_models_create_one_raw_logit_for_supported_input_batches(self) -> None:
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False, device="cpu")
                model.eval()
                self.assertEqual(model.architecture, architecture)
                self.assertEqual(next(model.parameters()).device.type, "cpu")
                self.assertIsInstance(model.classifier, nn.Linear)
                self.assertEqual(model.classifier.out_features, 1)

                with torch.inference_mode():
                    for batch_size in (1, 4):
                        logits = model(torch.randn(batch_size, 3, 128, 128))
                        self.assertEqual(tuple(logits.shape), (batch_size, 1))

                with torch.no_grad():
                    model.classifier.weight.zero_()
                    model.classifier.bias.fill_(-1.0)
                    logits = model(torch.randn(1, 3, 128, 128))
                self.assertTrue(torch.all(logits < 0))

    def test_model_information_counts_parameters_from_the_instance(self) -> None:
        model = create_model("resnet18", pretrained=False)
        configure_phase1(model)

        information = get_model_info(model)
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        self.assertEqual(information.architecture, "resnet18")
        self.assertEqual(information.total_parameters, total)
        self.assertEqual(information.trainable_parameters, trainable)
        self.assertEqual(information.frozen_parameters, total - trainable)
        self.assertEqual(information.classifier.output_features, 1)
        self.assertEqual(information.selected_fine_tuning_modules, ("layer4",))

    def test_invalid_architecture_has_a_clear_error(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "resnet18.*efficientnet_b0.*mobilenet_v2"
        ):
            create_model("unknown-cnn", pretrained=False)

    def test_phase1_freezes_backbone_and_keeps_classifier_trainable(self) -> None:
        model = create_model("resnet18", pretrained=False)
        configure_phase1(model)
        model.train()

        self.assertTrue(
            all(parameter.requires_grad for parameter in model.classifier.parameters())
        )
        self.assertTrue(
            all(
                not parameter.requires_grad
                for name, parameter in model.backbone.named_parameters()
                if not name.startswith("fc.")
            )
        )
        self.assertTrue(
            all(
                not module.training
                for module in model.backbone.modules()
                if isinstance(module, nn.modules.batchnorm._BatchNorm)
            )
        )

    def test_phase2_unfreezes_selected_modules_and_classifier_only(self) -> None:
        expected_modules = {
            "resnet18": ("layer4",),
            "efficientnet_b0": ("features.7", "features.8"),
            "mobilenet_v2": ("features.17", "features.18"),
        }
        for architecture, module_names in expected_modules.items():
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False)
                configure_phase2(model)
                model.train()
                trainable_names = {
                    name
                    for name, parameter in model.backbone.named_parameters()
                    if parameter.requires_grad
                }

                self.assertTrue(
                    all(
                        any(
                            name.startswith(f"{module_name}.")
                            for name in trainable_names
                        )
                        for module_name in module_names
                    )
                )
                self.assertTrue(
                    all(
                        parameter.requires_grad
                        for parameter in model.classifier.parameters()
                    )
                )
                allowed_prefixes = tuple(
                    f"{module_name}." for module_name in module_names
                ) + ("fc.", "classifier.")
                self.assertTrue(
                    all(
                        not parameter.requires_grad or name.startswith(allowed_prefixes)
                        for name, parameter in model.backbone.named_parameters()
                    )
                )

    def test_phase2_keeps_frozen_batchnorm_layers_in_evaluation_mode(self) -> None:
        model = create_model("resnet18", pretrained=False)
        configure_phase2(model)
        model.train()

        frozen_batch_norms = [
            module
            for name, module in model.backbone.named_modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
            and name.startswith(("bn1", "layer1", "layer2", "layer3"))
        ]
        trainable_batch_norms = [
            module
            for name, module in model.backbone.named_modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
            and name.startswith("layer4")
        ]
        self.assertTrue(frozen_batch_norms)
        self.assertTrue(trainable_batch_norms)
        self.assertTrue(all(not module.training for module in frozen_batch_norms))
        self.assertTrue(all(module.training for module in trainable_batch_norms))


if __name__ == "__main__":
    unittest.main()
