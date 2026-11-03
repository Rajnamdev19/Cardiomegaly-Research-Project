"""Synthetic integration tests for model phases and optimization behavior."""

import unittest

import torch
from torch import nn

from cardiomegaly.models.factory import create_model
from cardiomegaly.models.trainability import configure_phase1, configure_phase2

ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")


class ModelPipelineIntegrationTests(unittest.TestCase):
    def test_model_logits_loss_and_backward_for_each_architecture(self) -> None:
        inputs = torch.randn(2, 3, 128, 128)
        targets = torch.tensor([[0.0], [0.0]])
        loss_function = nn.BCEWithLogitsLoss()

        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False)
                configure_phase1(model)
                model.train()
                loss = loss_function(model(inputs), targets)
                loss.backward()

                self.assertTrue(torch.isfinite(loss))
                self.assertIsNotNone(model.classifier.weight.grad)
                self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())

    def test_phase1_optimizer_updates_classifier_but_not_backbone_or_batchnorm(
        self,
    ) -> None:
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False)
                configure_phase1(model)
                model.train()
                optimizer = torch.optim.SGD(
                    (
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ),
                    lr=0.1,
                )
                frozen_parameters = {
                    name: parameter.detach().clone()
                    for name, parameter in model.backbone.named_parameters()
                    if not parameter.requires_grad
                }
                frozen_stats = {
                    name: module.running_mean.detach().clone()
                    for name, module in model.backbone.named_modules()
                    if isinstance(module, nn.modules.batchnorm._BatchNorm)
                    and module.running_mean is not None
                }
                classifier_bias_before = model.classifier.bias.detach().clone()

                optimizer.zero_grad()
                loss = nn.BCEWithLogitsLoss()(
                    model(torch.randn(2, 3, 128, 128)),
                    torch.tensor([[0.0], [0.0]]),
                )
                loss.backward()
                optimizer.step()

                self.assertFalse(
                    torch.equal(classifier_bias_before, model.classifier.bias)
                )
                for name, parameter in model.backbone.named_parameters():
                    if name in frozen_parameters:
                        self.assertTrue(torch.equal(frozen_parameters[name], parameter))
                for name, module in model.backbone.named_modules():
                    if name in frozen_stats:
                        self.assertTrue(
                            torch.equal(frozen_stats[name], module.running_mean)
                        )

    def test_phase2_final_modules_and_classifier_receive_gradients(self) -> None:
        expected_modules = {
            "resnet18": ("layer4",),
            "efficientnet_b0": ("features.7", "features.8"),
            "mobilenet_v2": ("features.17", "features.18"),
        }
        inputs = torch.randn(2, 3, 128, 128)
        targets = torch.tensor([[0.0], [0.0]])

        for architecture, module_names in expected_modules.items():
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False)
                configure_phase2(model)
                model.train()
                optimizer = torch.optim.SGD(
                    (
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ),
                    lr=0.1,
                )
                selected_parameters = {
                    module_name: {
                        name: parameter.detach().clone()
                        for name, parameter in model.backbone.named_parameters()
                        if name.startswith(f"{module_name}.")
                        and parameter.requires_grad
                    }
                    for module_name in module_names
                }
                classifier_bias_before = model.classifier.bias.detach().clone()
                optimizer.zero_grad()
                loss = nn.BCEWithLogitsLoss()(model(inputs), targets)
                loss.backward()
                optimizer.step()

                self.assertFalse(
                    torch.equal(classifier_bias_before, model.classifier.bias)
                )
                for module_name in module_names:
                    module = model.backbone.get_submodule(module_name)
                    gradients = [
                        parameter.grad
                        for parameter in module.parameters()
                        if parameter.requires_grad
                    ]
                    self.assertTrue(gradients)
                    self.assertTrue(any(gradient is not None for gradient in gradients))
                    changed = any(
                        not torch.equal(
                            selected_parameters[module_name][name], parameter
                        )
                        for name, parameter in model.backbone.named_parameters()
                        if name in selected_parameters[module_name]
                    )
                    self.assertTrue(changed)


if __name__ == "__main__":
    unittest.main()
