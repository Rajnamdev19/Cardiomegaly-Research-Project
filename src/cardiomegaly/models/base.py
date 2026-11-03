"""Shared wrapper behavior for classifier-replaced Torchvision networks."""

from __future__ import annotations

from torch import Tensor, nn


class TransferLearningModel(nn.Module):
    """Expose the replaced classifier and preserve frozen BatchNorm state."""

    def __init__(
        self,
        *,
        architecture: str,
        backbone: nn.Module,
        classifier_path: str,
        fine_tuning_modules: tuple[str, ...],
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.backbone = backbone
        self.classifier_path = classifier_path
        self.fine_tuning_modules = fine_tuning_modules

    @property
    def classifier(self) -> nn.Module:
        """Return the one-logit linear layer within the Torchvision network."""
        return self.backbone.get_submodule(self.classifier_path)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return raw logits without applying a sigmoid."""
        output = self.backbone(inputs)
        if not isinstance(output, Tensor):
            raise TypeError("Torchvision model forward pass must return a tensor")
        return output

    def train(self, mode: bool = True) -> TransferLearningModel:
        """Set mode while keeping frozen BatchNorm modules in evaluation mode."""
        super().train(mode)
        if mode:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    parameters = tuple(module.parameters(recurse=False))
                    if not parameters or not any(
                        parameter.requires_grad for parameter in parameters
                    ):
                        module.eval()
        return self
