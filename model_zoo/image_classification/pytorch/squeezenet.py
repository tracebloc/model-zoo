"""SqueezeNet via torchvision, ~0.7M params. Extreme parameter efficiency; pick for mobile or edge deployment."""
import torchvision
import torch.nn as nn

framework = "pytorch"
main_class = "MyModel"
image_size = 224
# Sized to train within the smallest client's memory: see tools/template_memory.py.
batch_size = 32
max_batch_size = 256
output_classes = 2
category = "image_classification"


class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.model = torchvision.models.squeezenet1_0(
            pretrained=False, progress=True, num_classes=output_classes
        )
        # torchvision's classifier ends in a ReLU: a class scored below 0 for every
        # image gets no gradient and is never learned. The scores are logits, so they
        # may be negative; the ReLU has no parameters, so saved weights still load.
        self.model.classifier[2] = nn.Identity()

    def forward(self, x):
        return self.model(x)
