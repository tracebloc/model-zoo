"""LeNet style CNN: two 5x5 convolutions and three linear layers on 224px RGB images, ~5.4M params. Pick for teaching or as a plain baseline.

Not the original LeNet-5 (LeCun, 1998), which reads 32px grey images with about
60 thousand weights. This one adds batch norm, ReLU and max pooling, and nearly all
of its weights sit in the first linear layer, because the input is larger.
"""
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
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        side = ((image_size - 4) // 2 - 4) // 2  # two 5x5 valid convs, each followed by a 2x pool
        self.fc = nn.Linear(16 * side * side, 120)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(120, 84)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(84, output_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        out = self.relu(out)
        out = self.fc1(out)
        out = self.relu1(out)
        out = self.fc2(out)
        return out
