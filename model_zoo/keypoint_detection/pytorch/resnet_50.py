"""SimpleBaseline keypoint detector on a ResNet-50 backbone. Minimal architecture; good starting point.

Offline variant: built with ``weights=None`` — no checkpoint download at
construction, so the template constructs anywhere, network or not. A plain
classification ResNet builds the identical architecture (same state_dict
keys and shapes) with or without weights. The pretrained ImageNet tensors
are delivered from the tracebloc model store as the training seed: upload
the matched ``resnet_50_weights.pkl`` sitting next to this file via
``upload_model(..., weights=True)``; the platform loads it with
``load_state_dict(strict=True)`` after the model builds. See
``tools/prep_offline_weights.py`` for producing and verifying that file.
"""
# file: models/simple_baseline.py

import torch
import torch.nn as nn
import torchvision.models as models

# (internal ref) — the task head is NOT carried by the hosted seed.
# The seed holds the backbone; the head initialises fresh from output_classes,
# which is where the dataset's class count lands. Derived mechanically by
# tools/derive_seed_excluded.py (build twice, diff the shapes) — regenerate it
# rather than editing by hand if this model's head changes.
SEED_EXCLUDED_PREFIXES = ("final_layer.",)

# Configuration
framework = "pytorch"
model_type = ""
main_class = "SimpleBaseline"
image_size = 64
# Sized to train within the smallest client's memory: see tools/template_memory.py.
batch_size = 48
output_classes = 1
category = "keypoint_detection"
num_feature_points = 16

class SimpleBaseline(nn.Module):
    def __init__(self, num_feature_points=num_feature_points):
        super(SimpleBaseline, self).__init__()
        # Build the ResNet-50 backbone with no download; the pretrained
        # tensors arrive from the tracebloc model store as the training seed.
        backbone = models.resnet50(weights=None)
        self.backbone = nn.Sequential(
            *(list(backbone.children())[:-2])
        )  # Remove the classification layers

        # Deconvolutional layers for upsampling
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(
                2048, 256, kernel_size=4, stride=2, padding=1, output_padding=0
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(
                256, 256, kernel_size=4, stride=2, padding=1, output_padding=0
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(
                256, 256, kernel_size=4, stride=2, padding=1, output_padding=0
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
        )

        # Final layer to produce the heatmap
        self.final_layer = nn.Conv2d(256, num_feature_points, kernel_size=1, stride=1)

    def forward(self, x):
        in_h, in_w = x.shape[-2:]
        x = self.backbone(x)
        x = self.deconv_layers(x)
        heatmap = self.final_layer(x)

        # Position: the heatmap's softmax-weighted mean, which has a gradient, unlike the
        # index of its highest cell. Targets are pixels of the input image, so the cells
        # are spread over the input's own height and width.
        batch_size, num_feature_points, h, w = heatmap.size()
        flat = heatmap.reshape(batch_size, num_feature_points, -1)
        probs = torch.softmax(flat, dim=-1).view(batch_size, num_feature_points, h, w)
        xs = torch.linspace(0, in_w - 1, w, device=heatmap.device)
        ys = torch.linspace(0, in_h - 1, h, device=heatmap.device)
        x_coord = (probs.sum(dim=2) * xs).sum(dim=-1)
        y_coord = (probs.sum(dim=3) * ys).sum(dim=-1)
        visibility = flat.max(dim=-1).values

        return torch.stack([x_coord, y_coord, visibility], dim=-1)
