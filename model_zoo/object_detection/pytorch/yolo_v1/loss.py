import torch
import torch.nn as nn


class Custom_loss(nn.Module):
    """
    Calculate the loss for yolo (v1) model.

    The target holds, per cell: one value per class, then box slot 0
    (objectness, x, y, w, h), then box slot 1, which the platform leaves empty.
    Slot 0 predicts the object; slot 1's objectness is trained to 0, so the
    scorer, which reads the slot with the higher objectness, reads slot 0.
    """

    def __init__(self):
        super(Custom_loss, self).__init__()
        self.S = 7  # Grid size
        self.B = 2  # Number of bounding boxes per cell
        self.C = 3  # Number of classes — must match output_classes in model.py
        self.lambda_coord = 5.0
        self.lambda_noobj = 0.5

    def forward(self, predictions, targets):
        C = self.C
        predictions = predictions.view(-1, self.S, self.S, C + self.B * 5)
        targets = targets.view(-1, self.S, self.S, C + self.B * 5)

        obj = targets[..., C]  # 1 in a cell that holds an object
        pred_conf = predictions[..., C]
        pred_xy = predictions[..., C + 1 : C + 3]
        pred_wh = predictions[..., C + 3 : C + 5]
        target_xy = targets[..., C + 1 : C + 3]
        target_wh = targets[..., C + 3 : C + 5]

        # Each term is summed over its own cell, then weighted by that cell's obj.
        xy_err = torch.sum(torch.square(pred_xy - target_xy), dim=-1)
        # The model ends in a sigmoid; the clamp keeps sqrt's gradient finite.
        wh_err = torch.sum(
            torch.square(
                torch.sqrt(pred_wh.clamp(min=1e-6)) - torch.sqrt(target_wh.clamp(min=0))
            ),
            dim=-1,
        )
        box_loss = self.lambda_coord * torch.sum(obj * (xy_err + wh_err))

        conf_loss = torch.sum(obj * torch.square(pred_conf - 1.0))
        noobj_loss = self.lambda_noobj * torch.sum(
            (1 - obj) * torch.square(pred_conf) + torch.square(predictions[..., C + 5])
        )

        class_err = torch.sum(torch.square(predictions[..., :C] - targets[..., :C]), dim=-1)
        class_loss = torch.sum(obj * class_err)

        return box_loss + conf_loss + noobj_loss + class_loss
