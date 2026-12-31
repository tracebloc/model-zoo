import torch
import torch.nn as nn


class Custom_loss(nn.Module):
    """
    The target holds, per cell: one value per class, then box slot 0
    (objectness, x, y, w, h), then box slot 1, which the platform leaves empty.
    Slot 0 predicts the object; slot 1's objectness is trained to 0, so the
    scorer, which reads the slot with the higher objectness, reads slot 0.

    The scorer reads the raw outputs (objectness above 0.5, the class argmax,
    x, y, w, h as they are), so each term trains a raw output to its target value.
    """

    # num_classes must match output_classes in model.py: the engine and the
    # SDK's configure_loss build this with no arguments.
    def __init__(self, num_classes=3, num_boxes=2):
        super().__init__()
        self.C = num_classes
        self.B = num_boxes
        self.lambda_box = 5.0
        self.lambda_obj = 1.0
        self.lambda_noobj = 0.2
        self.lambda_class = 0.5

    def forward(self, preds, targets):
        BATCH, S1, S2, total_channels = preds.shape

        expected_channels = self.C + 5 * self.B
        if total_channels != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} channels but got {total_channels}."
            )

        C = self.C
        obj = targets[..., C].float()  # 1 in a cell that holds an object
        pred_obj = preds[..., C]
        # Objectness of every other slot: the target never fills them.
        other_obj = preds[..., C + 5 :: 5]

        box_err = torch.sum(
            torch.square(preds[..., C + 1 : C + 5] - targets[..., C + 1 : C + 5]), dim=-1
        )
        box_loss = self.lambda_box * torch.sum(obj * box_err)

        obj_loss = self.lambda_obj * torch.sum(obj * torch.square(pred_obj - 1.0))
        noobj_loss = self.lambda_noobj * (
            torch.sum((1 - obj) * torch.square(pred_obj)) + torch.sum(torch.square(other_obj))
        )

        # Class loss (per cell, in the cells that hold an object)
        class_err = torch.sum(torch.square(preds[..., :C] - targets[..., :C].float()), dim=-1)
        class_loss = self.lambda_class * torch.sum(obj * class_err)

        return box_loss + obj_loss + noobj_loss + class_loss
