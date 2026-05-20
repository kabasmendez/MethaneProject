import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, Smooth=1.0):
        super().__init__()
        self.Smooth = Smooth

    def forward(self, Logits, Targets):
        Probabilities = torch.sigmoid(Logits)

        Probabilities = Probabilities.view(Probabilities.shape[0], -1)
        Targets = Targets.view(Targets.shape[0], -1)

        Intersection = (Probabilities * Targets).sum(dim=1)
        Dice = (2.0 * Intersection + self.Smooth) / (
            Probabilities.sum(dim=1) + Targets.sum(dim=1) + self.Smooth
        )

        return 1.0 - Dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, BceWeight=0.5, DiceWeight=0.5):
        super().__init__()
        self.Bce = nn.BCEWithLogitsLoss()
        self.Dice = DiceLoss()
        self.BceWeight = BceWeight
        self.DiceWeight = DiceWeight

    def forward(self, Logits, Targets):
        BceLossValue = self.Bce(Logits, Targets)
        DiceLossValue = self.Dice(Logits, Targets)

        return self.BceWeight * BceLossValue + self.DiceWeight * DiceLossValue


def BuildLoss(Config):
    LossName = Config.get("Training", {}).get("Loss", "BCEDice")

    if LossName == "BCEDice":
        return BCEDiceLoss()

    if LossName == "BCE":
        return nn.BCEWithLogitsLoss()

    if LossName == "Dice":
        return DiceLoss()

    raise ValueError(f"Loss no soportada: {LossName}")
