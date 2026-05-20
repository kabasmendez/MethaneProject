import torch


def BinaryPredictions(Logits, Threshold=0.5):
    Probabilities = torch.sigmoid(Logits)
    Predictions = (Probabilities >= Threshold).float()
    return Predictions, Probabilities


def ComputeBatchMetrics(Logits, Targets, Threshold=0.5, Eps=1e-7):
    Predictions, Probabilities = BinaryPredictions(Logits, Threshold)

    Predictions = Predictions.float()
    Targets = Targets.float()

    TP = (Predictions * Targets).sum().item()
    FP = (Predictions * (1 - Targets)).sum().item()
    FN = ((1 - Predictions) * Targets).sum().item()
    TN = ((1 - Predictions) * (1 - Targets)).sum().item()

    IoU = TP / (TP + FP + FN + Eps)
    Dice = (2 * TP) / (2 * TP + FP + FN + Eps)
    Precision = TP / (TP + FP + Eps)
    Recall = TP / (TP + FN + Eps)

    return {
        "IoU": IoU,
        "Dice": Dice,
        "Precision": Precision,
        "Recall": Recall,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
    }


def AggregateMetrics(MetricList):
    if len(MetricList) == 0:
        return {}

    Keys = ["IoU", "Dice", "Precision", "Recall"]

    Aggregated = {}

    for Key in Keys:
        Aggregated[Key] = sum(Item[Key] for Item in MetricList) / len(MetricList)

    Aggregated["TP"] = sum(Item["TP"] for Item in MetricList)
    Aggregated["FP"] = sum(Item["FP"] for Item in MetricList)
    Aggregated["FN"] = sum(Item["FN"] for Item in MetricList)
    Aggregated["TN"] = sum(Item["TN"] for Item in MetricList)

    return Aggregated