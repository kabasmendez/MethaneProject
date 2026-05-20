import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def ComputeSampleMetrics(Probability, TargetMask, Threshold=0.5):
    """
    Calcula métricas binarias para una sola muestra.

    Probability:
        array 2D con probabilidades entre 0 y 1.

    TargetMask:
        array 2D binario o máscara real.

    Threshold:
        umbral para convertir probabilidad a predicción binaria.
    """

    GroundTruth = (TargetMask > 0).astype(np.uint8)
    Prediction = (Probability >= Threshold).astype(np.uint8)

    TP = int(((Prediction == 1) & (GroundTruth == 1)).sum())
    FP = int(((Prediction == 1) & (GroundTruth == 0)).sum())
    FN = int(((Prediction == 0) & (GroundTruth == 1)).sum())
    TN = int(((Prediction == 0) & (GroundTruth == 0)).sum())

    GTCount = int(GroundTruth.sum())
    PredCount = int(Prediction.sum())

    IoU = TP / (TP + FP + FN + 1e-8)
    Dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)
    Precision = TP / (TP + FP + 1e-8)
    Recall = TP / (TP + FN + 1e-8)

    return {
        "IoU": float(IoU),
        "Dice": float(Dice),
        "Precision": float(Precision),
        "Recall": float(Recall),
        "GTPixels": GTCount,
        "PredPixels": PredCount,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
    }


def LoadCheckpointStateDict(CheckpointPath, Device):
    State = torch.load(CheckpointPath, map_location=Device)

    if isinstance(State, dict) and "ModelStateDict" in State:
        return State["ModelStateDict"]

    if isinstance(State, dict) and "model_state_dict" in State:
        return State["model_state_dict"]

    return State


@torch.no_grad()
def EvaluateModelOnDataset(
    Model,
    Dataset,
    Device,
    Threshold=0.5,
):
    """
    Evalúa el modelo sobre un Dataset PyTorch.

    El Dataset debe devolver:
        X, Y, Metadata

    donde:
        X: tensor (C, H, W)
        Y: tensor (1, H, W)
        Metadata: dict con SampleId.
    """

    Model.eval()

    Rows = []

    for Index in tqdm(range(len(Dataset)), desc="Evaluating", leave=False):
        X, Y, Metadata = Dataset[Index]

        XBatch = X.unsqueeze(0).to(Device)

        Logits = Model(XBatch)
        Probability = torch.sigmoid(Logits)[0, 0].detach().cpu().numpy()

        TargetMask = Y[0].detach().cpu().numpy()

        Metrics = ComputeSampleMetrics(
            Probability=Probability,
            TargetMask=TargetMask,
            Threshold=Threshold,
        )

        Row = {
            "SampleId": Metadata.get("SampleId", ""),
            "Threshold": Threshold,
            **Metrics,
        }

        Rows.append(Row)

    Results = pd.DataFrame(Rows)

    Summary = {
        "Samples": int(len(Results)),
        "Threshold": float(Threshold),
        "MeanIoU": float(Results["IoU"].mean()),
        "MedianIoU": float(Results["IoU"].median()),
        "MeanDice": float(Results["Dice"].mean()),
        "MedianDice": float(Results["Dice"].median()),
        "MeanPrecision": float(Results["Precision"].mean()),
        "MeanRecall": float(Results["Recall"].mean()),
        "TotalTP": int(Results["TP"].sum()),
        "TotalFP": int(Results["FP"].sum()),
        "TotalFN": int(Results["FN"].sum()),
        "TotalTN": int(Results["TN"].sum()),
    }

    Summary["GlobalIoU"] = Summary["TotalTP"] / (
        Summary["TotalTP"] + Summary["TotalFP"] + Summary["TotalFN"] + 1e-8
    )

    Summary["GlobalDice"] = (2 * Summary["TotalTP"]) / (
        2 * Summary["TotalTP"] + Summary["TotalFP"] + Summary["TotalFN"] + 1e-8
    )

    Summary["GlobalPrecision"] = Summary["TotalTP"] / (
        Summary["TotalTP"] + Summary["TotalFP"] + 1e-8
    )

    Summary["GlobalRecall"] = Summary["TotalTP"] / (
        Summary["TotalTP"] + Summary["TotalFN"] + 1e-8
    )

    return Results, Summary