import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from Source.Metrics import ComputeBatchMetrics, AggregateMetrics


def SaveJson(Data, OutputPath):
    with open(OutputPath, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=4, ensure_ascii=False)


def TrainOneEpoch(Model, Loader, Criterion, Optimizer, Device):
    Model.train()

    Losses = []
    MetricList = []

    Progress = tqdm(Loader, desc="Train", leave=False)

    for X, Y, Metadata in Progress:
        X = X.to(Device)
        Y = Y.to(Device)

        Optimizer.zero_grad()

        Logits = Model(X)
        Loss = Criterion(Logits, Y)

        Loss.backward()
        Optimizer.step()

        Losses.append(float(Loss.item()))

        Metrics = ComputeBatchMetrics(Logits.detach(), Y.detach())
        MetricList.append(Metrics)

        Progress.set_postfix({
            "loss": f"{Loss.item():.4f}",
            "dice": f"{Metrics['Dice']:.4f}",
            "iou": f"{Metrics['IoU']:.4f}",
        })

    EpochMetrics = AggregateMetrics(MetricList)
    EpochMetrics["Loss"] = sum(Losses) / len(Losses)

    return EpochMetrics


@torch.no_grad()
def EvaluateOneEpoch(Model, Loader, Criterion, Device, Name="Val"):
    Model.eval()

    Losses = []
    MetricList = []

    Progress = tqdm(Loader, desc=Name, leave=False)

    for X, Y, Metadata in Progress:
        X = X.to(Device)
        Y = Y.to(Device)

        Logits = Model(X)
        Loss = Criterion(Logits, Y)

        Losses.append(float(Loss.item()))

        Metrics = ComputeBatchMetrics(Logits.detach(), Y.detach())
        MetricList.append(Metrics)

        Progress.set_postfix({
            "loss": f"{Loss.item():.4f}",
            "dice": f"{Metrics['Dice']:.4f}",
            "iou": f"{Metrics['IoU']:.4f}",
        })

    EpochMetrics = AggregateMetrics(MetricList)
    EpochMetrics["Loss"] = sum(Losses) / len(Losses)

    return EpochMetrics


def SaveTrainingHistory(History, OutputPath):
    DataFrame = pd.DataFrame(History)
    DataFrame.to_csv(OutputPath, index=False)


def SaveCheckpoint(Model, Optimizer, Epoch, Metrics, OutputPath):
    OutputPath.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "Epoch": Epoch,
            "ModelStateDict": Model.state_dict(),
            "OptimizerStateDict": Optimizer.state_dict(),
            "Metrics": Metrics,
        },
        OutputPath,
    )