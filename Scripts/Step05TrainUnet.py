import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TacoIndex import LoadTacoDataset, GetTacoSampleTable  # noqa
from Source.MethaneDataset import CreateMethaneDatasets  # noqa
from Source.UnetModel import BuildUnetFromConfig  # noqa
from Source.Losses import BuildLoss  # noqa
from Source.TrainUtils import (  # noqa
    TrainOneEpoch,
    EvaluateOneEpoch,
    SaveTrainingHistory,
    SaveCheckpoint,
    SaveJson,
)


def LoadConfig(ConfigPath):
    with open(ConfigPath, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def WriteLog(RunDirectory, Message):
    LogPath = RunDirectory / "Logs" / "Execution.log"
    LogPath.parent.mkdir(parents=True, exist_ok=True)

    from datetime import datetime

    Time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LogPath, "a", encoding="utf-8") as File:
        File.write(f"[{Time}] {Message}\n")


def CollateWithMetadata(Batch):
    XList = []
    YList = []
    MetadataList = []

    for X, Y, Metadata in Batch:
        XList.append(X)
        YList.append(Y)
        MetadataList.append(Metadata)

    XBatch = torch.stack(XList, dim=0)
    YBatch = torch.stack(YList, dim=0)

    return XBatch, YBatch, MetadataList


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Parser.add_argument("--feature-config", required=True, choices=["ConfigA", "ConfigB"])
    Parser.add_argument("--epochs", type=int, default=None)
    Parser.add_argument("--batch-size", type=int, default=None)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    MetricsDirectory = RunDirectory / "Metrics"
    CheckpointsDirectory = RunDirectory / "Checkpoints"

    TablesDirectory.mkdir(parents=True, exist_ok=True)
    MetricsDirectory.mkdir(parents=True, exist_ok=True)
    CheckpointsDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

    TrainingConfig = Config.get("Training", {})

    Epochs = Args.epochs if Args.epochs is not None else int(TrainingConfig.get("Epochs", 30))
    BatchSize = Args.batch_size if Args.batch_size is not None else int(TrainingConfig.get("BatchSize", 4))
    LearningRate = float(TrainingConfig.get("LearningRate", 1e-4))
    NumWorkers = int(TrainingConfig.get("NumWorkers", 0))
    PinMemory = bool(TrainingConfig.get("PinMemory", False))

    Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Dataset, DatasetInfo = LoadTacoDataset(
        Config["DataRoot"],
        Config["DatasetName"],
    )

    SampleTable = GetTacoSampleTable(Dataset)

    TrainDataset, ValDataset, TestDataset = CreateMethaneDatasets(
        TacoDataset=Dataset,
        SampleTable=SampleTable,
        TablesDirectory=TablesDirectory,
        FeatureConfig=Args.feature_config,
        Normalize=True,
    )

    TrainLoader = DataLoader(
        TrainDataset,
        batch_size=BatchSize,
        shuffle=True,
        num_workers=NumWorkers,
        pin_memory=PinMemory,
        collate_fn=CollateWithMetadata,
    )

    ValLoader = DataLoader(
        ValDataset,
        batch_size=BatchSize,
        shuffle=False,
        num_workers=NumWorkers,
        pin_memory=PinMemory,
        collate_fn=CollateWithMetadata,
    )

    Model = BuildUnetFromConfig(Config).to(Device)
    Criterion = BuildLoss(Config)

    OptimizerName = TrainingConfig.get("Optimizer", "Adam")

    if OptimizerName == "Adam":
        Optimizer = torch.optim.Adam(Model.parameters(), lr=LearningRate)
    else:
        raise ValueError(f"Optimizador no soportado: {OptimizerName}")

    History = []
    BestValDice = -1.0
    BestEpoch = 0

    WriteLog(RunDirectory, f"Inicio entrenamiento U-Net {Args.feature_config}")
    WriteLog(RunDirectory, f"Device: {Device}")
    WriteLog(RunDirectory, f"Epochs: {Epochs}, BatchSize: {BatchSize}, LR: {LearningRate}")

    print("[OK] Inicio entrenamiento")
    print(f"[OK] FeatureConfig: {Args.feature_config}")
    print(f"[OK] Device: {Device}")
    print(f"[OK] Train samples: {len(TrainDataset)}")
    print(f"[OK] Val samples: {len(ValDataset)}")
    print(f"[OK] Epochs: {Epochs}")
    print(f"[OK] BatchSize: {BatchSize}")

    for Epoch in range(1, Epochs + 1):
        TrainMetrics = TrainOneEpoch(
            Model,
            TrainLoader,
            Criterion,
            Optimizer,
            Device,
        )

        ValMetrics = EvaluateOneEpoch(
            Model,
            ValLoader,
            Criterion,
            Device,
            Name="Val",
        )

        Row = {
            "Epoch": Epoch,
            "FeatureConfig": Args.feature_config,
            "TrainLoss": TrainMetrics["Loss"],
            "TrainIoU": TrainMetrics["IoU"],
            "TrainDice": TrainMetrics["Dice"],
            "TrainPrecision": TrainMetrics["Precision"],
            "TrainRecall": TrainMetrics["Recall"],
            "ValLoss": ValMetrics["Loss"],
            "ValIoU": ValMetrics["IoU"],
            "ValDice": ValMetrics["Dice"],
            "ValPrecision": ValMetrics["Precision"],
            "ValRecall": ValMetrics["Recall"],
        }

        History.append(Row)

        SaveTrainingHistory(
            History,
            MetricsDirectory / f"TrainingHistory{Args.feature_config}.csv",
        )

        LastCheckpointPath = CheckpointsDirectory / f"LastUnet{Args.feature_config}.pth"

        SaveCheckpoint(
            Model,
            Optimizer,
            Epoch,
            Row,
            LastCheckpointPath,
        )

        if ValMetrics["Dice"] > BestValDice:
            BestValDice = ValMetrics["Dice"]
            BestEpoch = Epoch

            BestCheckpointPath = CheckpointsDirectory / f"BestUnet{Args.feature_config}.pth"

            SaveCheckpoint(
                Model,
                Optimizer,
                Epoch,
                Row,
                BestCheckpointPath,
            )

        print(
            f"Epoch {Epoch:03d}/{Epochs} | "
            f"Train Loss {TrainMetrics['Loss']:.4f} Dice {TrainMetrics['Dice']:.4f} IoU {TrainMetrics['IoU']:.4f} | "
            f"Val Loss {ValMetrics['Loss']:.4f} Dice {ValMetrics['Dice']:.4f} IoU {ValMetrics['IoU']:.4f}"
        )

    AuditTraining = {
        "FeatureConfig": Args.feature_config,
        "Device": str(Device),
        "Epochs": Epochs,
        "BatchSize": BatchSize,
        "LearningRate": LearningRate,
        "Optimizer": OptimizerName,
        "Loss": TrainingConfig.get("Loss", "BCEDice"),
        "TrainSamples": len(TrainDataset),
        "ValSamples": len(ValDataset),
        "BestValDice": BestValDice,
        "BestEpoch": BestEpoch,
        "BestCheckpoint": str(CheckpointsDirectory / f"BestUnet{Args.feature_config}.pth"),
        "LastCheckpoint": str(CheckpointsDirectory / f"LastUnet{Args.featureConfig}.pth") if False else str(CheckpointsDirectory / f"LastUnet{Args.feature_config}.pth"),
    }

    SaveJson(
        AuditTraining,
        RunDirectory / f"AuditTraining{Args.feature_config}.json",
    )

    WriteLog(
        RunDirectory,
        f"Fin entrenamiento {Args.feature_config}. BestValDice={BestValDice:.4f}, BestEpoch={BestEpoch}",
    )

    print("[OK] Entrenamiento completado")
    print(f"[OK] Best epoch: {BestEpoch}")
    print(f"[OK] Best Val Dice: {BestValDice:.4f}")
    print(f"[OK] Checkpoint: {CheckpointsDirectory / f'BestUnet{Args.feature_config}.pth'}")


if __name__ == "__main__":
    Main()