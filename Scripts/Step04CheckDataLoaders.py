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


def LoadConfig(ConfigPath):
    with open(ConfigPath, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def SaveJson(Data, OutputPath):
    with open(OutputPath, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=4, ensure_ascii=False)


def WriteLog(RunDirectory, Message):
    LogPath = RunDirectory / "Logs" / "Execution.log"
    LogPath.parent.mkdir(parents=True, exist_ok=True)

    from datetime import datetime

    Time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LogPath, "a", encoding="utf-8") as File:
        File.write(f"[{Time}] {Message}\n")


def CollateWithMetadata(Batch):
    """
    Collate function para conservar metadata como lista.
    """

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


def CheckOneLoader(Loader, Name):
    """
    Lee un batch y retorna resumen.
    """

    X, Y, Metadata = next(iter(Loader))

    Summary = {
        "Name": Name,
        "BatchSize": int(X.shape[0]),
        "XShape": tuple(X.shape),
        "YShape": tuple(Y.shape),
        "XDtype": str(X.dtype),
        "YDtype": str(Y.dtype),
        "XMin": float(X.min()),
        "XMax": float(X.max()),
        "YMin": float(Y.min()),
        "YMax": float(Y.max()),
        "XHasNaN": bool(torch.isnan(X).any().item()),
        "YHasNaN": bool(torch.isnan(Y).any().item()),
        "XHasInf": bool(torch.isinf(X).any().item()),
        "YHasInf": bool(torch.isinf(Y).any().item()),
        "SampleIds": [Item["SampleId"] for Item in Metadata],
        "PlumePixels": [int(Item["PlumePixels"]) for Item in Metadata],
        "FeatureConfig": Metadata[0]["FeatureConfig"] if len(Metadata) > 0 else None,
        "FeatureNames": Metadata[0]["FeatureNames"] if len(Metadata) > 0 else None,
    }

    return Summary


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Parser.add_argument("--feature-config", required=True, choices=["ConfigA", "ConfigB"])
    Parser.add_argument("--batch-size", type=int, default=None)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    TablesDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

    BatchSize = Args.batch_size
    if BatchSize is None:
        BatchSize = int(Config.get("Training", {}).get("BatchSize", 4))

    NumWorkers = int(Config.get("Training", {}).get("NumWorkers", 0))
    PinMemory = bool(Config.get("Training", {}).get("PinMemory", False))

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

    TestLoader = DataLoader(
        TestDataset,
        batch_size=BatchSize,
        shuffle=False,
        num_workers=NumWorkers,
        pin_memory=PinMemory,
        collate_fn=CollateWithMetadata,
    )

    Summaries = [
        CheckOneLoader(TrainLoader, "Train"),
        CheckOneLoader(ValLoader, "Val"),
        CheckOneLoader(TestLoader, "Test"),
    ]

    SummaryTable = pd.DataFrame(Summaries)
    OutputCsv = TablesDirectory / f"DataLoaderCheck{Args.feature_config}.csv"
    SummaryTable.to_csv(OutputCsv, index=False)

    AuditDataLoaders = {
        "FeatureConfig": Args.feature_config,
        "BatchSize": BatchSize,
        "NumWorkers": NumWorkers,
        "PinMemory": PinMemory,
        "TrainSamples": len(TrainDataset),
        "ValSamples": len(ValDataset),
        "TestSamples": len(TestDataset),
        "Summaries": Summaries,
    }

    SaveJson(
        AuditDataLoaders,
        RunDirectory / f"AuditDataLoaders{Args.feature_config}.json",
    )

    WriteLog(
        RunDirectory,
        f"DataLoaders verificados para {Args.feature_config}",
    )

    print("[OK] DataLoaders verificados")
    print(f"[OK] FeatureConfig: {Args.feature_config}")
    print(f"[OK] Train samples: {len(TrainDataset)}")
    print(f"[OK] Val samples: {len(ValDataset)}")
    print(f"[OK] Test samples: {len(TestDataset)}")
    print(f"[OK] Resumen guardado en: {OutputCsv}")

    for Summary in Summaries:
        print("")
        print(f"[{Summary['Name']}]")
        print("XShape:", Summary["XShape"])
        print("YShape:", Summary["YShape"])
        print("XMin/XMax:", Summary["XMin"], Summary["XMax"])
        print("YMin/YMax:", Summary["YMin"], Summary["YMax"])
        print("XHasNaN:", Summary["XHasNaN"])
        print("YHasNaN:", Summary["YHasNaN"])
        print("SampleIds:", Summary["SampleIds"])
        print("PlumePixels:", Summary["PlumePixels"])


if __name__ == "__main__":
    Main()