import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TacoIndex import LoadTacoDataset, GetTacoSampleTable  # noqa
from Source.MethaneDataset import CreateMethaneDatasets  # noqa
from Source.UnetModel import BuildUnetFromConfig  # noqa
from Source.EvaluationUtils import (  # noqa
    LoadCheckpointStateDict,
    EvaluateModelOnDataset,
)


def LoadConfig(ConfigPath):
    with open(ConfigPath, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def SaveJson(Data, OutputPath):
    OutputPath.parent.mkdir(parents=True, exist_ok=True)

    with open(OutputPath, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=4, ensure_ascii=False)


def Main():
    Parser = argparse.ArgumentParser()

    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Parser.add_argument("--feature-config", required=True, choices=["ConfigA", "ConfigB"])
    Parser.add_argument("--checkpoint", default=None)
    Parser.add_argument("--threshold", type=float, default=0.5)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    MetricsDirectory = RunDirectory / "Metrics"
    MetricsDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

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

    Model = BuildUnetFromConfig(Config).to(Device)

    if Args.checkpoint is None:
        CheckpointPath = RunDirectory / "Checkpoints" / f"BestUnet{Args.feature_config}.pth"
    else:
        CheckpointPath = Path(Args.checkpoint)

    StateDict = LoadCheckpointStateDict(
        CheckpointPath,
        Device,
    )

    Model.load_state_dict(StateDict)

    print("[OK] Inicio evaluacion")
    print(f"[OK] FeatureConfig: {Args.feature_config}")
    print(f"[OK] Device: {Device}")
    print(f"[OK] Checkpoint: {CheckpointPath}")
    print(f"[OK] Test samples: {len(TestDataset)}")
    print(f"[OK] Threshold: {Args.threshold}")

    TestResults, TestSummary = EvaluateModelOnDataset(
        Model=Model,
        Dataset=TestDataset,
        Device=Device,
        Threshold=Args.threshold,
    )

    ResultsPath = MetricsDirectory / f"TestSampleMetrics{Args.feature_config}.csv"
    SummaryPath = MetricsDirectory / f"TestSummary{Args.feature_config}.json"

    TestResults.to_csv(ResultsPath, index=False)

    Audit = {
        "FeatureConfig": Args.feature_config,
        "Checkpoint": str(CheckpointPath),
        "Device": str(Device),
        "Threshold": Args.threshold,
        "TestSamples": len(TestDataset),
        "ResultsPath": str(ResultsPath),
        "SummaryPath": str(SummaryPath),
        "Summary": TestSummary,
    }

    SaveJson(
        Audit,
        SummaryPath,
    )

    print("[OK] Evaluacion completada")
    print(f"[OK] Resultados por muestra: {ResultsPath}")
    print(f"[OK] Resumen: {SummaryPath}")
    print("")
    print("Resumen test:")
    for Key, Value in TestSummary.items():
        print(f"  {Key}: {Value}")


if __name__ == "__main__":
    Main()