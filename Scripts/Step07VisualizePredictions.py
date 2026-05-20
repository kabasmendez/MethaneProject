import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TacoIndex import LoadTacoDataset, GetTacoSampleTable  # noqa
from Source.ReadTacoSample import ReadFullTacoSample  # noqa
from Source.FeatureEngineering import (  # noqa
    BuildConfigATensor,
    BuildConfigBTensor,
    NormalizeChannelRobust,
)
from Source.UnetModel import BuildUnetFromConfig  # noqa
from Source.EvaluationUtils import (  # noqa
    LoadCheckpointStateDict,
    ComputeSampleMetrics,
)
from Source.PredictionVisualization import SavePredictionFigure  # noqa


def LoadConfig(ConfigPath):
    with open(ConfigPath, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def BuildTensorByConfig(Target, Reference, FeatureConfig):
    if FeatureConfig == "ConfigA":
        XTensor, FeatureNames, _ = BuildConfigATensor(
            Target,
            Reference,
            Normalize=True,
        )

    elif FeatureConfig == "ConfigB":
        XTensor, FeatureNames, _ = BuildConfigBTensor(
            Target,
            Reference,
            Normalize=True,
        )

    else:
        raise ValueError(f"FeatureConfig no reconocido: {FeatureConfig}")

    return XTensor, FeatureNames


def PredictSample(Model, XTensor, Device):
    X = torch.tensor(XTensor, dtype=torch.float32).unsqueeze(0).to(Device)

    with torch.no_grad():
        Logits = Model(X)
        Probability = torch.sigmoid(Logits)[0, 0].detach().cpu().numpy()

    return Probability


def GetMetadata(SampleTable, SampleId):
    Row = SampleTable.loc[
        SampleTable["id"].astype(str) == str(SampleId)
    ].iloc[0]

    Metadata = {
        "Country": Row.get("site:country", ""),
        "Location": Row.get("site:location_name", ""),
        "CaseStudy": Row.get("detection:case_study", ""),
        "Sector": Row.get("detection:sector", ""),
        "Observability": Row.get("quality:observability", ""),
        "PercentageClear": Row.get("quality:percentage_clear", ""),
        "WindU": Row.get("meteo:wind_u", ""),
        "WindV": Row.get("meteo:wind_v", ""),
        "SolarZenith": Row.get("satellite:sza", ""),
        "ViewZenith": Row.get("satellite:vza", ""),
        "OriginalSplit": Row.get("split", ""),
    }

    return Metadata


def SelectSampleIds(TestIds, MaxSamples, Mode, Seed):
    if MaxSamples is None or MaxSamples >= len(TestIds):
        return TestIds

    if Mode == "first":
        return TestIds[:MaxSamples]

    if Mode == "random":
        Random = np.random.default_rng(Seed)
        Indices = Random.choice(len(TestIds), size=MaxSamples, replace=False)
        return [TestIds[Index] for Index in Indices]

    raise ValueError(f"Modo no soportado: {Mode}")


def Main():
    Parser = argparse.ArgumentParser()

    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Parser.add_argument("--feature-config", required=True, choices=["ConfigA", "ConfigB"])
    Parser.add_argument("--checkpoint", default=None)
    Parser.add_argument("--threshold", type=float, default=0.5)
    Parser.add_argument("--max-samples", type=int, default=24)
    Parser.add_argument("--mode", choices=["first", "random"], default="random")
    Parser.add_argument("--seed", type=int, default=42)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    FiguresDirectory = RunDirectory / "Figures" / f"Predictions{Args.feature_config}"
    FiguresDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

    Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    TacoDataset, DatasetInfo = LoadTacoDataset(
        Config["DataRoot"],
        Config["DatasetName"],
    )

    SampleTable = GetTacoSampleTable(TacoDataset)

    TestIdsPath = TablesDirectory / "TestIds.csv"
    TestIds = pd.read_csv(TestIdsPath).iloc[:, 0].astype(str).tolist()

    SelectedIds = SelectSampleIds(
        TestIds=TestIds,
        MaxSamples=Args.max_samples,
        Mode=Args.mode,
        Seed=Args.seed,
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
    Model.eval()

    PredColor = "cyan" if Args.feature_config == "ConfigA" else "red"

    Rows = []

    print("[OK] Inicio visualizacion de predicciones")
    print(f"[OK] FeatureConfig: {Args.feature_config}")
    print(f"[OK] Device: {Device}")
    print(f"[OK] Checkpoint: {CheckpointPath}")
    print(f"[OK] Samples seleccionadas: {len(SelectedIds)}")
    print(f"[OK] Output figures: {FiguresDirectory}")

    for SampleId in tqdm(SelectedIds, desc="Visualizing"):
        SampleData = ReadFullTacoSample(
            TacoDataset,
            SampleTable,
            SampleId,
        )

        Target = SampleData["Target"]
        Reference = SampleData["Reference"]
        Plume = SampleData["Plume"]
        CH4 = SampleData["CH4"]

        XTensor, FeatureNames = BuildTensorByConfig(
            Target=Target,
            Reference=Reference,
            FeatureConfig=Args.feature_config,
        )

        Probability = PredictSample(
            Model=Model,
            XTensor=XTensor,
            Device=Device,
        )

        Metrics = ComputeSampleMetrics(
            Probability=Probability,
            TargetMask=Plume,
            Threshold=Args.threshold,
        )

        PredMask = (Probability >= Args.threshold).astype(np.uint8)
        GTMask = (Plume > 0).astype(np.uint8)
        CH4Show = NormalizeChannelRobust(CH4)

        Metadata = GetMetadata(
            SampleTable,
            SampleId,
        )

        OutputPath = FiguresDirectory / f"{SampleId}_{Args.feature_config}.png"

        SavePredictionFigure(
            OutputPath=OutputPath,
            CH4Show=CH4Show,
            Probability=Probability,
            GTMask=GTMask,
            PredMask=PredMask,
            Metrics=Metrics,
            SampleId=SampleId,
            Metadata=Metadata,
            FeatureConfig=Args.feature_config,
            Threshold=Args.threshold,
            PredColor=PredColor,
        )

        Row = {
            "SampleId": SampleId,
            "FeatureConfig": Args.feature_config,
            "FigurePath": str(OutputPath),
            "Threshold": Args.threshold,
            **Metrics,
            **Metadata,
        }

        Rows.append(Row)

    OutputTable = TablesDirectory / f"VisualizedPredictions{Args.feature_config}.csv"
    pd.DataFrame(Rows).to_csv(OutputTable, index=False)

    print("[OK] Visualizacion completada")
    print(f"[OK] Figuras: {FiguresDirectory}")
    print(f"[OK] Tabla: {OutputTable}")


if __name__ == "__main__":
    Main()
    