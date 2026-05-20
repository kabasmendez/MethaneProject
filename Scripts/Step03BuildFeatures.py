import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
import yaml

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TacoIndex import LoadTacoDataset, GetTacoSampleTable  # noqa
from Source.ReadTacoSample import ReadFullTacoSample  # noqa
from Source.FeatureEngineering import (  # noqa
    BuildConfigATensor,
    BuildConfigBTensor,
    ValidateFeatureTensor,
    SummarizeFeatureChannels,
)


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


def SelectSampleIds(FilteredSampleIndexPath, NumberOfSamples, Seed):
    """
    Selecciona muestras filtradas para validar ingeniería de variables.
    """

    FilteredTable = pd.read_csv(FilteredSampleIndexPath)

    if "id" not in FilteredTable.columns:
        raise ValueError("FilteredSampleIndex.csv no contiene columna 'id'.")

    SampleIds = FilteredTable["id"].dropna().astype(str).tolist()

    if len(SampleIds) == 0:
        raise ValueError("No hay muestras filtradas disponibles.")

    random.seed(Seed)

    NumberOfSamples = min(NumberOfSamples, len(SampleIds))

    return random.sample(SampleIds, NumberOfSamples)


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Parser.add_argument("--samples", type=int, default=5)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    TablesDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

    Seed = int(Config.get("Seed", 42))

    FilteredSampleIndexPath = TablesDirectory / "FilteredSampleIndex.csv"

    if not FilteredSampleIndexPath.exists():
        raise FileNotFoundError(
            f"No existe {FilteredSampleIndexPath}. Ejecuta primero Step01BuildDatasetIndex.py"
        )

    SelectedSampleIds = SelectSampleIds(
        FilteredSampleIndexPath,
        Args.samples,
        Seed,
    )

    Dataset, DatasetInfo = LoadTacoDataset(
        Config["DataRoot"],
        Config["DatasetName"],
    )

    SampleTable = GetTacoSampleTable(Dataset)

    ValidationRows = []
    ChannelRows = []

    for Counter, SampleId in enumerate(SelectedSampleIds, start=1):
        SampleData = ReadFullTacoSample(
            Dataset,
            SampleTable,
            SampleId,
        )

        Target = SampleData["Target"]
        Reference = SampleData["Reference"]
        Plume = SampleData["Plume"]

        ConfigATensor, ConfigAFeatures, FeatureDictionaryA = BuildConfigATensor(
            Target,
            Reference,
            Normalize=True,
        )

        ConfigBTensor, ConfigBFeatures, FeatureDictionaryB = BuildConfigBTensor(
            Target,
            Reference,
            Normalize=True,
        )

        ValidationA = ValidateFeatureTensor(
            ConfigATensor,
            ExpectedChannels=7,
        )

        ValidationB = ValidateFeatureTensor(
            ConfigBTensor,
            ExpectedChannels=9,
        )

        ValidationRows.append(
            {
                "SampleId": SampleId,
                "Config": "ConfigA",
                **ValidationA,
                "PlumePixels": int((Plume > 0).sum()),
            }
        )

        ValidationRows.append(
            {
                "SampleId": SampleId,
                "Config": "ConfigB",
                **ValidationB,
                "PlumePixels": int((Plume > 0).sum()),
            }
        )

        ChannelRows.extend(
            SummarizeFeatureChannels(
                ConfigATensor,
                ConfigAFeatures,
                SampleId,
                "ConfigA",
            )
        )

        ChannelRows.extend(
            SummarizeFeatureChannels(
                ConfigBTensor,
                ConfigBFeatures,
                SampleId,
                "ConfigB",
            )
        )

        print(f"[OK] Features validadas {Counter}/{len(SelectedSampleIds)}: {SampleId}")

    FeatureTensorCheck = pd.DataFrame(ValidationRows)
    FeatureTensorCheck.to_csv(
        TablesDirectory / "FeatureTensorCheck.csv",
        index=False,
    )

    FeatureChannelSummary = pd.DataFrame(ChannelRows)
    FeatureChannelSummary.to_csv(
        TablesDirectory / "FeatureChannelSummary.csv",
        index=False,
    )

    ConfigAValidation = FeatureTensorCheck[
        FeatureTensorCheck["Config"] == "ConfigA"
    ].copy()

    ConfigBValidation = FeatureTensorCheck[
        FeatureTensorCheck["Config"] == "ConfigB"
    ].copy()

    ConfigAValidation.to_csv(
        TablesDirectory / "FeatureValidationConfigA.csv",
        index=False,
    )

    ConfigBValidation.to_csv(
        TablesDirectory / "FeatureValidationConfigB.csv",
        index=False,
    )

    AuditFeatures = {
        "SelectedSampleIds": SelectedSampleIds,
        "NumberOfSamples": len(SelectedSampleIds),
        "ConfigA": {
            "ExpectedChannels": 7,
            "Features": [
                "B8A",
                "B11",
                "B12",
                "NDSWIRI",
                "RatioB12B11",
                "RatioB12B8A",
                "MBMP",
            ],
            "AllValid": bool(ConfigAValidation["IsValid"].all()),
        },
        "ConfigB": {
            "ExpectedChannels": 9,
            "Features": [
                "B8A",
                "B11",
                "B12",
                "NDSWIRI",
                "RatioB12B11",
                "RatioB12B8A",
                "MBMP",
                "MBMPPlus",
                "DualEnhancementB12B11",
            ],
            "AllValid": bool(ConfigBValidation["IsValid"].all()),
        },
        "TablesDirectory": str(TablesDirectory),
    }

    SaveJson(
        AuditFeatures,
        RunDirectory / "AuditFeatures.json",
    )

    WriteLog(
        RunDirectory,
        f"Ingenieria de variables validada en {len(SelectedSampleIds)} muestras",
    )

    print("[OK] Ingenieria de variables completada")
    print(f"[OK] FeatureTensorCheck: {TablesDirectory / 'FeatureTensorCheck.csv'}")
    print(f"[OK] FeatureChannelSummary: {TablesDirectory / 'FeatureChannelSummary.csv'}")
    print(f"[OK] AuditFeatures: {RunDirectory / 'AuditFeatures.json'}")


if __name__ == "__main__":
    Main()