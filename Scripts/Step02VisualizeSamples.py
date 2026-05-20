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
from Source.ReadTacoSample import ReadFullTacoSample, ValidateReadSample  # noqa
from Source.VisualizeSamples import PlotTacoSampleOverview  # noqa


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


def SelectRandomSampleIds(FilteredSampleIndexPath, NumberOfSamples, Seed):
    """
    Selecciona IDs aleatorios desde FilteredSampleIndex.csv.
    """

    FilteredTable = pd.read_csv(FilteredSampleIndexPath)

    if "id" not in FilteredTable.columns:
        raise ValueError("FilteredSampleIndex.csv no contiene columna 'id'.")

    SampleIds = FilteredTable["id"].dropna().astype(str).tolist()

    if len(SampleIds) == 0:
        raise ValueError("No hay SampleIds disponibles para visualizar.")

    random.seed(Seed)

    NumberOfSamples = min(NumberOfSamples, len(SampleIds))

    SelectedSampleIds = random.sample(SampleIds, NumberOfSamples)

    return SelectedSampleIds


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Parser.add_argument("--samples", type=int, default=None)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    FiguresDirectory = RunDirectory / "Figures"
    FiguresDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

    VisualizationConfig = Config.get("Visualization", {})
    LoggingConfig = Config.get("Logging", {})

    ShowFigures = bool(
        VisualizationConfig.get(
            "ShowFigures",
            LoggingConfig.get("ShowFigures", True),
        )
    )

    SaveExploratoryFigures = bool(
        VisualizationConfig.get(
            "SaveExploratoryFigures",
            LoggingConfig.get("SaveExploratoryFigures", False),
        )
    )

    NumberOfSamples = Args.samples

    if NumberOfSamples is None:
        NumberOfSamples = int(
            VisualizationConfig.get("NumberOfRandomSamples", 3)
        )

    Seed = int(Config.get("Seed", 42))

    FilteredSampleIndexPath = TablesDirectory / "FilteredSampleIndex.csv"

    if not FilteredSampleIndexPath.exists():
        raise FileNotFoundError(
            f"No existe {FilteredSampleIndexPath}. Ejecuta primero Step01BuildDatasetIndex.py"
        )

    SelectedSampleIds = SelectRandomSampleIds(
        FilteredSampleIndexPath,
        NumberOfSamples,
        Seed,
    )

    Dataset, DatasetInfo = LoadTacoDataset(
        Config["DataRoot"],
        Config["DatasetName"],
    )

    SampleTable = GetTacoSampleTable(Dataset)

    ValidationRecords = []

    for Counter, SampleId in enumerate(SelectedSampleIds, start=1):
        SampleData = ReadFullTacoSample(
            Dataset,
            SampleTable,
            SampleId,
        )

        Validation = ValidateReadSample(SampleData)
        ValidationRecords.append(Validation)

        SavePath = None

        if SaveExploratoryFigures:
            SavePath = FiguresDirectory / f"SampleOverview{Counter:02d}.png"

        PlotTacoSampleOverview(
            SampleData,
            ShowFigure=ShowFigures,
            SavePath=SavePath,
        )

        print(f"[OK] Muestra visualizada {Counter}/{len(SelectedSampleIds)}: {SampleId}")

    ValidationTable = pd.DataFrame(ValidationRecords)
    ValidationTable.to_csv(
        TablesDirectory / "VisualizedSamplesValidation.csv",
        index=False,
    )

    SaveJson(
        {
            "SelectedSampleIds": SelectedSampleIds,
            "NumberOfSamples": len(SelectedSampleIds),
            "ShowFigures": ShowFigures,
            "SaveExploratoryFigures": SaveExploratoryFigures,
        },
        RunDirectory / "AuditVisualization.json",
    )

    WriteLog(
        RunDirectory,
        f"Visualizacion de muestras completada. Muestras: {len(SelectedSampleIds)}",
    )

    print("[OK] Visualizacion completada")
    print(f"[OK] Validacion guardada en: {TablesDirectory / 'VisualizedSamplesValidation.csv'}")


if __name__ == "__main__":
    Main()