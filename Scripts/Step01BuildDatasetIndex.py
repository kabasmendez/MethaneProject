import argparse
import json
import sys
from pathlib import Path

import yaml

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TacoIndex import (  # noqa
    LoadTacoDataset,
    GetTacoSampleTable,
    GetTacoFlattenedTable,
    GetTacoProductTable,
    GetTacoProductPresence,
    MergeSampleTableWithProductPresence,
    SummarizeColumns,
    SummarizeProductPresence,
)

from Source.Filters import DetectFilterColumns, ApplyMandatoryFilters  # noqa
from Source.SplitUtils import CreateTrainValTestSplit, SaveSplitIds  # noqa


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


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)

    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)
    RunDirectory = Path(Args.run)

    TablesDirectory = RunDirectory / "Tables"
    TablesDirectory.mkdir(parents=True, exist_ok=True)

    Config = LoadConfig(ConfigPath)

    DataRoot = Config["DataRoot"]
    DatasetName = Config["DatasetName"]

    Dataset, DatasetInfo = LoadTacoDataset(
        DataRoot,
        DatasetName,
    )

    SampleTable = GetTacoSampleTable(Dataset)
    FlattenedTable = GetTacoFlattenedTable(Dataset)

    ProductTable = GetTacoProductTable(FlattenedTable)
    ProductPresence = GetTacoProductPresence(ProductTable)

    EnrichedSampleTable = MergeSampleTableWithProductPresence(
        SampleTable,
        ProductPresence,
    )

    # Guardar tablas base
    SampleTable.to_csv(
        TablesDirectory / "TacoSampleIndex.csv",
        index=False,
    )

    ProductTable.to_csv(
        TablesDirectory / "TacoProductIndex.csv",
        index=False,
    )

    ProductPresence.to_csv(
        TablesDirectory / "TacoProductPresence.csv",
        index=False,
    )

    EnrichedSampleTable.to_csv(
        TablesDirectory / "TacoSampleIndexEnriched.csv",
        index=False,
    )

    # Resúmenes
    SampleColumnSummary = SummarizeColumns(EnrichedSampleTable)
    SampleColumnSummary.to_csv(
        TablesDirectory / "TacoSampleColumnSummary.csv",
        index=False,
    )

    ProductPresenceSummary = SummarizeProductPresence(ProductPresence)
    ProductPresenceSummary.to_csv(
        TablesDirectory / "TacoProductPresenceSummary.csv",
        index=False,
    )

    # Detección de columnas de filtro
    DetectedColumnsTable, DetectedColumns = DetectFilterColumns(
        EnrichedSampleTable,
    )

    DetectedColumnsTable.to_csv(
        TablesDirectory / "DetectedColumns.csv",
        index=False,
    )

    # Filtros
    FilteredTable, FilterReport = ApplyMandatoryFilters(
        EnrichedSampleTable,
        DetectedColumns,
        Config,
    )

    FilteredTable.to_csv(
        TablesDirectory / "FilteredSampleIndex.csv",
        index=False,
    )

    FilterReport.to_csv(
        TablesDirectory / "FilterReport.csv",
        index=False,
    )

    # Split reconstruido después de filtros
    SplitWasCreated = False
    IdColumn = None

    if len(FilteredTable) >= 10:
        SplitTable, SplitSummary, IdColumn = CreateTrainValTestSplit(
            FilteredTable,
            Config,
        )

        SplitTable.to_csv(
            TablesDirectory / "SplitSampleIndex.csv",
            index=False,
        )

        SplitSummary.to_csv(
            TablesDirectory / "SplitSummary.csv",
            index=False,
        )

        SaveSplitIds(
            SplitTable,
            IdColumn,
            TablesDirectory,
        )

        SplitWasCreated = True

    AuditDataset = {
        "DatasetInfo": {
            "DataRoot": DatasetInfo["DataRoot"],
            "DatasetName": DatasetInfo["DatasetName"],
            "DatasetPath": DatasetInfo["DatasetPath"],
        },
        "SampleRows": int(len(SampleTable)),
        "FlattenedRows": int(len(FlattenedTable)),
        "ProductRows": int(len(ProductTable)),
        "ProductPresenceRows": int(len(ProductPresence)),
        "FilteredSamples": int(len(FilteredTable)),
        "SplitWasCreated": SplitWasCreated,
        "IdColumn": IdColumn,
        "TablesDirectory": str(TablesDirectory),
        "Filters": Config.get("Filters", {}),
        "Split": Config.get("Split", {}),
    }

    SaveJson(
        AuditDataset,
        RunDirectory / "AuditDataset.json",
    )

    WriteLog(
        RunDirectory,
        "Dataset TACO cargado correctamente usando ds.data como tabla de muestras",
    )
    WriteLog(
        RunDirectory,
        f"Muestras ds.data: {len(SampleTable)}",
    )
    WriteLog(
        RunDirectory,
        f"Filas flatten auxiliares: {len(FlattenedTable)}",
    )
    WriteLog(
        RunDirectory,
        f"Muestras despues de filtros: {len(FilteredTable)}",
    )
    WriteLog(
        RunDirectory,
        f"Split creado: {SplitWasCreated}",
    )

    print("[OK] Dataset TACO cargado")
    print(f"[OK] Muestras ds.data: {len(SampleTable)}")
    print(f"[OK] Filas flatten auxiliares: {len(FlattenedTable)}")
    print(f"[OK] Muestras filtradas: {len(FilteredTable)}")
    print(f"[OK] Tablas guardadas en: {TablesDirectory}")


if __name__ == "__main__":
    Main()