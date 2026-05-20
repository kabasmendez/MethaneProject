#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step10BuildQualitativeArticlePanels.py

Construye la base para los paneles cualitativos del artículo.
Esta primera versión realiza:

1. Carga de tablas de predicciones visualizadas para ConfigA y ConfigB.
2. Selección automática de mejores y peores casos según ConfigB.
3. Incorporación de metadatos relevantes por muestra.
4. Creación de estructura de carpetas para salidas del artículo.
5. Exportación de tablas resumen con los casos seleccionados.

La siguiente iteración conectará:
- inferencia limpia por muestra
- render de imágenes individuales
- construcción del mosaico final de 3 columnas
"""

from pathlib import Path
import json
import argparse
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

DEFAULT_PROJECT_ROOT = Path("/data/users/kabasmen/MethaneProject")
DEFAULT_DATASET_PATH = Path("/data/databases/METHANE_DATASETS_TACOv2/methaneset-s2-finetune")

DEFAULT_RUN_A = DEFAULT_PROJECT_ROOT / "Outputs" / "Runs" / "20260513T005615RobustUnetConfigA"
DEFAULT_RUN_B = DEFAULT_PROJECT_ROOT / "Outputs" / "Runs" / "20260513T005615RobustUnetConfigB"

DEFAULT_OUTPUT_ROOT = DEFAULT_PROJECT_ROOT / "Outputs" / "ArticleFigures" / "QualitativePanels"

DEFAULT_TOP_CASES = 3
DEFAULT_THRESHOLD = 0.5


# ============================================================
# UTILIDADES DE SISTEMA
# ============================================================

def EnsureDirectory(PathLike):
    PathLike = Path(PathLike)
    PathLike.mkdir(parents=True, exist_ok=True)
    return PathLike


def PrintSection(Title):
    print("\n" + "=" * 80)
    print(Title)
    print("=" * 80)


def SaveJson(Data, OutputPath):
    OutputPath = Path(OutputPath)
    EnsureDirectory(OutputPath.parent)
    with open(OutputPath, "w", encoding="utf-8") as f:
        json.dump(Data, f, indent=2, ensure_ascii=False)
    print(f"Guardado: {OutputPath}")


# ============================================================
# RESOLUCIÓN DE RUTAS
# ============================================================

def ResolvePredictionTablePath(RunDirectory, ConfigName):
    TablesDirectory = Path(RunDirectory) / "Tables"
    Candidate = TablesDirectory / f"VisualizedPredictions{ConfigName}.csv"

    if not Candidate.exists():
        raise FileNotFoundError(
            f"No se encontró la tabla esperada: {Candidate}"
        )
    return Candidate


def ResolveMetadataTablePath(RunDirectory):
    TablesDirectory = Path(RunDirectory) / "Tables"

    Candidates = [
        TablesDirectory / "SplitSampleIndex.csv",
        TablesDirectory / "FilteredSampleIndex.csv",
        TablesDirectory / "TacoSampleIndexEnriched.csv",
        TablesDirectory / "TacoSampleIndex.csv",
    ]

    for Candidate in Candidates:
        if Candidate.exists():
            return Candidate

    raise FileNotFoundError(
        f"No se encontró tabla de metadatos en {TablesDirectory}"
    )


def BuildOutputDirectories(OutputRoot):
    OutputRoot = EnsureDirectory(OutputRoot)

    BestDirectory = EnsureDirectory(OutputRoot / "BestCases")
    WorstDirectory = EnsureDirectory(OutputRoot / "WorstCases")
    TablesDirectory = EnsureDirectory(OutputRoot / "Tables")
    LogsDirectory = EnsureDirectory(OutputRoot / "Logs")

    return {
        "OutputRoot": OutputRoot,
        "BestDirectory": BestDirectory,
        "WorstDirectory": WorstDirectory,
        "TablesDirectory": TablesDirectory,
        "LogsDirectory": LogsDirectory,
    }


# ============================================================
# CARGA DE TABLAS
# ============================================================

def LoadPredictionTable(CsvPath, ConfigName):
    CsvPath = Path(CsvPath)
    DataFrame = pd.read_csv(CsvPath)

    RequiredColumns = ["SampleId", "IoU", "Dice", "Precision", "Recall"]
    MissingColumns = [Col for Col in RequiredColumns if Col not in DataFrame.columns]
    if MissingColumns:
        raise ValueError(
            f"Faltan columnas en {CsvPath.name}: {MissingColumns}"
        )

    DataFrame = DataFrame.copy()
    DataFrame["SampleId"] = DataFrame["SampleId"].astype(str)

    for Metric in ["IoU", "Dice", "Precision", "Recall"]:
        DataFrame[Metric] = pd.to_numeric(DataFrame[Metric], errors="coerce")

    DataFrame["ScoreMean"] = (DataFrame["Dice"] + DataFrame["IoU"]) / 2.0
    DataFrame["FeatureConfig"] = ConfigName

    return DataFrame


def LoadMetadataTable(CsvPath):
    CsvPath = Path(CsvPath)
    Meta = pd.read_csv(CsvPath)

    RenameMap = {}

    if "id" in Meta.columns:
        RenameMap["id"] = "SampleId"
    if "site:country" in Meta.columns:
        RenameMap["site:country"] = "Country"
    if "detection:sector" in Meta.columns:
        RenameMap["detection:sector"] = "Sector"
    if "quality:percentage_clear" in Meta.columns:
        RenameMap["quality:percentage_clear"] = "Clear"
    if "site:location_name" in Meta.columns:
        RenameMap["site:location_name"] = "Location"
    if "detection:case_study" in Meta.columns:
        RenameMap["detection:case_study"] = "CaseStudy"
    if "Split" in Meta.columns:
        RenameMap["Split"] = "Split"
    elif "split" in Meta.columns:
        RenameMap["split"] = "Split"

    Meta = Meta.rename(columns=RenameMap)

    if "SampleId" not in Meta.columns:
        raise ValueError(
            f"No se encontró columna SampleId en {CsvPath}"
        )

    KeepColumns = [Col for Col in [
        "SampleId", "Country", "Sector", "Clear", "Location", "CaseStudy", "Split"
    ] if Col in Meta.columns]

    Meta = Meta[KeepColumns].copy()
    Meta["SampleId"] = Meta["SampleId"].astype(str)
    Meta = Meta.drop_duplicates(subset=["SampleId"])

    return Meta


# ============================================================
# SELECCIÓN AUTOMÁTICA DE CASOS
# ============================================================

def SelectBestCases(MetricsTable, NumberOfCases=3):
    SelectedRows = []
    PriorityMetrics = ["Dice", "IoU", "ScoreMean"]

    for MetricName in PriorityMetrics:
        Ranked = MetricsTable.sort_values(MetricName, ascending=False)
        for _, Row in Ranked.iterrows():
            SampleId = str(Row["SampleId"])
            AlreadySelected = any(str(Prev["SampleId"]) == SampleId for Prev in SelectedRows)
            if not AlreadySelected:
                SelectedRows.append(Row)
                break

    SelectedTable = pd.DataFrame(SelectedRows).drop_duplicates(subset=["SampleId"])
    SelectedTable = SelectedTable.head(NumberOfCases).reset_index(drop=True)
    SelectedTable["CaseGroup"] = "Best"

    return SelectedTable


def SelectWorstCases(MetricsTable, NumberOfCases=3):
    SelectedRows = []
    PriorityMetrics = ["Dice", "IoU", "ScoreMean"]

    for MetricName in PriorityMetrics:
        Ranked = MetricsTable.sort_values(MetricName, ascending=True)
        for _, Row in Ranked.iterrows():
            SampleId = str(Row["SampleId"])
            AlreadySelected = any(str(Prev["SampleId"]) == SampleId for Prev in SelectedRows)
            if not AlreadySelected:
                SelectedRows.append(Row)
                break

    SelectedTable = pd.DataFrame(SelectedRows).drop_duplicates(subset=["SampleId"])
    SelectedTable = SelectedTable.head(NumberOfCases).reset_index(drop=True)
    SelectedTable["CaseGroup"] = "Worst"

    return SelectedTable


def BuildCaseSelectionTable(ConfigATable, ConfigBTable, MetadataTable, NumberOfCases=3):
    BestCasesB = SelectBestCases(ConfigBTable, NumberOfCases=NumberOfCases)
    WorstCasesB = SelectWorstCases(ConfigBTable, NumberOfCases=NumberOfCases)

    SelectedCases = pd.concat([BestCasesB, WorstCasesB], ignore_index=True)

    RenameA = {
        "Dice": "DiceConfigA",
        "IoU": "IoUConfigA",
        "Precision": "PrecisionConfigA",
        "Recall": "RecallConfigA",
        "ScoreMean": "ScoreMeanConfigA",
    }

    RenameB = {
        "Dice": "DiceConfigB",
        "IoU": "IoUConfigB",
        "Precision": "PrecisionConfigB",
        "Recall": "RecallConfigB",
        "ScoreMean": "ScoreMeanConfigB",
    }

    MetricsA = ConfigATable[["SampleId", "Dice", "IoU", "Precision", "Recall", "ScoreMean"]].rename(columns=RenameA)
    MetricsB = ConfigBTable[["SampleId", "Dice", "IoU", "Precision", "Recall", "ScoreMean"]].rename(columns=RenameB)

    Selection = SelectedCases[["SampleId", "CaseGroup"]].copy()
    Selection = Selection.merge(MetricsA, on="SampleId", how="left")
    Selection = Selection.merge(MetricsB, on="SampleId", how="left")
    Selection = Selection.merge(MetadataTable, on="SampleId", how="left")

    Selection["DeltaDiceBMinusA"] = Selection["DiceConfigB"] - Selection["DiceConfigA"]
    Selection["DeltaIoUBMinusA"] = Selection["IoUConfigB"] - Selection["IoUConfigA"]
    Selection["DeltaPrecisionBMinusA"] = Selection["PrecisionConfigB"] - Selection["PrecisionConfigA"]
    Selection["DeltaRecallBMinusA"] = Selection["RecallConfigB"] - Selection["RecallConfigA"]

    Selection["CaseOrder"] = 0
    Selection.loc[Selection["CaseGroup"].eq("Best"), "CaseOrder"] = np.arange(
        1, 1 + Selection["CaseGroup"].eq("Best").sum()
    )
    Selection.loc[Selection["CaseGroup"].eq("Worst"), "CaseOrder"] = np.arange(
        1, 1 + Selection["CaseGroup"].eq("Worst").sum()
    )

    BestSelection = Selection[Selection["CaseGroup"].eq("Best")].copy().reset_index(drop=True)
    WorstSelection = Selection[Selection["CaseGroup"].eq("Worst")].copy().reset_index(drop=True)

    return Selection, BestSelection, WorstSelection


# ============================================================
# EXPORTACIÓN
# ============================================================

def SaveSelectionTables(SelectionTable, BestTable, WorstTable, TablesDirectory):
    TablesDirectory = EnsureDirectory(TablesDirectory)

    SelectionPath = TablesDirectory / "SelectedQualitativeCases.csv"
    BestPath = TablesDirectory / "SelectedBestCases.csv"
    WorstPath = TablesDirectory / "SelectedWorstCases.csv"

    SelectionTable.to_csv(SelectionPath, index=False)
    BestTable.to_csv(BestPath, index=False)
    WorstTable.to_csv(WorstPath, index=False)

    print(f"Guardado: {SelectionPath}")
    print(f"Guardado: {BestPath}")
    print(f"Guardado: {WorstPath}")


def SaveRunSummary(SelectionTable, RunADirectory, RunBDirectory, DatasetPath, OutputPath):
    Summary = {
        "RunDirectoryConfigA": str(RunADirectory),
        "RunDirectoryConfigB": str(RunBDirectory),
        "DatasetPath": str(DatasetPath),
        "TotalSelectedCases": int(len(SelectionTable)),
        "BestCases": int((SelectionTable["CaseGroup"] == "Best").sum()),
        "WorstCases": int((SelectionTable["CaseGroup"] == "Worst").sum()),
        "SelectedSampleIds": SelectionTable["SampleId"].astype(str).tolist(),
    }
    SaveJson(Summary, OutputPath)


# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def RunStep10(
    ProjectRoot,
    DatasetPath,
    RunDirectoryConfigA,
    RunDirectoryConfigB,
    OutputRoot,
    NumberOfCases=3,
    Threshold=0.5,
):
    PrintSection("Step10 BuildQualitativeArticlePanels")

    OutputDirectories = BuildOutputDirectories(OutputRoot)

    PredictionTableAPath = ResolvePredictionTablePath(RunDirectoryConfigA, "ConfigA")
    PredictionTableBPath = ResolvePredictionTablePath(RunDirectoryConfigB, "ConfigB")
    MetadataTablePath = ResolveMetadataTablePath(RunDirectoryConfigB)

    print(f"Tabla ConfigA: {PredictionTableAPath}")
    print(f"Tabla ConfigB: {PredictionTableBPath}")
    print(f"Tabla metadatos: {MetadataTablePath}")

    ConfigATable = LoadPredictionTable(PredictionTableAPath, "ConfigA")
    ConfigBTable = LoadPredictionTable(PredictionTableBPath, "ConfigB")
    MetadataTable = LoadMetadataTable(MetadataTablePath)

    PrintSection("Resumen tablas cargadas")
    print(f"ConfigA: {ConfigATable.shape}")
    print(f"ConfigB: {ConfigBTable.shape}")
    print(f"Metadata: {MetadataTable.shape}")

    SelectionTable, BestTable, WorstTable = BuildCaseSelectionTable(
        ConfigATable=ConfigATable,
        ConfigBTable=ConfigBTable,
        MetadataTable=MetadataTable,
        NumberOfCases=NumberOfCases,
    )

    PrintSection("Casos seleccionados")
    print(SelectionTable[[
        "SampleId",
        "CaseGroup",
        "DiceConfigA",
        "DiceConfigB",
        "IoUConfigA",
        "IoUConfigB",
        "Country",
        "Location",
        "Split",
    ]])

    SaveSelectionTables(
        SelectionTable=SelectionTable,
        BestTable=BestTable,
        WorstTable=WorstTable,
        TablesDirectory=OutputDirectories["TablesDirectory"],
    )

    SaveRunSummary(
        SelectionTable=SelectionTable,
        RunADirectory=RunDirectoryConfigA,
        RunBDirectory=RunDirectoryConfigB,
        DatasetPath=DatasetPath,
        OutputPath=OutputDirectories["LogsDirectory"] / "Step10Summary.json",
    )

    PrintSection("Estado actual del Step10")
    print("La base de selección y organización quedó construida correctamente.")
    print("La siguiente iteración añadirá la lectura de muestras, la inferencia limpia y el render de paneles.")

    return {
        "SelectionTable": SelectionTable,
        "BestTable": BestTable,
        "WorstTable": WorstTable,
        "OutputDirectories": OutputDirectories,
    }


# ============================================================
# ARGPARSE
# ============================================================

def BuildArgumentParser():
    Parser = argparse.ArgumentParser(
        description="Construye la base para los paneles cualitativos del artículo."
    )

    Parser.add_argument(
        "--ProjectRoot",
        type=str,
        default=str(DEFAULT_PROJECT_ROOT),
        help="Raíz del proyecto MethaneProject."
    )

    Parser.add_argument(
        "--DatasetPath",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Ruta del dataset methaneset-s2-finetune."
    )

    Parser.add_argument(
        "--RunDirectoryConfigA",
        type=str,
        default=str(DEFAULT_RUN_A),
        help="Directorio de la corrida de ConfigA."
    )

    Parser.add_argument(
        "--RunDirectoryConfigB",
        type=str,
        default=str(DEFAULT_RUN_B),
        help="Directorio de la corrida de ConfigB."
    )

    Parser.add_argument(
        "--OutputRoot",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Directorio raíz de salida para paneles cualitativos."
    )

    Parser.add_argument(
        "--NumberOfCases",
        type=int,
        default=DEFAULT_TOP_CASES,
        help="Número de mejores y peores casos a seleccionar."
    )

    Parser.add_argument(
        "--Threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Threshold de binarización para la etapa de render posterior."
    )

    return Parser


def Main():
    Parser = BuildArgumentParser()
    Args = Parser.parse_args()

    RunStep10(
        ProjectRoot=Path(Args.ProjectRoot),
        DatasetPath=Path(Args.DatasetPath),
        RunDirectoryConfigA=Path(Args.RunDirectoryConfigA),
        RunDirectoryConfigB=Path(Args.RunDirectoryConfigB),
        OutputRoot=Path(Args.OutputRoot),
        NumberOfCases=Args.NumberOfCases,
        Threshold=Args.Threshold,
    )


if __name__ == "__main__":
    Main()