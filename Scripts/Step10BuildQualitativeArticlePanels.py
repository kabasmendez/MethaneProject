#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step10BuildQualitativeArticlePanels.py

Construye paneles cualitativos limpios para el artículo y el póster.

Este script realiza:

1. Carga de métricas visualizadas de ConfigA y ConfigB.
2. Selección automática de mejores y peores casos según ConfigB.
3. Cruce con métricas de ConfigA para las mismas muestras.
4. Incorporación de metadatos geográficos y de calidad.
5. Carga de dataset TACO.
6. Carga de modelos entrenados ConfigA y ConfigB.
7. Inferencia limpia por muestra.
8. Generación de imágenes individuales limpias.
9. Construcción de mosaicos finales con tres columnas:
   CH4 + GT, Probability Map ConfigA, Probability Map ConfigB.

Convención:
Los nombres de funciones y salidas nuevas siguen estilo con mayúscula inicial.
No se usan guiones bajos en nombres de archivos nuevos.
"""

from pathlib import Path
import sys
import json
import argparse
import warnings

import numpy as np
import pandas as pd
import yaml

import torch

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager


warnings.filterwarnings("ignore")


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

PROJECT_ROOT_STRING = str(DEFAULT_PROJECT_ROOT)
if PROJECT_ROOT_STRING not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_STRING)

import tacoreader

from Source.ReadTacoSample import ReadFullTacoSample
from Source.FeatureEngineering import BuildConfigATensor, BuildConfigBTensor
from Source.UnetModel import BuildUnetFromConfig


# ============================================================
# UTILIDADES GENERALES
# ============================================================

def EnsureDirectory(PathLike):
    Directory = Path(PathLike)
    Directory.mkdir(parents=True, exist_ok=True)
    return Directory


def PrintSection(Title):
    print("\n" + "=" * 80)
    print(Title)
    print("=" * 80)


def SaveJson(Data, OutputPath):
    OutputPath = Path(OutputPath)
    EnsureDirectory(OutputPath.parent)
    with open(OutputPath, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=2, ensure_ascii=False)
    print(f"Guardado: {OutputPath}")


def SafeString(Value, Default="NA"):
    if pd.isna(Value):
        return Default
    return str(Value)


def FormatClear(Value):
    if pd.isna(Value):
        return "NA"
    try:
        return f"{float(Value):.1f}%"
    except Exception:
        return str(Value)


def SqueezeTo2D(Array):
    Array = np.asarray(Array)

    while Array.ndim > 2:
        if Array.shape[0] == 1:
            Array = Array[0]
        else:
            Array = Array.squeeze()
            break

    if Array.ndim != 2:
        raise ValueError(f"No se pudo convertir el arreglo a 2D. Shape: {Array.shape}")

    return Array


def NormalizeForDisplay(Array, Lower=2, Upper=98):
    Array = np.asarray(Array, dtype=np.float32)
    Finite = Array[np.isfinite(Array)]

    if Finite.size == 0:
        return Array, 0.0, 1.0

    VMin, VMax = np.nanpercentile(Finite, [Lower, Upper])

    if not np.isfinite(VMin) or not np.isfinite(VMax) or VMin == VMax:
        VMin, VMax = float(np.nanmin(Finite)), float(np.nanmax(Finite))

    return Array, VMin, VMax


# ============================================================
# RUTAS
# ============================================================

def ResolvePredictionTablePath(RunDirectory, ConfigName):
    TablesDirectory = Path(RunDirectory) / "Tables"
    Candidate = TablesDirectory / f"VisualizedPredictions{ConfigName}.csv"

    if not Candidate.exists():
        raise FileNotFoundError(f"No se encontró la tabla esperada: {Candidate}")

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

    raise FileNotFoundError(f"No se encontró tabla de metadatos en {TablesDirectory}")


def ResolveConfigPath(RunDirectory, ConfigName=None, ProjectRoot=DEFAULT_PROJECT_ROOT):
    RunDirectory = Path(RunDirectory)
    ProjectRoot = Path(ProjectRoot)

    Candidates = [
        RunDirectory / "ConfigUsed.yaml",
        RunDirectory / "Config.yaml",
        RunDirectory / f"{ConfigName}.yaml" if ConfigName is not None else None,
        ProjectRoot / "Configs" / f"{ConfigName}.yaml" if ConfigName is not None else None,
        ProjectRoot / "Configs" / f"{ConfigName}.yml" if ConfigName is not None else None,
    ]

    Candidates = [Candidate for Candidate in Candidates if Candidate is not None]

    for Candidate in Candidates:
        if Candidate.exists():
            print(f"Config encontrada para {ConfigName}: {Candidate}")
            return Candidate

    raise FileNotFoundError(
        "No se encontró archivo de configuración. Rutas probadas:\n"
        + "\n".join(str(Candidate) for Candidate in Candidates)
    )


def ResolveBestCheckpointPath(RunDirectory, ConfigName):
    Candidate = Path(RunDirectory) / "Checkpoints" / f"BestUnet{ConfigName}.pth"

    if not Candidate.exists():
        raise FileNotFoundError(f"No se encontró checkpoint: {Candidate}")

    return Candidate


def BuildOutputDirectories(OutputRoot):
    OutputRoot = EnsureDirectory(OutputRoot)

    BestDirectory = EnsureDirectory(OutputRoot / "BestCases")
    WorstDirectory = EnsureDirectory(OutputRoot / "WorstCases")
    TablesDirectory = EnsureDirectory(OutputRoot / "Tables")
    LogsDirectory = EnsureDirectory(OutputRoot / "Logs")

    BestIndividualDirectory = EnsureDirectory(BestDirectory / "IndividualPanels")
    WorstIndividualDirectory = EnsureDirectory(WorstDirectory / "IndividualPanels")

    return {
        "OutputRoot": OutputRoot,
        "BestDirectory": BestDirectory,
        "WorstDirectory": WorstDirectory,
        "BestIndividualDirectory": BestIndividualDirectory,
        "WorstIndividualDirectory": WorstIndividualDirectory,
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
    MissingColumns = [Column for Column in RequiredColumns if Column not in DataFrame.columns]

    if MissingColumns:
        raise ValueError(f"Faltan columnas en {CsvPath.name}: {MissingColumns}")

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
    if "SampleId" in Meta.columns:
        RenameMap["SampleId"] = "SampleId"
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
        raise ValueError(f"No se encontró columna SampleId en {CsvPath}")

    KeepColumns = [
        Column for Column in [
            "SampleId", "Country", "Sector", "Clear", "Location", "CaseStudy", "Split"
        ]
        if Column in Meta.columns
    ]

    Meta = Meta[KeepColumns].copy()
    Meta["SampleId"] = Meta["SampleId"].astype(str)
    Meta = Meta.drop_duplicates(subset=["SampleId"])

    return Meta


# ============================================================
# SELECCIÓN DE CASOS
# ============================================================

def SelectBestCases(MetricsTable, NumberOfCases=3):
    SelectedRows = []
    PriorityMetrics = ["Dice", "IoU", "ScoreMean"]

    for MetricName in PriorityMetrics:
        Ranked = MetricsTable.sort_values(MetricName, ascending=False)

        for _, Row in Ranked.iterrows():
            SampleId = str(Row["SampleId"])
            AlreadySelected = any(str(Previous["SampleId"]) == SampleId for Previous in SelectedRows)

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
            AlreadySelected = any(str(Previous["SampleId"]) == SampleId for Previous in SelectedRows)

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

    BestMask = Selection["CaseGroup"].eq("Best")
    WorstMask = Selection["CaseGroup"].eq("Worst")

    Selection.loc[BestMask, "CaseOrder"] = np.arange(1, 1 + BestMask.sum())
    Selection.loc[WorstMask, "CaseOrder"] = np.arange(1, 1 + WorstMask.sum())

    BestSelection = Selection[BestMask].copy().reset_index(drop=True)
    WorstSelection = Selection[WorstMask].copy().reset_index(drop=True)

    return Selection, BestSelection, WorstSelection


# ============================================================
# MODELOS E INFERENCIA
# ============================================================

def LoadYamlConfig(ConfigPath):
    ConfigPath = Path(ConfigPath)

    if not ConfigPath.exists():
        raise FileNotFoundError(f"No se encontró ConfigUsed.yaml: {ConfigPath}")

    with open(ConfigPath, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def ExtractStateDict(State):
    if isinstance(State, dict):
        for Key in [
            "ModelStateDict",
            "model_state_dict",
            "StateDict",
            "state_dict",
            "Model",
            "model",
        ]:
            if Key in State:
                return State[Key]

    return State


def CleanStateDictKeys(StateDict):
    if not isinstance(StateDict, dict):
        return StateDict

    Cleaned = {}

    for Key, Value in StateDict.items():
        NewKey = Key

        if NewKey.startswith("module."):
            NewKey = NewKey.replace("module.", "", 1)

        Cleaned[NewKey] = Value

    return Cleaned


def LoadTrainedModel(RunDirectory, ConfigName, Device):
    ConfigPath = ResolveConfigPath(
        RunDirectory=RunDirectory,
        ConfigName=ConfigName,
        ProjectRoot=DEFAULT_PROJECT_ROOT
    )
    CheckpointPath = ResolveBestCheckpointPath(RunDirectory, ConfigName)

    Config = LoadYamlConfig(ConfigPath)
    Model = BuildUnetFromConfig(Config)

    State = torch.load(CheckpointPath, map_location=Device)
    StateDict = ExtractStateDict(State)
    StateDict = CleanStateDictKeys(StateDict)

    Model.load_state_dict(StateDict)
    Model.to(Device)
    Model.eval()

    print(f"Modelo cargado: {ConfigName}")
    print(f"Config: {ConfigPath}")
    print(f"Checkpoint: {CheckpointPath}")

    return Model, Config


def LoadTacoDataset(DatasetPath):
    tacoreader.use("pandas")
    Dataset = tacoreader.load(str(DatasetPath))
    return Dataset


def GetProduct(Sample, ProductName):
    ProductNameLower = ProductName.lower()

    for Key in Sample.keys():
        if str(Key).lower() == ProductNameLower:
            return Sample[Key]

    raise KeyError(
        f"No se encontró producto {ProductName}. "
        f"Claves disponibles: {list(Sample.keys())}"
    )


def BuildInputTensorForConfig(Target, Reference, ConfigName):
    if ConfigName == "ConfigA":
        Tensor = BuildConfigATensor(Target=Target, Reference=Reference, Normalize=True)
    elif ConfigName == "ConfigB":
        Tensor = BuildConfigBTensor(Target=Target, Reference=Reference, Normalize=True)
    else:
        raise ValueError(f"ConfigName no reconocido: {ConfigName}")

    if isinstance(Tensor, tuple):
        Tensor = Tensor[0]

    Tensor = np.asarray(Tensor, dtype=np.float32)
    return Tensor


def ApplySigmoidIfNeeded(Output):
    Output = np.asarray(Output, dtype=np.float32)

    if np.nanmin(Output) < 0.0 or np.nanmax(Output) > 1.0:
        Output = 1.0 / (1.0 + np.exp(-Output))

    Output = np.clip(Output, 0.0, 1.0)
    return Output


@torch.no_grad()
def RunModelInference(Model, InputTensor, Device):
    Input = torch.from_numpy(InputTensor).float().unsqueeze(0).to(Device)

    Output = Model(Input)

    if isinstance(Output, tuple):
        Output = Output[0]

    Output = Output.detach().cpu().numpy()

    if Output.ndim == 4:
        Output = Output[0, 0]
    elif Output.ndim == 3:
        Output = Output[0]

    Output = ApplySigmoidIfNeeded(Output)
    return Output


def PrepareSampleInference(Dataset, SampleTableRaw, SampleId, ModelA, ModelB, Device, Threshold):
    Sample = ReadFullTacoSample(
        Dataset=Dataset,
        SampleTable=SampleTableRaw,
        SampleId=SampleId
    )

    Target = GetProduct(Sample, "target")
    Reference = GetProduct(Sample, "reference")
    Plume = GetProduct(Sample, "plume")
    Ch4 = GetProduct(Sample, "ch4")

    Plume = SqueezeTo2D(Plume)
    Ch4 = SqueezeTo2D(Ch4)

    InputA = BuildInputTensorForConfig(Target, Reference, "ConfigA")
    InputB = BuildInputTensorForConfig(Target, Reference, "ConfigB")

    ProbA = RunModelInference(ModelA, InputA, Device)
    ProbB = RunModelInference(ModelB, InputB, Device)

    ProbA = SqueezeTo2D(ProbA)
    ProbB = SqueezeTo2D(ProbB)

    MaskA = (ProbA >= Threshold).astype(np.uint8)
    MaskB = (ProbB >= Threshold).astype(np.uint8)
    GroundTruth = (Plume > 0).astype(np.uint8)

    return {
        "Ch4": Ch4,
        "GroundTruth": GroundTruth,
        "ProbA": ProbA,
        "ProbB": ProbB,
        "MaskA": MaskA,
        "MaskB": MaskB,
    }


# ============================================================
# ESTILO Y RENDER
# ============================================================

def ConfigureMatplotlibStyle(ProjectRoot):
    FontDirectory = Path(ProjectRoot) / "Assets" / "Fonts"

    MontserratPath = FontDirectory / "Montserrat.ttf"
    ComfortaaPath = FontDirectory / "Comfortaa.ttf"

    if MontserratPath.exists():
        font_manager.fontManager.addfont(str(MontserratPath))
        FontName = "Montserrat"
    elif ComfortaaPath.exists():
        font_manager.fontManager.addfont(str(ComfortaaPath))
        FontName = "Comfortaa"
    else:
        FontName = "DejaVu Sans"

    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = [FontName, "DejaVu Sans"]
    mpl.rcParams["axes.titlesize"] = 9
    mpl.rcParams["axes.labelsize"] = 8
    mpl.rcParams["xtick.labelsize"] = 7
    mpl.rcParams["ytick.labelsize"] = 7

    return FontName


def AddContours(Axis, GroundTruth, PredictionMask=None, PredictionColor="#FF1E1E"):
    Axis.contour(
        GroundTruth,
        levels=[0.5],
        colors=["white"],
        linewidths=1.8
    )

    if PredictionMask is not None:
        Axis.contour(
            PredictionMask,
            levels=[0.5],
            colors=[PredictionColor],
            linewidths=1.8
        )


def RenderCh4Panel(Axis, Ch4, GroundTruth, Country, Sector, Clear, FontName):
    Ch4Display, VMin, VMax = NormalizeForDisplay(Ch4)

    Axis.imshow(
        Ch4Display,
        cmap="viridis",
        vmin=VMin,
        vmax=VMax
    )

    AddContours(
        Axis=Axis,
        GroundTruth=GroundTruth,
        PredictionMask=None
    )

    Axis.set_axis_off()

    Axis.set_title(
        "CH4 + GT",
        fontsize=10.5,
        fontweight="bold",
        color="#0A2F6E",
        fontname=FontName,
        pad=14
    )

    SubtitleText = f"{Country} - {Sector} - {Clear}"

    Axis.text(
        0.5,
        1.01,
        SubtitleText,
        transform=Axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.7,
        color="#4A6080",
        fontname=FontName,
        clip_on=False
    )


def RenderProbabilityPanel(Axis, ProbabilityMap, GroundTruth, PredictionMask, MetricsText, ConfigName, PredictionColor, FontName):
    Image = Axis.imshow(
        ProbabilityMap,
        cmap="magma",
        vmin=0,
        vmax=1
    )

    AddContours(
        Axis=Axis,
        GroundTruth=GroundTruth,
        PredictionMask=PredictionMask,
        PredictionColor=PredictionColor
    )

    Axis.set_axis_off()

    Axis.set_title(
        f"{ConfigName}\n{MetricsText}",
        fontsize=7.7,
        fontweight="bold",
        color="#0A2F6E",
        fontname=FontName,
        pad=5
    )

    return Image


def SaveIndividualPanels(CasePrefix, CaseDirectory, Inference, Row, FontName):
    CaseDirectory = EnsureDirectory(CaseDirectory)

    Country = SafeString(Row.get("Country", "NA"))
    Sector = SafeString(Row.get("Sector", "NA"))
    Clear = FormatClear(Row.get("Clear", "NA"))

    MetricsA = (
        f"IoU={Row['IoUConfigA']:.3f} | "
        f"Prec.={Row['PrecisionConfigA']:.3f} | "
        f"Rec.={Row['RecallConfigA']:.3f}"
    )

    MetricsB = (
        f"IoU={Row['IoUConfigB']:.3f} | "
        f"Prec.={Row['PrecisionConfigB']:.3f} | "
        f"Rec.={Row['RecallConfigB']:.3f}"
    )

    Panels = [
        ("Ch4Gt", "CH4 + GT"),
        ("ConfigAProb", "ConfigA"),
        ("ConfigBProb", "ConfigB"),
    ]

    for PanelCode, PanelTitle in Panels:
        Figure, Axis = plt.subplots(figsize=(3.0, 3.0))

        if PanelCode == "Ch4Gt":
            RenderCh4Panel(
                Axis=Axis,
                Ch4=Inference["Ch4"],
                GroundTruth=Inference["GroundTruth"],
                Country=Country,
                Sector=Sector,
                Clear=Clear,
                FontName=FontName
            )

        elif PanelCode == "ConfigAProb":
            RenderProbabilityPanel(
                Axis=Axis,
                ProbabilityMap=Inference["ProbA"],
                GroundTruth=Inference["GroundTruth"],
                PredictionMask=Inference["MaskA"],
                MetricsText=MetricsA,
                ConfigName="ConfigA",
                PredictionColor="#00D7FF",
                FontName=FontName
            )

        elif PanelCode == "ConfigBProb":
            RenderProbabilityPanel(
                Axis=Axis,
                ProbabilityMap=Inference["ProbB"],
                GroundTruth=Inference["GroundTruth"],
                PredictionMask=Inference["MaskB"],
                MetricsText=MetricsB,
                ConfigName="ConfigB",
                PredictionColor="#FF1E1E",
                FontName=FontName
            )

        PngPath = CaseDirectory / f"{CasePrefix}{PanelCode}.png"
        PdfPath = CaseDirectory / f"{CasePrefix}{PanelCode}.pdf"

        Figure.savefig(PngPath, dpi=300, bbox_inches="tight", facecolor="white")
        Figure.savefig(PdfPath, bbox_inches="tight", facecolor="white")
        plt.close(Figure)

        print(f"Guardado: {PngPath}")


def BuildCleanMosaic(
    CaseTable,
    Dataset,
    SampleTableRaw,
    ModelA,
    ModelB,
    Device,
    Threshold,
    OutputDirectory,
    IndividualDirectory,
    OutputName,
    Title,
    FontName
):
    import matplotlib.gridspec as gridspec

    OutputDirectory = EnsureDirectory(OutputDirectory)
    IndividualDirectory = EnsureDirectory(IndividualDirectory)

    NumberOfCases = len(CaseTable)

    Figure = plt.figure(figsize=(10.2, 2.8 * NumberOfCases))
    Grid = gridspec.GridSpec(
        nrows=NumberOfCases,
        ncols=4,
        width_ratios=[1.0, 1.0, 1.0, 0.05],
        wspace=0.10,
        hspace=0.25
    )

    LastProbabilityImage = None
    ColorbarAxis = Figure.add_subplot(Grid[:, 3])

    for RowIndex, (_, Row) in enumerate(CaseTable.iterrows()):
        SampleId = str(Row["SampleId"])

        Inference = PrepareSampleInference(
            Dataset=Dataset,
            SampleTableRaw=SampleTableRaw,
            SampleId=SampleId,
            ModelA=ModelA,
            ModelB=ModelB,
            Device=Device,
            Threshold=Threshold
        )

        CasePrefix = f"{Row['CaseGroup']}Case{int(Row['CaseOrder']):02d}"

        SaveIndividualPanels(
            CasePrefix=CasePrefix,
            CaseDirectory=IndividualDirectory,
            Inference=Inference,
            Row=Row,
            FontName=FontName
        )

        AxisCh4 = Figure.add_subplot(Grid[RowIndex, 0])
        AxisA = Figure.add_subplot(Grid[RowIndex, 1])
        AxisB = Figure.add_subplot(Grid[RowIndex, 2])

        Country = SafeString(Row.get("Country", "NA"))
        Sector = SafeString(Row.get("Sector", "NA"))
        Clear = FormatClear(Row.get("Clear", "NA"))

        RenderCh4Panel(
            Axis=AxisCh4,
            Ch4=Inference["Ch4"],
            GroundTruth=Inference["GroundTruth"],
            Country=Country,
            Sector=Sector,
            Clear=Clear,
            FontName=FontName
        )

        MetricsA = (
            f"IoU={Row['IoUConfigA']:.3f} | "
            f"Prec.={Row['PrecisionConfigA']:.3f} | "
            f"Rec.={Row['RecallConfigA']:.3f}"
        )

        MetricsB = (
            f"IoU={Row['IoUConfigB']:.3f} | "
            f"Prec.={Row['PrecisionConfigB']:.3f} | "
            f"Rec.={Row['RecallConfigB']:.3f}"
        )

        LastProbabilityImage = RenderProbabilityPanel(
            Axis=AxisA,
            ProbabilityMap=Inference["ProbA"],
            GroundTruth=Inference["GroundTruth"],
            PredictionMask=Inference["MaskA"],
            MetricsText=MetricsA,
            ConfigName="ConfigA",
            PredictionColor="#00D7FF",
            FontName=FontName
        )

        LastProbabilityImage = RenderProbabilityPanel(
            Axis=AxisB,
            ProbabilityMap=Inference["ProbB"],
            GroundTruth=Inference["GroundTruth"],
            PredictionMask=Inference["MaskB"],
            MetricsText=MetricsB,
            ConfigName="ConfigB",
            PredictionColor="#FF1E1E",
            FontName=FontName
        )

        AxisCh4.text(
            -0.10,
            0.5,
            f"Caso {RowIndex + 1}",
            transform=AxisCh4.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#1B2B4B",
            fontname=FontName,
            fontweight="bold"
        )

    ColorBar = Figure.colorbar(
        LastProbabilityImage,
        cax=ColorbarAxis
    )

    ColorBar.set_label(
        "Probabilidad predicha",
        fontsize=8.5,
        color="#1B2B4B",
        fontname=FontName
    )
    ColorBar.ax.tick_params(labelsize=7.5)

    Figure.suptitle(
        Title,
        fontsize=13.0,
        fontweight="bold",
        color="#0A2F6E",
        fontname=FontName,
        y=0.985
    )

    Figure.text(
        0.5,
        0.015,
        "GT plume = blanco   |   Pred ConfigA = cian   |   Pred ConfigB = rojo",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#4A6080",
        fontname=FontName
    )

    Figure.subplots_adjust(
        left=0.07,
        right=0.96,
        top=0.92,
        bottom=0.10
    )

    PngPath = OutputDirectory / f"{OutputName}.png"
    PdfPath = OutputDirectory / f"{OutputName}.pdf"

    Figure.savefig(PngPath, dpi=300, bbox_inches="tight", facecolor="white")
    Figure.savefig(PdfPath, bbox_inches="tight", facecolor="white")
    plt.close(Figure)

    print(f"Guardado: {PngPath}")
    print(f"Guardado: {PdfPath}")


# ============================================================
# EXPORTACIÓN DE TABLAS Y RESUMEN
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
    SampleTableRaw = pd.read_csv(MetadataTablePath)

    PrintSection("Resumen tablas cargadas")
    print(f"ConfigA: {ConfigATable.shape}")
    print(f"ConfigB: {ConfigBTable.shape}")
    print(f"Metadata: {MetadataTable.shape}")
    print(f"SampleTableRaw: {SampleTableRaw.shape}")

    SelectionTable, BestTable, WorstTable = BuildCaseSelectionTable(
        ConfigATable=ConfigATable,
        ConfigBTable=ConfigBTable,
        MetadataTable=MetadataTable,
        NumberOfCases=NumberOfCases,
    )

    PrintSection("Casos seleccionados")
    ColumnsToPrint = [
        "SampleId",
        "CaseGroup",
        "DiceConfigA",
        "DiceConfigB",
        "IoUConfigA",
        "IoUConfigB",
        "Country",
        "Location",
        "Split",
    ]
    ExistingColumnsToPrint = [Column for Column in ColumnsToPrint if Column in SelectionTable.columns]
    print(SelectionTable[ExistingColumnsToPrint])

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

    PrintSection("Carga de dataset y modelos")

    Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {Device}")

    FontName = ConfigureMatplotlibStyle(ProjectRoot)

    Dataset = LoadTacoDataset(DatasetPath)

    ModelA, _ = LoadTrainedModel(
        RunDirectory=RunDirectoryConfigA,
        ConfigName="ConfigA",
        Device=Device
    )

    ModelB, _ = LoadTrainedModel(
        RunDirectory=RunDirectoryConfigB,
        ConfigName="ConfigB",
        Device=Device
    )

    PrintSection("Generación de mosaicos cualitativos limpios")

    BuildCleanMosaic(
        CaseTable=BestTable,
        Dataset=Dataset,
        SampleTableRaw=SampleTableRaw,
        ModelA=ModelA,
        ModelB=ModelB,
        Device=Device,
        Threshold=Threshold,
        OutputDirectory=OutputDirectories["BestDirectory"],
        IndividualDirectory=OutputDirectories["BestIndividualDirectory"],
        OutputName="FigureQualitativeBestCasesMosaic",
        Title="Comparación cualitativa A vs B en casos de mejor desempeño",
        FontName=FontName
    )

    BuildCleanMosaic(
        CaseTable=WorstTable,
        Dataset=Dataset,
        SampleTableRaw=SampleTableRaw,
        ModelA=ModelA,
        ModelB=ModelB,
        Device=Device,
        Threshold=Threshold,
        OutputDirectory=OutputDirectories["WorstDirectory"],
        IndividualDirectory=OutputDirectories["WorstIndividualDirectory"],
        OutputName="FigureQualitativeWorstCasesMosaic",
        Title="Comparación cualitativa A vs B en casos de peor desempeño",
        FontName=FontName
    )

    PrintSection("Step10 finalizado")
    print("Paneles cualitativos generados correctamente.")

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
        description="Construye paneles cualitativos limpios para artículo y póster."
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
        help="Threshold de binarización."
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