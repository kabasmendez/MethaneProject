import json
from pathlib import Path

import pandas as pd


def LoadJson(PathLike):
    PathLike = Path(PathLike)
    with open(PathLike, "r", encoding="utf-8") as File:
        return json.load(File)


def SaveJson(Data, PathLike):
    PathLike = Path(PathLike)
    PathLike.parent.mkdir(parents=True, exist_ok=True)

    with open(PathLike, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=4, ensure_ascii=False)


def LoadTrainingHistory(RunDirectory, FeatureConfig):
    PathCsv = Path(RunDirectory) / "Metrics" / f"TrainingHistory{FeatureConfig}.csv"

    if not PathCsv.exists():
        raise FileNotFoundError(f"No existe historial de entrenamiento: {PathCsv}")

    Table = pd.read_csv(PathCsv)
    return Table


def LoadTestSummary(RunDirectory, FeatureConfig):
    PathJson = Path(RunDirectory) / "Metrics" / f"TestSummary{FeatureConfig}.json"

    if not PathJson.exists():
        raise FileNotFoundError(f"No existe resumen test: {PathJson}")

    Data = LoadJson(PathJson)
    return Data


def LoadTestSampleMetrics(RunDirectory, FeatureConfig):
    PathCsv = Path(RunDirectory) / "Metrics" / f"TestSampleMetrics{FeatureConfig}.csv"

    if not PathCsv.exists():
        raise FileNotFoundError(f"No existen métricas por muestra: {PathCsv}")

    Table = pd.read_csv(PathCsv)
    return Table


def SummarizeTraining(TrainingHistory):
    BestByValDice = TrainingHistory.sort_values(
        "ValDice",
        ascending=False,
    ).iloc[0]

    BestByValIoU = TrainingHistory.sort_values(
        "ValIoU",
        ascending=False,
    ).iloc[0]

    LastEpoch = TrainingHistory.sort_values(
        "Epoch",
        ascending=True,
    ).iloc[-1]

    Summary = {
        "Epochs": int(TrainingHistory["Epoch"].max()),
        "BestValDiceEpoch": int(BestByValDice["Epoch"]),
        "BestValDice": float(BestByValDice["ValDice"]),
        "BestValIoUAtBestDice": float(BestByValDice["ValIoU"]),
        "BestValLossAtBestDice": float(BestByValDice["ValLoss"]),
        "BestValIoUEpoch": int(BestByValIoU["Epoch"]),
        "BestValIoU": float(BestByValIoU["ValIoU"]),
        "LastTrainLoss": float(LastEpoch["TrainLoss"]),
        "LastTrainDice": float(LastEpoch["TrainDice"]),
        "LastTrainIoU": float(LastEpoch["TrainIoU"]),
        "LastValLoss": float(LastEpoch["ValLoss"]),
        "LastValDice": float(LastEpoch["ValDice"]),
        "LastValIoU": float(LastEpoch["ValIoU"]),
    }

    return Summary


def SummarizeTest(TestSummaryJson):
    Summary = TestSummaryJson["Summary"]

    Keys = [
        "Samples",
        "Threshold",
        "MeanIoU",
        "MedianIoU",
        "MeanDice",
        "MedianDice",
        "MeanPrecision",
        "MeanRecall",
        "GlobalIoU",
        "GlobalDice",
        "GlobalPrecision",
        "GlobalRecall",
    ]

    Output = {}

    for Key in Keys:
        if Key in Summary:
            Value = Summary[Key]

            if isinstance(Value, int):
                Output[Key] = int(Value)
            else:
                Output[Key] = float(Value)

    return Output


def BuildExperimentRow(
    FeatureConfig,
    RunDirectory,
    TrainingSummary,
    TestSummary,
):
    Row = {
        "FeatureConfig": FeatureConfig,
        "RunDirectory": str(RunDirectory),
    }

    for Key, Value in TrainingSummary.items():
        Row[f"TrainVal_{Key}"] = Value

    for Key, Value in TestSummary.items():
        Row[f"Test_{Key}"] = Value

    return Row


def ComputeImprovement(Table, BaselineConfig="ConfigA", CandidateConfig="ConfigB"):
    Baseline = Table.loc[Table["FeatureConfig"] == BaselineConfig].iloc[0]
    Candidate = Table.loc[Table["FeatureConfig"] == CandidateConfig].iloc[0]

    Metrics = [
        "Test_MeanDice",
        "Test_MeanIoU",
        "Test_GlobalDice",
        "Test_GlobalIoU",
        "Test_MeanPrecision",
        "Test_MeanRecall",
    ]

    Rows = []

    for Metric in Metrics:
        BaseValue = float(Baseline[Metric])
        CandidateValue = float(Candidate[Metric])
        Delta = CandidateValue - BaseValue

        if abs(BaseValue) > 1e-12:
            Relative = 100.0 * Delta / BaseValue
        else:
            Relative = None

        Rows.append(
            {
                "Metric": Metric,
                "BaselineConfig": BaselineConfig,
                "CandidateConfig": CandidateConfig,
                "BaselineValue": BaseValue,
                "CandidateValue": CandidateValue,
                "AbsoluteDelta": Delta,
                "RelativeDeltaPercent": Relative,
            }
        )

    return pd.DataFrame(Rows)


def WriteMarkdownReport(
    OutputPath,
    ComparisonTable,
    ImprovementTable,
):
    OutputPath = Path(OutputPath)
    OutputPath.parent.mkdir(parents=True, exist_ok=True)

    Lines = []

    Lines.append("# Comparación de experimentos Config A vs Config B")
    Lines.append("")
    Lines.append("## Resumen por configuración")
    Lines.append("")
    Lines.append(ComparisonTable.to_markdown(index=False))
    Lines.append("")
    Lines.append("## Mejora relativa de Config B frente a Config A")
    Lines.append("")
    Lines.append(ImprovementTable.to_markdown(index=False))
    Lines.append("")
    Lines.append("## Lectura rápida")
    Lines.append("")

    BestMeanDice = ComparisonTable.sort_values(
        "Test_MeanDice",
        ascending=False,
    ).iloc[0]

    BestGlobalDice = ComparisonTable.sort_values(
        "Test_GlobalDice",
        ascending=False,
    ).iloc[0]

    Lines.append(
        f"- Mejor MeanDice test: **{BestMeanDice['FeatureConfig']}** "
        f"({BestMeanDice['Test_MeanDice']:.4f})."
    )
    Lines.append(
        f"- Mejor GlobalDice test: **{BestGlobalDice['FeatureConfig']}** "
        f"({BestGlobalDice['Test_GlobalDice']:.4f})."
    )

    DiceDelta = ImprovementTable.loc[
        ImprovementTable["Metric"] == "Test_MeanDice",
        "AbsoluteDelta",
    ].iloc[0]

    IoUDelta = ImprovementTable.loc[
        ImprovementTable["Metric"] == "Test_MeanIoU",
        "AbsoluteDelta",
    ].iloc[0]

    Lines.append(
        f"- Diferencia absoluta en MeanDice: **{DiceDelta:.4f}**."
    )
    Lines.append(
        f"- Diferencia absoluta en MeanIoU: **{IoUDelta:.4f}**."
    )

    OutputPath.write_text(
        "\n".join(Lines),
        encoding="utf-8",
    )