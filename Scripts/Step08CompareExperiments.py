import argparse
import sys
from pathlib import Path

import pandas as pd

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.ComparisonUtils import (  # noqa
    LoadTrainingHistory,
    LoadTestSummary,
    SummarizeTraining,
    SummarizeTest,
    BuildExperimentRow,
    ComputeImprovement,
    SaveJson,
    WriteMarkdownReport,
)


def Main():
    Parser = argparse.ArgumentParser()

    Parser.add_argument("--run-a", required=True)
    Parser.add_argument("--run-b", required=True)
    Parser.add_argument("--output-dir", default="Outputs/Reports")
    Parser.add_argument("--name", default="ExperimentComparison")

    Args = Parser.parse_args()

    RunA = Path(Args.run_a)
    RunB = Path(Args.run_b)
    OutputDirectory = Path(Args.output_dir)
    OutputDirectory.mkdir(parents=True, exist_ok=True)

    Experiments = [
        {
            "FeatureConfig": "ConfigA",
            "RunDirectory": RunA,
        },
        {
            "FeatureConfig": "ConfigB",
            "RunDirectory": RunB,
        },
    ]

    Rows = []
    FullAudit = {
        "Experiments": {},
    }

    for Experiment in Experiments:
        FeatureConfig = Experiment["FeatureConfig"]
        RunDirectory = Experiment["RunDirectory"]

        TrainingHistory = LoadTrainingHistory(
            RunDirectory,
            FeatureConfig,
        )

        TestSummaryJson = LoadTestSummary(
            RunDirectory,
            FeatureConfig,
        )

        TrainingSummary = SummarizeTraining(TrainingHistory)
        TestSummary = SummarizeTest(TestSummaryJson)

        Row = BuildExperimentRow(
            FeatureConfig=FeatureConfig,
            RunDirectory=RunDirectory,
            TrainingSummary=TrainingSummary,
            TestSummary=TestSummary,
        )

        Rows.append(Row)

        FullAudit["Experiments"][FeatureConfig] = {
            "RunDirectory": str(RunDirectory),
            "TrainingSummary": TrainingSummary,
            "TestSummary": TestSummary,
        }

    ComparisonTable = pd.DataFrame(Rows)

    ImprovementTable = ComputeImprovement(
        ComparisonTable,
        BaselineConfig="ConfigA",
        CandidateConfig="ConfigB",
    )

    FullAudit["ImprovementConfigBvsConfigA"] = ImprovementTable.to_dict(
        orient="records"
    )

    ComparisonCsv = OutputDirectory / f"{Args.name}.csv"
    ImprovementCsv = OutputDirectory / f"{Args.name}_Improvement.csv"
    JsonPath = OutputDirectory / f"{Args.name}.json"
    MarkdownPath = OutputDirectory / f"{Args.name}.md"

    ComparisonTable.to_csv(ComparisonCsv, index=False)
    ImprovementTable.to_csv(ImprovementCsv, index=False)

    SaveJson(
        FullAudit,
        JsonPath,
    )

    WriteMarkdownReport(
        OutputPath=MarkdownPath,
        ComparisonTable=ComparisonTable,
        ImprovementTable=ImprovementTable,
    )

    print("[OK] Comparacion completada")
    print(f"[OK] Tabla comparativa: {ComparisonCsv}")
    print(f"[OK] Tabla mejora: {ImprovementCsv}")
    print(f"[OK] JSON auditoria: {JsonPath}")
    print(f"[OK] Markdown reporte: {MarkdownPath}")
    print("")
    print("Resumen:")
    print(ComparisonTable[[
        "FeatureConfig",
        "Test_MeanDice",
        "Test_MeanIoU",
        "Test_GlobalDice",
        "Test_GlobalIoU",
        "Test_MeanPrecision",
        "Test_MeanRecall",
    ]].to_string(index=False))
    print("")
    print("Mejora ConfigB vs ConfigA:")
    print(ImprovementTable.to_string(index=False))


if __name__ == "__main__":
    Main()
    