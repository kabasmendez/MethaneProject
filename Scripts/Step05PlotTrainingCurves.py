import argparse
import sys
from pathlib import Path

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TrainingPlots import GenerateTrainingPlots  # noqa


def InferFeatureConfig(RunDirectory):
    RunName = Path(RunDirectory).name

    if "ConfigA" in RunName:
        return "ConfigA"

    if "ConfigB" in RunName:
        return "ConfigB"

    raise ValueError(
        "No se pudo inferir FeatureConfig desde el nombre del run. "
        "Usa --feature-config ConfigA o --feature-config ConfigB."
    )


def Main():
    Parser = argparse.ArgumentParser()

    Parser.add_argument("--run", required=True)
    Parser.add_argument(
        "--feature-config",
        choices=["ConfigA", "ConfigB"],
        default=None,
    )

    Args = Parser.parse_args()

    RunDirectory = Path(Args.run)

    if Args.feature_config is None:
        FeatureConfig = InferFeatureConfig(RunDirectory)
    else:
        FeatureConfig = Args.feature_config

    print("[OK] Generando gráficas de entrenamiento")
    print(f"[OK] Run: {RunDirectory}")
    print(f"[OK] FeatureConfig: {FeatureConfig}")

    Output = GenerateTrainingPlots(
        RunDirectory=RunDirectory,
        FeatureConfig=FeatureConfig,
    )

    print("[OK] Gráficas generadas")
    print(f"[OK] Figuras: {Output['FiguresDirectory']}")
    print(f"[OK] Resumen: {Output['SummaryPath']}")


if __name__ == "__main__":
    Main()