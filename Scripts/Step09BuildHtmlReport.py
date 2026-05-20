import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.HtmlReportUtils import (  # noqa
    SafeReadCsv,
    SafeReadJson,
    SafeReadYaml,
    DataFrameToHtmlTable,
    BuildHtmlDocument,
    BuildMetricCards,
    BuildExecutiveInterpretation,
    BuildCompactTestTable,
    BuildModelParameterTable,
    BuildInfoCard,
    BuildMetadataMap,
    CopyTrainingAssetsToReport,
    CopyPredictionAssetsToReport,
    RenderTrainingComparisonSection,
    RenderPredictionPairsSection,
    ExtractMainMetrics,
    Escape,
)


def LoadRunData(RunDirectory, FeatureConfig):
    RunDirectory = Path(RunDirectory)

    Data = {
        "RunDirectory": RunDirectory,
        "FeatureConfig": FeatureConfig,
        "ConfigUsed": SafeReadYaml(RunDirectory / "ConfigUsed.yaml"),
        "AuditDataset": SafeReadJson(RunDirectory / "AuditDataset.json"),
        "AuditFeatures": SafeReadJson(RunDirectory / "AuditFeatures.json"),
        "AuditTraining": SafeReadJson(RunDirectory / f"AuditTraining{FeatureConfig}.json"),
        "AuditDataloaders": SafeReadJson(RunDirectory / f"AuditDataLoaders{FeatureConfig}.json"),
        "FilterReport": SafeReadCsv(RunDirectory / "Tables" / "FilterReport.csv"),
        "SplitSummary": SafeReadCsv(RunDirectory / "Tables" / "SplitSummary.csv"),
        "DataloaderCheck": SafeReadCsv(RunDirectory / "Tables" / f"DataloaderCheck{FeatureConfig}.csv"),
        "TrainingHistory": SafeReadCsv(RunDirectory / "Metrics" / f"TrainingHistory{FeatureConfig}.csv"),
        "TrainingCurveSummary": SafeReadCsv(RunDirectory / "Tables" / f"TrainingCurveSummary{FeatureConfig}.csv"),
        "TestSummary": SafeReadJson(RunDirectory / "Metrics" / f"TestSummary{FeatureConfig}.json"),
        "TestSampleMetrics": SafeReadCsv(RunDirectory / "Metrics" / f"TestSampleMetrics{FeatureConfig}.csv"),
        "VisualizedPredictions": SafeReadCsv(RunDirectory / "Tables" / f"VisualizedPredictions{FeatureConfig}.csv"),
    }

    Data["TestMetrics"] = ExtractMainMetrics(Data["TestSummary"])
    Data["PredictionMetadata"] = BuildMetadataMap(Data["VisualizedPredictions"])

    return Data


def LoadComparisonData(ComparisonDirectory, ComparisonName):
    ComparisonDirectory = Path(ComparisonDirectory)

    return {
        "ComparisonTable": SafeReadCsv(ComparisonDirectory / f"{ComparisonName}.csv"),
        "ImprovementTable": SafeReadCsv(ComparisonDirectory / f"{ComparisonName}_Improvement.csv"),
        "ComparisonJson": SafeReadJson(ComparisonDirectory / f"{ComparisonName}.json"),
    }


def BuildHeroSection(RunA, RunB, ComparisonName):
    Generated = datetime.now().isoformat(timespec="seconds")

    return f"""
    <section class="hero">
        <h1>Dashboard comparativo de segmentación de plumas de metano</h1>
        <p>
            Este reporte presenta la comparación experimental entre ConfigA y ConfigB para la segmentación automática de plumas de metano en imágenes Sentinel-2. 
            La evaluación integra parámetros de entrenamiento, métricas de test, curvas de aprendizaje y evidencia visual de predicciones.
        </p>
        <div class="hero-meta">
            <div class="hero-pill">Comparación: {Escape(ComparisonName)}</div>
            <div class="hero-pill">Run A: {Escape(Path(RunA).name)}</div>
            <div class="hero-pill">Run B: {Escape(Path(RunB).name)}</div>
            <div class="hero-pill">Generado: {Escape(Generated)}</div>
        </div>
    </section>
    """


def BuildModelParametersSection(ComparisonData):
    ComparisonTable = ComparisonData["ComparisonTable"]
    ParameterTable = BuildModelParameterTable(ComparisonTable)

    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Parámetros y mejores épocas del modelo</h2>")
    Html.append(
        "<p class='section-intro'>"
        "Esta sección resume los parámetros y resultados clave de entrenamiento para cada configuración. "
        "Se priorizan las épocas entrenadas, la mejor época de validación y los valores principales de validación y test que permiten ubicar rápidamente el comportamiento de cada experimento."
        "</p>"
    )

    Html.append(DataFrameToHtmlTable(ParameterTable, Compact=True))
    Html.append("</section>")

    return "\n".join(Html)


def BuildComparisonTablesSection(ComparisonData):
    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Comparación formal</h2>")
    Html.append(
        "<p class='section-intro'>"
        "La comparación formal consolida los resultados de ConfigA y ConfigB en una tabla única. "
        "Esta tabla es la referencia principal para identificar la ganancia numérica entre ambas configuraciones."
        "</p>"
    )

    Html.append(DataFrameToHtmlTable(ComparisonData["ComparisonTable"], Compact=True))

    Html.append("<h3>Mejora relativa de ConfigB frente a ConfigA</h3>")
    Html.append(DataFrameToHtmlTable(ComparisonData["ImprovementTable"], Compact=True))

    Html.append("</section>")

    return "\n".join(Html)


def BuildExecutiveSummarySection(DataA, DataB):
    MetricsA = DataA["TestMetrics"]
    MetricsB = DataB["TestMetrics"]

    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Resumen ejecutivo</h2>")
    Html.append(
        "<p class='section-intro'>"
        "Las tarjetas resumen las métricas principales de test. "
        "Cada tarjeta muestra el valor de ConfigA, el valor de ConfigB y la diferencia entre ambas configuraciones."
        "</p>"
    )

    Html.append(BuildMetricCards(MetricsA, MetricsB))
    Html.append("<div class='section-intro' style='margin-top:20px;'>")
    Html.append(BuildExecutiveInterpretation(MetricsA, MetricsB))
    Html.append("</div>")
    Html.append("</section>")

    return "\n".join(Html)


def BuildExperimentContextSection():
    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Contexto experimental</h2>")
    Html.append(
        "<p class='section-intro'>"
        "El experimento compara dos espacios de entrada espectral bajo el mismo flujo de datos, la misma arquitectura U-Net y el mismo conjunto de prueba. "
        "La diferencia metodológica está en la cantidad y tipo de canales entregados al modelo."
        "</p>"
    )

    Html.append("<div class='info-grid'>")
    Html.append(
        BuildInfoCard(
            "ConfigA · 7 canales",
            "Configuración base con bandas e índices espectrales derivados de la imagen target y su relación con la referencia. Funciona como línea base para medir el aporte de características adicionales.",
        )
    )
    Html.append(
        BuildInfoCard(
            "ConfigB · 9 canales",
            "Configuración extendida que añade dos realces diferenciales sobre ConfigA. Su objetivo es evaluar si las relaciones target-reference enriquecidas mejoran la delimitación espacial de la pluma.",
        )
    )
    Html.append("</div>")
    Html.append("</section>")

    return "\n".join(Html)


def BuildDataAndSplitSection(DataA):
    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Datos, filtros y particiones</h2>")
    Html.append(
        "<p class='section-intro'>"
        "El dataset fue indexado a nivel de muestra usando la tabla principal de TACO. "
        "Los filtros seleccionan muestras del sector Oil and Gas con buena calidad de observación, presencia de pluma y productos requeridos. "
        "Las particiones train, validation y test se conservan como archivos CSV para garantizar reproducibilidad."
        "</p>"
    )

    Html.append("<h3>Reporte de filtros</h3>")
    Html.append(DataFrameToHtmlTable(DataA["FilterReport"], Compact=True))

    Html.append("<h3>Resumen de particiones</h3>")
    Html.append(DataFrameToHtmlTable(DataA["SplitSummary"], Compact=True))

    Html.append("</section>")

    return "\n".join(Html)


def BuildTestMetricsSection(DataA, DataB):
    MetricsA = DataA["TestMetrics"]
    MetricsB = DataB["TestMetrics"]
    CompactTestTable = BuildCompactTestTable(MetricsA, MetricsB)

    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Evaluación formal en test</h2>")
    Html.append(
        "<p class='section-intro'>"
        "La evaluación en test utiliza el mejor checkpoint de cada configuración. "
        "La tabla compacta resume el desempeño por métrica e incluye la diferencia absoluta y relativa de ConfigB frente a ConfigA."
        "</p>"
    )

    Html.append(DataFrameToHtmlTable(CompactTestTable, Compact=True))
    Html.append("</section>")

    return "\n".join(Html)


def BuildFooterSection():
    return """
    <footer class="footer">
        Dashboard generado automáticamente por MethaneProject. Los archivos de métricas, figuras y reportes se conservan dentro de la carpeta específica de comparación para garantizar trazabilidad y evitar sobrescritura entre experimentos.
    </footer>
    """


def Main():
    Parser = argparse.ArgumentParser()

    Parser.add_argument("--run-a", required=True)
    Parser.add_argument("--run-b", required=True)
    Parser.add_argument("--comparison-dir", required=True)
    Parser.add_argument("--comparison-name", required=True)
    Parser.add_argument("--output", required=True)
    Parser.add_argument("--max-prediction-pairs", type=int, default=8)

    Args = Parser.parse_args()

    RunA = Path(Args.run_a)
    RunB = Path(Args.run_b)
    ComparisonDirectory = Path(Args.comparison_dir)
    OutputPath = Path(Args.output)

    OutputPath.parent.mkdir(parents=True, exist_ok=True)
    ComparisonDirectory.mkdir(parents=True, exist_ok=True)

    ReportDirectory = OutputPath.parent

    DataA = LoadRunData(RunA, "ConfigA")
    DataB = LoadRunData(RunB, "ConfigB")
    ComparisonData = LoadComparisonData(ComparisonDirectory, Args.comparison_name)

    TrainingAssetsA = CopyTrainingAssetsToReport(
        RunDirectory=RunA,
        FeatureConfig="ConfigA",
        ReportDirectory=ReportDirectory,
    )

    TrainingAssetsB = CopyTrainingAssetsToReport(
        RunDirectory=RunB,
        FeatureConfig="ConfigB",
        ReportDirectory=ReportDirectory,
    )

    PredictionAssetsA = CopyPredictionAssetsToReport(
        RunDirectory=RunA,
        FeatureConfig="ConfigA",
        ReportDirectory=ReportDirectory,
    )

    PredictionAssetsB = CopyPredictionAssetsToReport(
        RunDirectory=RunB,
        FeatureConfig="ConfigB",
        ReportDirectory=ReportDirectory,
    )

    Body = []

    Body.append(
        BuildHeroSection(
            RunA=RunA,
            RunB=RunB,
            ComparisonName=Args.comparison_name,
        )
    )

    Body.append(BuildModelParametersSection(ComparisonData))
    Body.append(BuildComparisonTablesSection(ComparisonData))
    Body.append(BuildExecutiveSummarySection(DataA, DataB))
    Body.append(BuildExperimentContextSection())
    Body.append(BuildDataAndSplitSection(DataA))
    Body.append(BuildTestMetricsSection(DataA, DataB))

    Body.append(
        RenderTrainingComparisonSection(
            TrainingAssetsA=TrainingAssetsA,
            TrainingAssetsB=TrainingAssetsB,
            ReportDirectory=ReportDirectory,
        )
    )

    Body.append(
        RenderPredictionPairsSection(
            PredictionAssetsA=PredictionAssetsA,
            PredictionAssetsB=PredictionAssetsB,
            ReportDirectory=ReportDirectory,
            MetadataA=DataA["PredictionMetadata"],
            MetadataB=DataB["PredictionMetadata"],
            MaxPairs=Args.max_prediction_pairs,
        )
    )

    Body.append(BuildFooterSection())

    Html = BuildHtmlDocument(
        Title=f"Dashboard {Args.comparison_name}",
        Body="\n".join(Body),
    )

    OutputPath.write_text(Html, encoding="utf-8")

    print("[OK] Dashboard HTML generado")
    print(f"[OK] Archivo: {OutputPath}")
    print(f"[OK] Assets copiados en: {ReportDirectory / 'assets'}")
    print(f"[OK] Training assets ConfigA: {len(TrainingAssetsA)}")
    print(f"[OK] Training assets ConfigB: {len(TrainingAssetsB)}")
    print(f"[OK] Prediction assets ConfigA: {len(PredictionAssetsA)}")
    print(f"[OK] Prediction assets ConfigB: {len(PredictionAssetsB)}")


if __name__ == "__main__":
    Main()