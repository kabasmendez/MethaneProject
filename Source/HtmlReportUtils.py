import html
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml


# =========================================================
# READERS
# =========================================================

def ReadJson(PathLike):
    PathLike = Path(PathLike)
    with open(PathLike, "r", encoding="utf-8") as File:
        return json.load(File)


def ReadYaml(PathLike):
    PathLike = Path(PathLike)
    with open(PathLike, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def SafeReadCsv(PathLike):
    PathLike = Path(PathLike)
    if not PathLike.exists():
        return None
    return pd.read_csv(PathLike)


def SafeReadJson(PathLike):
    PathLike = Path(PathLike)
    if not PathLike.exists():
        return None
    return ReadJson(PathLike)


def SafeReadYaml(PathLike):
    PathLike = Path(PathLike)
    if not PathLike.exists():
        return None
    return ReadYaml(PathLike)


# =========================================================
# FORMATTERS
# =========================================================

def Escape(Value):
    return html.escape(str(Value))


def FormatNumber(Value, Digits=4):
    if Value is None:
        return "N/D"

    try:
        if pd.isna(Value):
            return "N/D"
    except Exception:
        pass

    try:
        return f"{float(Value):.{Digits}f}"
    except Exception:
        return Escape(Value)


def FormatPercent(Value, Digits=2):
    if Value is None:
        return "N/D"

    try:
        return f"{float(Value):.{Digits}f}%"
    except Exception:
        return Escape(Value)


def ComputeDelta(ValueA, ValueB):
    if ValueA is None or ValueB is None:
        return None, None

    try:
        A = float(ValueA)
        B = float(ValueB)
        Absolute = B - A
        Relative = 100.0 * Absolute / (abs(A) + 1e-12)
        return Absolute, Relative
    except Exception:
        return None, None


def DataFrameToHtmlTable(Table, MaxRows=None, FloatDigits=4, Compact=False):
    if Table is None:
        return "<p class='muted'>No disponible.</p>"

    if len(Table) == 0:
        return "<p class='muted'>Tabla vacía.</p>"

    WorkTable = Table.copy()

    if MaxRows is not None:
        WorkTable = WorkTable.head(MaxRows).copy()

    ClassName = "compact-table" if Compact else ""

    Html = []
    Html.append("<div class='table-wrap'>")
    Html.append(f"<table class='{ClassName}'>")
    Html.append("<thead><tr>")

    for Column in WorkTable.columns:
        Html.append(f"<th>{Escape(Column)}</th>")

    Html.append("</tr></thead>")
    Html.append("<tbody>")

    for _, Row in WorkTable.iterrows():
        Html.append("<tr>")

        for Column in WorkTable.columns:
            Value = Row[Column]

            if isinstance(Value, float):
                Text = FormatNumber(Value, FloatDigits)
            else:
                Text = Escape(Value)

            Html.append(f"<td>{Text}</td>")

        Html.append("</tr>")

    Html.append("</tbody>")
    Html.append("</table>")
    Html.append("</div>")

    return "\n".join(Html)


# =========================================================
# FILE HELPERS
# =========================================================

def EnsureDirectory(PathLike):
    PathLike = Path(PathLike)
    PathLike.mkdir(parents=True, exist_ok=True)
    return PathLike


def CopyFileToAsset(SourcePath, DestinationDirectory):
    SourcePath = Path(SourcePath)
    DestinationDirectory = EnsureDirectory(DestinationDirectory)

    TargetPath = DestinationDirectory / SourcePath.name
    shutil.copy2(SourcePath, TargetPath)

    return TargetPath


def RelativePathFromReport(FilePath, ReportDirectory):
    FilePath = Path(FilePath)
    ReportDirectory = Path(ReportDirectory)

    try:
        return FilePath.relative_to(ReportDirectory)
    except Exception:
        return FilePath


def FindTrainingPlotFiles(RunDirectory, FeatureConfig):
    RunDirectory = Path(RunDirectory)

    CandidateDirectories = [
        RunDirectory / "Figures" / "TrainingCurves",
        RunDirectory / "Figures",
        RunDirectory,
    ]

    Files = []

    for Directory in CandidateDirectories:
        if Directory.exists():
            Files.extend(Directory.glob(f"Training*{FeatureConfig}.html"))
            Files.extend(Directory.glob(f"Training*{FeatureConfig}.png"))

    return sorted(set(Files), key=lambda PathObj: PathObj.name)


def FindPredictionImages(RunDirectory, FeatureConfig):
    RunDirectory = Path(RunDirectory)

    CandidateDirectories = [
        RunDirectory / "Figures" / f"Predictions{FeatureConfig}",
        RunDirectory / f"Predictions{FeatureConfig}",
    ]

    Files = []

    for Directory in CandidateDirectories:
        if Directory.exists():
            Files.extend(Directory.glob("*.png"))
            Files.extend(Directory.glob("*.jpg"))
            Files.extend(Directory.glob("*.jpeg"))

    return sorted(set(Files), key=lambda PathObj: PathObj.name)


def ExtractSampleIdFromPredictionName(PathLike):
    Stem = Path(PathLike).stem
    Stem = Stem.replace("_ConfigA", "")
    Stem = Stem.replace("_ConfigB", "")
    return Stem


def BuildPredictionPairs(FilesA, FilesB, MaxPairs=12):
    MapA = {
        ExtractSampleIdFromPredictionName(FilePath): FilePath
        for FilePath in FilesA
    }

    MapB = {
        ExtractSampleIdFromPredictionName(FilePath): FilePath
        for FilePath in FilesB
    }

    CommonIds = sorted(set(MapA.keys()) & set(MapB.keys()))

    Pairs = []

    for SampleId in CommonIds[:MaxPairs]:
        Pairs.append(
            {
                "SampleId": SampleId,
                "ConfigAPath": MapA[SampleId],
                "ConfigBPath": MapB[SampleId],
            }
        )

    return Pairs


def CopyTrainingAssetsToReport(RunDirectory, FeatureConfig, ReportDirectory):
    SourceFiles = FindTrainingPlotFiles(RunDirectory, FeatureConfig)

    AssetDirectory = (
        Path(ReportDirectory)
        / "assets"
        / FeatureConfig
        / "training"
    )

    Copied = []

    for FilePath in SourceFiles:
        Copied.append(CopyFileToAsset(FilePath, AssetDirectory))

    return Copied


def CopyPredictionAssetsToReport(RunDirectory, FeatureConfig, ReportDirectory):
    SourceFiles = FindPredictionImages(RunDirectory, FeatureConfig)

    AssetDirectory = (
        Path(ReportDirectory)
        / "assets"
        / FeatureConfig
        / "predictions"
    )

    Copied = []

    for FilePath in SourceFiles:
        Copied.append(CopyFileToAsset(FilePath, AssetDirectory))

    return Copied


def GetPlotAssetByName(Assets, ContainsText, Extension=".html"):
    ContainsText = ContainsText.lower()
    Extension = Extension.lower()

    for Asset in Assets:
        AssetPath = Path(Asset)

        if ContainsText in AssetPath.name.lower() and AssetPath.suffix.lower() == Extension:
            return AssetPath

    return None


# =========================================================
# METRICS
# =========================================================

def ExtractSummaryFromTestJson(TestJson):
    if TestJson is None:
        return {}

    if "Summary" in TestJson:
        return TestJson["Summary"]

    return TestJson


def ExtractMainMetrics(TestSummary):
    Summary = ExtractSummaryFromTestJson(TestSummary)

    Wanted = [
        "Samples",
        "Threshold",
        "MeanDice",
        "MeanIoU",
        "GlobalDice",
        "GlobalIoU",
        "MeanPrecision",
        "MeanRecall",
        "GlobalPrecision",
        "GlobalRecall",
    ]

    return {
        Key: Summary.get(Key)
        for Key in Wanted
        if Key in Summary
    }


def GetMetric(Data, Name):
    if Data is None:
        return None
    return Data.get(Name)


def BuildMetricCard(MetricLabel, ValueA, ValueB, Digits=4):
    Delta, Relative = ComputeDelta(ValueA, ValueB)

    DeltaText = FormatNumber(Delta, Digits) if Delta is not None else "N/D"
    RelativeText = FormatPercent(Relative, 2) if Relative is not None else "N/D"

    DirectionClass = "metric-positive"

    if Delta is not None and Delta < 0:
        DirectionClass = "metric-negative"

    return f"""
    <div class="metric-card">
        <div class="metric-name">{Escape(MetricLabel)}</div>
        <div class="metric-values">
            <span>A {FormatNumber(ValueA, Digits)}</span>
            <span>B {FormatNumber(ValueB, Digits)}</span>
        </div>
        <div class="metric-delta {DirectionClass}">
            Δ {DeltaText} · {RelativeText}
        </div>
    </div>
    """


def BuildMetricCards(MetricsA, MetricsB):
    Specs = [
        ("Mean Dice", "MeanDice"),
        ("Mean IoU", "MeanIoU"),
        ("Global Dice", "GlobalDice"),
        ("Global IoU", "GlobalIoU"),
        ("Precision", "MeanPrecision"),
        ("Recall", "MeanRecall"),
    ]

    Html = []
    Html.append("<div class='metric-grid one-row'>")

    for Label, Key in Specs:
        Html.append(
            BuildMetricCard(
                MetricLabel=Label,
                ValueA=GetMetric(MetricsA, Key),
                ValueB=GetMetric(MetricsB, Key),
            )
        )

    Html.append("</div>")

    return "\n".join(Html)


def BuildExecutiveInterpretation(MetricsA, MetricsB):
    MeanDiceA = GetMetric(MetricsA, "MeanDice")
    MeanDiceB = GetMetric(MetricsB, "MeanDice")
    MeanIoUA = GetMetric(MetricsA, "MeanIoU")
    MeanIoUB = GetMetric(MetricsB, "MeanIoU")

    DiceDelta, DiceRel = ComputeDelta(MeanDiceA, MeanDiceB)
    IoUDelta, _ = ComputeDelta(MeanIoUA, MeanIoUB)

    if DiceDelta is not None and DiceDelta > 0:
        return (
            "<p>"
            "ConfigB obtiene un mejor desempeño general que ConfigA en la evaluación de test. "
            f"La mejora en Dice medio es de {FormatNumber(DiceDelta)}, equivalente a {FormatPercent(DiceRel)}. "
            f"Además, la diferencia positiva en IoU medio de {FormatNumber(IoUDelta)} confirma que la configuración extendida incrementa la superposición espacial entre la predicción y la máscara de referencia."
            "</p>"
        )

    return (
        "<p>"
        "La comparación debe leerse de forma conjunta entre Dice, IoU, precision y recall. "
        "Estas métricas describen dimensiones complementarias del comportamiento del modelo y permiten evaluar tanto la cobertura de la pluma como la activación sobre el fondo."
        "</p>"
    )


def BuildCompactTestTable(MetricsA, MetricsB):
    Rows = []

    Specs = [
        ("Samples", "Samples"),
        ("Threshold", "Threshold"),
        ("Mean Dice", "MeanDice"),
        ("Mean IoU", "MeanIoU"),
        ("Global Dice", "GlobalDice"),
        ("Global IoU", "GlobalIoU"),
        ("Mean Precision", "MeanPrecision"),
        ("Mean Recall", "MeanRecall"),
    ]

    for Label, Key in Specs:
        ValueA = MetricsA.get(Key)
        ValueB = MetricsB.get(Key)
        Delta, Relative = ComputeDelta(ValueA, ValueB)

        Rows.append(
            {
                "Métrica": Label,
                "ConfigA": ValueA,
                "ConfigB": ValueB,
                "Δ Abs": Delta,
                "Δ %": Relative,
            }
        )

    return pd.DataFrame(Rows)


def BuildModelParameterTable(ComparisonTable):
    if ComparisonTable is None or len(ComparisonTable) == 0:
        return None

    DesiredColumns = [
        "FeatureConfig",
        "TrainVal_Epochs",
        "TrainVal_BestValDiceEpoch",
        "TrainVal_BestValDice",
        "TrainVal_BestValIoU",
        "TrainVal_BestValLossAtBestDice",
        "TrainVal_LastTrainLoss",
        "TrainVal_LastValLoss",
        "TrainVal_LastTrainDice",
        "TrainVal_LastValDice",
        "Test_MeanDice",
        "Test_MeanIoU",
        "Test_GlobalDice",
        "Test_GlobalIoU",
    ]

    ExistingColumns = [
        Column for Column in DesiredColumns
        if Column in ComparisonTable.columns
    ]

    if not ExistingColumns:
        return ComparisonTable

    return ComparisonTable[ExistingColumns].copy()


def BuildInfoCard(ConfigName, Text):
    return f"""
    <div class="info-card">
        <h3>{Escape(ConfigName)}</h3>
        <p>{Escape(Text)}</p>
    </div>
    """


def BuildMetadataMap(VisualizedTable):
    """
    Retorna SampleId -> metadatos disponibles.
    El Step07 guarda columnas como Country, Location, Sector, etc.
    """

    Metadata = {}

    if VisualizedTable is None:
        return Metadata

    if "SampleId" not in VisualizedTable.columns:
        return Metadata

    for _, Row in VisualizedTable.iterrows():
        SampleId = str(Row["SampleId"])

        Metadata[SampleId] = {
            "Country": Row.get("Country", ""),
            "Location": Row.get("Location", ""),
            "Sector": Row.get("Sector", ""),
            "IoU": Row.get("IoU", ""),
            "Dice": Row.get("Dice", ""),
            "Precision": Row.get("Precision", ""),
            "Recall": Row.get("Recall", ""),
        }

    return Metadata


# =========================================================
# RENDERING
# =========================================================

def RenderIframe(PathLike, ReportDirectory, Title, Height=620):
    if PathLike is None:
        return f"""
        <div class="plot-card">
            <h3>{Escape(Title)}</h3>
            <p class="muted">No disponible.</p>
        </div>
        """

    Relative = RelativePathFromReport(PathLike, ReportDirectory)

    return f"""
    <div class="plot-card">
        <h3>{Escape(Title)}</h3>
        <iframe class="plot-frame" style="height:{Height}px;" src="{Escape(Relative)}"></iframe>
    </div>
    """


def RenderTrainingComparisonSection(TrainingAssetsA, TrainingAssetsB, ReportDirectory):
    Metrics = [
        ("Loss", "loss"),
        ("Dice", "dice"),
        ("IoU", "iou"),
        ("Precision", "precision"),
        ("Recall", "recall"),
    ]

    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Curvas de entrenamiento y validación</h2>")
    Html.append(
        "<p class='section-intro'>"
        "Las curvas individuales permiten comparar de forma directa la evolución de ConfigA y ConfigB. "
        "Cada fila presenta la misma métrica para ambas configuraciones, facilitando la lectura visual de convergencia, estabilidad y posible separación entre entrenamiento y validación."
        "</p>"
    )

    for Label, Key in Metrics:
        PlotA = GetPlotAssetByName(TrainingAssetsA, Key, ".html")
        PlotB = GetPlotAssetByName(TrainingAssetsB, Key, ".html")

        Html.append("<div class='two-col compact-plots'>")
        Html.append(RenderIframe(PlotA, ReportDirectory, f"{Label} ConfigA", Height=620))
        Html.append(RenderIframe(PlotB, ReportDirectory, f"{Label} ConfigB", Height=620))
        Html.append("</div>")

    Html.append("</section>")

    return "\n".join(Html)


def RenderPredictionPairsSection(
    PredictionAssetsA,
    PredictionAssetsB,
    ReportDirectory,
    MetadataA=None,
    MetadataB=None,
    MaxPairs=8,
):
    MetadataA = MetadataA or {}
    MetadataB = MetadataB or {}

    Pairs = BuildPredictionPairs(
        FilesA=PredictionAssetsA,
        FilesB=PredictionAssetsB,
        MaxPairs=MaxPairs,
    )

    Html = []
    Html.append("<section class='section'>")
    Html.append("<h2>Comparación visual de predicciones</h2>")
    Html.append(
        "<p class='section-intro'>"
        "Las predicciones se muestran en pares para la misma muestra, permitiendo comparar directamente el comportamiento espacial de ConfigA y ConfigB."
        "</p>"
    )

    if not Pairs:
        Html.append("<p class='muted'>No se encontraron pares de imágenes A/B con el mismo SampleId.</p>")
        Html.append("</section>")
        return "\n".join(Html)

    Html.append("<div class='prediction-list'>")

    for Pair in Pairs:
        SampleId = Pair["SampleId"]
        PathA = Pair["ConfigAPath"]
        PathB = Pair["ConfigBPath"]

        RelA = RelativePathFromReport(PathA, ReportDirectory)
        RelB = RelativePathFromReport(PathB, ReportDirectory)

        Meta = MetadataA.get(SampleId, MetadataB.get(SampleId, {}))
        Country = Meta.get("Country", "")
        Location = Meta.get("Location", "")

        LocationText = ""

        if Country and Location:
            LocationText = f"{Country} · {Location}"
        elif Country:
            LocationText = str(Country)
        elif Location:
            LocationText = str(Location)
        else:
            LocationText = "País no disponible"

        Html.append("<article class='prediction-card wide'>")
        Html.append("<div class='prediction-header'>")
        Html.append(f"<h3>Sample {Escape(SampleId)}</h3>")
        Html.append(f"<span>{Escape(LocationText)}</span>")
        Html.append("</div>")

        Html.append("<div class='prediction-pair'>")

        Html.append(
            f"""
            <figure>
                <img src="{Escape(RelA)}" alt="Predicción ConfigA {Escape(SampleId)}">
                <figcaption>ConfigA</figcaption>
            </figure>
            """
        )

        Html.append(
            f"""
            <figure>
                <img src="{Escape(RelB)}" alt="Predicción ConfigB {Escape(SampleId)}">
                <figcaption>ConfigB</figcaption>
            </figure>
            """
        )

        Html.append("</div>")
        Html.append("</article>")

    Html.append("</div>")
    Html.append("</section>")

    return "\n".join(Html)


# =========================================================
# CSS AND HTML
# =========================================================

def BuildCss():
    return """
    :root {
        --bg: #f5f9ff;
        --card: #ffffff;
        --ink: #16325c;
        --ink-dark: #0b2658;
        --muted: #4f6787;
        --accent: #2f6fd6;
        --accent-2: #1c5db8;
        --accent-soft: #dce9ff;
        --accent-pale: #edf5ff;
        --line: rgba(22, 50, 92, 0.08);
        --shadow: 0 10px 28px rgba(31, 76, 155, 0.09);
        --shadow-soft: 0 6px 18px rgba(31, 76, 155, 0.06);
    }

    * {
        box-sizing: border-box;
    }

    body {
        margin: 0;
        padding: 28px;
        background: var(--bg);
        color: var(--ink);
        font-family: 'Comfortaa', sans-serif;
        line-height: 1.58;
    }

    .container {
        max-width: 1560px;
        margin: 0 auto;
    }

    h1,
    h2,
    h3 {
        font-family: 'Montserrat', sans-serif;
        color: var(--ink);
        margin-top: 0;
        letter-spacing: 0.01em;
    }

    h1 {
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.16;
        margin-bottom: 0.8rem;
    }

    h2 {
        font-size: 1.16rem;
        font-weight: 800;
        margin-bottom: 1rem;
        text-transform: uppercase;
        color: var(--accent-2);
        letter-spacing: 0.08em;
    }

    h3 {
        font-size: 0.96rem;
        font-weight: 700;
        margin-bottom: 0.65rem;
    }

    p {
        margin: 0 0 0.95rem 0;
        color: var(--muted);
        font-size: 0.92rem;
    }

    code {
        background: var(--accent-pale);
        color: var(--ink-dark);
        border-radius: 8px;
        padding: 2px 7px;
        font-size: 0.82rem;
    }

    .muted {
        color: var(--muted);
        font-style: italic;
    }

    .hero {
        background:
            radial-gradient(circle at 90% 15%, rgba(255,255,255,0.18), transparent 26%),
            linear-gradient(135deg, #0b2a63 0%, #1f65c8 52%, #2d7be4 100%);
        color: white;
        border-radius: 22px;
        padding: 32px;
        margin-bottom: 22px;
        box-shadow: var(--shadow);
    }

    .hero h1,
    .hero h2,
    .hero h3,
    .hero p {
        color: white;
    }

    .hero-meta {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 12px;
        margin-top: 20px;
    }

    .hero-pill {
        background: rgba(255,255,255,0.12);
        border: 0.5px solid rgba(255,255,255,0.25);
        border-radius: 999px;
        padding: 8px 14px;
        color: white;
        font-size: 0.78rem;
        backdrop-filter: blur(6px);
    }

    .section {
        background: var(--card);
        border: 0.5px solid var(--line);
        border-radius: 22px;
        box-shadow: var(--shadow-soft);
        padding: 26px;
        margin-bottom: 22px;
    }

    .section-intro {
        max-width: 1180px;
    }

    .metric-grid.one-row {
        display: grid;
        grid-template-columns: repeat(6, minmax(150px, 1fr));
        gap: 12px;
        margin-top: 18px;
    }

    .metric-card {
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        border: 0.5px solid rgba(47, 111, 214, 0.12);
        border-radius: 18px;
        padding: 14px;
        box-shadow: 0 5px 14px rgba(31, 76, 155, 0.045);
        min-height: 116px;
    }

    .metric-name {
        font-family: 'Montserrat', sans-serif;
        font-size: 0.72rem;
        font-weight: 800;
        color: var(--accent);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 10px;
    }

    .metric-values {
        display: flex;
        flex-direction: column;
        gap: 2px;
        color: var(--ink-dark);
        font-family: 'Montserrat', sans-serif;
        font-size: 0.86rem;
        font-weight: 700;
    }

    .metric-delta {
        margin-top: 10px;
        padding: 7px 8px;
        border-radius: 11px;
        font-family: 'Montserrat', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
    }

    .metric-positive {
        background: #eaf2ff;
        color: #174ea6;
    }

    .metric-negative {
        background: #f0f4fa;
        color: #3c506e;
    }

    .info-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(280px, 1fr));
        gap: 18px;
        margin-top: 18px;
    }

    .info-card {
        background: #edf5ff;
        border: 0.5px solid rgba(47, 111, 214, 0.12);
        border-radius: 18px;
        padding: 20px;
    }

    .info-card h3 {
        color: var(--accent-2);
        margin-bottom: 8px;
    }

    .two-col {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 18px;
        margin-top: 18px;
        margin-bottom: 18px;
    }

    .two-col.compact-plots {
        align-items: stretch;
    }

    .plot-card {
        background: #fbfdff;
        border: 0.5px solid var(--line);
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 4px 14px rgba(31, 76, 155, 0.045);
        min-width: 0;
    }

    .plot-frame {
        width: 100%;
        min-height: 620px;
        border: none;
        border-radius: 14px;
        background: white;
        overflow: hidden;
    }

    .prediction-list {
        display: grid;
        grid-template-columns: 1fr;
        gap: 22px;
        margin-top: 20px;
    }

    .prediction-card {
        background: #fbfdff;
        border: 0.5px solid var(--line);
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 4px 14px rgba(31, 76, 155, 0.045);
    }

    .prediction-card.wide {
        width: 100%;
    }

    .prediction-header {
        display: flex;
        justify-content: space-between;
        gap: 16px;
        align-items: baseline;
        margin-bottom: 12px;
    }

    .prediction-header h3 {
        margin-bottom: 0;
    }

    .prediction-header span {
        color: var(--muted);
        font-size: 0.84rem;
    }

    .prediction-pair {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 18px;
    }

    figure {
        margin: 0;
    }

    figure img {
        width: 100%;
        height: auto;
        display: block;
        border-radius: 16px;
        border: 0.5px solid var(--line);
        background: #eef4ff;
    }

    figcaption {
        margin-top: 8px;
        font-size: 0.82rem;
        color: var(--muted);
        text-align: center;
    }

    .table-wrap {
        overflow-x: auto;
        margin-top: 14px;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        background: #fbfdff;
        border-radius: 16px;
        overflow: hidden;
        font-size: 0.82rem;
    }

    table.compact-table {
        font-size: 0.78rem;
    }

    th {
        text-align: left;
        font-family: 'Montserrat', sans-serif;
        color: var(--ink);
        background: #eaf2ff;
        padding: 9px 10px;
        white-space: nowrap;
    }

    td {
        padding: 9px 10px;
        border-top: 1px solid rgba(22, 50, 92, 0.06);
        color: var(--muted);
        vertical-align: top;
        white-space: nowrap;
    }

    .footer {
        color: var(--muted);
        text-align: center;
        margin-top: 28px;
        padding: 20px;
        font-size: 0.8rem;
    }

    @media (max-width: 1250px) {
        .metric-grid.one-row {
            grid-template-columns: repeat(3, minmax(180px, 1fr));
        }
    }

    @media (max-width: 1050px) {
        body {
            padding: 18px;
        }

        .two-col,
        .info-grid,
        .prediction-pair {
            grid-template-columns: 1fr;
        }

        .metric-grid.one-row {
            grid-template-columns: repeat(2, minmax(160px, 1fr));
        }
    }

    @media (max-width: 650px) {
        .metric-grid.one-row {
            grid-template-columns: 1fr;
        }
    }
    """


def BuildHtmlDocument(Title, Body):
    Css = BuildCss()

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{Escape(Title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Comfortaa:wght@300;400;500;700&family=Montserrat:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
{Css}
</style>
</head>
<body>
<div class="container">
{Body}
</div>
</body>
</html>
"""