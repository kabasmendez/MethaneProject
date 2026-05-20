from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PLOTLY_TEMPLATE = "plotly_white"

COLOR_TRAIN = "#2563eb"      # azul
COLOR_VAL = "#dc2626"        # rojo
COLOR_BEST = "#16a34a"       # verde
COLOR_GAP = "#9333ea"        # púrpura


def LoadTrainingHistory(RunDirectory, FeatureConfig):
    RunDirectory = Path(RunDirectory)
    PathCsv = RunDirectory / "Metrics" / f"TrainingHistory{FeatureConfig}.csv"

    if not PathCsv.exists():
        raise FileNotFoundError(f"No existe historial de entrenamiento: {PathCsv}")

    History = pd.read_csv(PathCsv)

    RequiredColumns = [
        "Epoch",
        "TrainLoss",
        "TrainIoU",
        "TrainDice",
        "TrainPrecision",
        "TrainRecall",
        "ValLoss",
        "ValIoU",
        "ValDice",
        "ValPrecision",
        "ValRecall",
    ]

    Missing = [Column for Column in RequiredColumns if Column not in History.columns]

    if Missing:
        raise ValueError(
            f"El historial no tiene las columnas requeridas: {Missing}. "
            f"Archivo: {PathCsv}"
        )

    return History


def SaveFigure(Figure, HtmlPath, PngPath=None, Width=1400, Height=900):
    HtmlPath = Path(HtmlPath)
    HtmlPath.parent.mkdir(parents=True, exist_ok=True)

    Figure.update_layout(
        autosize=True,
        margin=dict(l=60, r=30, t=70, b=60),
    )

    Figure.write_html(
        str(HtmlPath),
        include_plotlyjs="cdn",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
        },
    )

    if PngPath is not None:
        PngPath = Path(PngPath)
        PngPath.parent.mkdir(parents=True, exist_ok=True)

        try:
            Figure.write_image(
                str(PngPath),
                width=Width,
                height=Height,
                scale=2,
            )
        except Exception as Error:
            print(f"[WARN] No se pudo guardar PNG: {PngPath}")
            print(f"[WARN] Causa: {Error}")
            print("[WARN] Para exportar PNG instala: pip install kaleido")


def GetBestEpochs(History):
    BestValDice = History.sort_values("ValDice", ascending=False).iloc[0]
    BestValIoU = History.sort_values("ValIoU", ascending=False).iloc[0]
    BestValLoss = History.sort_values("ValLoss", ascending=True).iloc[0]

    LastEpoch = History.sort_values("Epoch", ascending=True).iloc[-1]

    Summary = {
        "Epochs": int(History["Epoch"].max()),
        "BestValDiceEpoch": int(BestValDice["Epoch"]),
        "BestValDice": float(BestValDice["ValDice"]),
        "BestValIoUAtBestDice": float(BestValDice["ValIoU"]),
        "BestValLossAtBestDice": float(BestValDice["ValLoss"]),
        "BestValIoUEpoch": int(BestValIoU["Epoch"]),
        "BestValIoU": float(BestValIoU["ValIoU"]),
        "BestValLossEpoch": int(BestValLoss["Epoch"]),
        "BestValLoss": float(BestValLoss["ValLoss"]),
        "LastEpoch": int(LastEpoch["Epoch"]),
        "LastTrainLoss": float(LastEpoch["TrainLoss"]),
        "LastValLoss": float(LastEpoch["ValLoss"]),
        "LastTrainDice": float(LastEpoch["TrainDice"]),
        "LastValDice": float(LastEpoch["ValDice"]),
        "LastTrainIoU": float(LastEpoch["TrainIoU"]),
        "LastValIoU": float(LastEpoch["ValIoU"]),
        "LastTrainPrecision": float(LastEpoch["TrainPrecision"]),
        "LastValPrecision": float(LastEpoch["ValPrecision"]),
        "LastTrainRecall": float(LastEpoch["TrainRecall"]),
        "LastValRecall": float(LastEpoch["ValRecall"]),
    }

    Summary["DiceGeneralizationGap"] = (
        Summary["LastTrainDice"] - Summary["LastValDice"]
    )
    Summary["IoUGeneralizationGap"] = (
        Summary["LastTrainIoU"] - Summary["LastValIoU"]
    )
    Summary["LossGeneralizationGap"] = (
        Summary["LastValLoss"] - Summary["LastTrainLoss"]
    )

    return Summary


def AddBestEpochLine(Figure, Row, Col, Epoch, Label):
    Figure.add_vline(
        x=Epoch,
        line_width=1,
        line_dash="dash",
        line_color=COLOR_BEST,
        row=Row,
        col=Col,
    )

    Figure.add_annotation(
        x=Epoch,
        y=1.0,
        xref=f"x{'' if (Row == 1 and Col == 1) else (Row - 1) * 2 + Col} domain",
        yref=f"y{'' if (Row == 1 and Col == 1) else (Row - 1) * 2 + Col} domain",
        text=Label,
        showarrow=False,
        font=dict(size=10, color=COLOR_BEST),
        bgcolor="rgba(255,255,255,0.8)",
    )


def PlotMetricCurve(
    History,
    FeatureConfig,
    MetricName,
    TrainColumn,
    ValColumn,
    YAxisTitle,
):
    Figure = go.Figure()

    Figure.add_trace(
        go.Scatter(
            x=History["Epoch"],
            y=History[TrainColumn],
            mode="lines+markers",
            name=f"Train {MetricName}",
            line=dict(color=COLOR_TRAIN, width=3),
            marker=dict(size=6),
        )
    )

    Figure.add_trace(
        go.Scatter(
            x=History["Epoch"],
            y=History[ValColumn],
            mode="lines+markers",
            name=f"Validation {MetricName}",
            line=dict(color=COLOR_VAL, width=3),
            marker=dict(size=6),
        )
    )

    BestEpoch = int(
        History.sort_values(
            ValColumn,
            ascending=True if "Loss" in MetricName else False,
        ).iloc[0]["Epoch"]
    )

    Figure.add_vline(
        x=BestEpoch,
        line_dash="dash",
        line_width=2,
        line_color=COLOR_BEST,
        annotation_text=f"Best val epoch: {BestEpoch}",
        annotation_position="top right",
    )

    Figure.update_layout(
        title=f"{MetricName} - {FeatureConfig}",
        template=PLOTLY_TEMPLATE,
        xaxis_title="Epoch",
        yaxis_title=YAxisTitle,
        legend_title="Serie",
        hovermode="x unified",
        autosize=True,
        height=620,
        margin=dict(l=60, r=30, t=70, b=60),
    )

    return Figure


def PlotTrainingDashboard(History, FeatureConfig):
    Best = GetBestEpochs(History)

    Figure = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "Loss",
            "Dice",
            "IoU",
            "Precision",
            "Recall",
            "Generalization gap",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.10,
    )

    Pairs = [
        ("Loss", "TrainLoss", "ValLoss", 1, 1),
        ("Dice", "TrainDice", "ValDice", 1, 2),
        ("IoU", "TrainIoU", "ValIoU", 2, 1),
        ("Precision", "TrainPrecision", "ValPrecision", 2, 2),
        ("Recall", "TrainRecall", "ValRecall", 3, 1),
    ]

    for MetricName, TrainColumn, ValColumn, Row, Col in Pairs:
        Figure.add_trace(
            go.Scatter(
                x=History["Epoch"],
                y=History[TrainColumn],
                mode="lines+markers",
                name=f"Train {MetricName}",
                line=dict(color=COLOR_TRAIN, width=2),
                marker=dict(size=5),
                legendgroup=f"{MetricName}",
            ),
            row=Row,
            col=Col,
        )

        Figure.add_trace(
            go.Scatter(
                x=History["Epoch"],
                y=History[ValColumn],
                mode="lines+markers",
                name=f"Val {MetricName}",
                line=dict(color=COLOR_VAL, width=2),
                marker=dict(size=5),
                legendgroup=f"{MetricName}",
            ),
            row=Row,
            col=Col,
        )

    GapTable = History.copy()
    GapTable["DiceGap"] = GapTable["TrainDice"] - GapTable["ValDice"]
    GapTable["IoUGap"] = GapTable["TrainIoU"] - GapTable["ValIoU"]
    GapTable["LossGap"] = GapTable["ValLoss"] - GapTable["TrainLoss"]

    Figure.add_trace(
        go.Scatter(
            x=GapTable["Epoch"],
            y=GapTable["DiceGap"],
            mode="lines+markers",
            name="Dice gap",
            line=dict(color=COLOR_GAP, width=2),
            marker=dict(size=5),
        ),
        row=3,
        col=2,
    )

    Figure.add_trace(
        go.Scatter(
            x=GapTable["Epoch"],
            y=GapTable["IoUGap"],
            mode="lines+markers",
            name="IoU gap",
            line=dict(color="#0f766e", width=2),
            marker=dict(size=5),
        ),
        row=3,
        col=2,
    )

    Figure.add_trace(
        go.Scatter(
            x=GapTable["Epoch"],
            y=GapTable["LossGap"],
            mode="lines+markers",
            name="Loss gap",
            line=dict(color="#f97316", width=2),
            marker=dict(size=5),
        ),
        row=3,
        col=2,
    )

    for Row, Col in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)]:
        Figure.update_xaxes(title_text="Epoch", row=Row, col=Col)

    Figure.update_yaxes(title_text="Loss", row=1, col=1)
    Figure.update_yaxes(title_text="Dice", row=1, col=2)
    Figure.update_yaxes(title_text="IoU", row=2, col=1)
    Figure.update_yaxes(title_text="Precision", row=2, col=2)
    Figure.update_yaxes(title_text="Recall", row=3, col=1)
    Figure.update_yaxes(title_text="Gap", row=3, col=2)

    Figure.update_layout(
        title=(
            f"Training dashboard - {FeatureConfig}<br>"
            f"<sup>"
            f"Best Val Dice={Best['BestValDice']:.4f} "
            f"at epoch {Best['BestValDiceEpoch']} | "
            f"Best Val IoU={Best['BestValIoU']:.4f} "
            f"at epoch {Best['BestValIoUEpoch']} | "
            f"Min Val Loss={Best['BestValLoss']:.4f} "
            f"at epoch {Best['BestValLossEpoch']}"
            f"</sup>"
        ),
        template=PLOTLY_TEMPLATE,
        hovermode="x unified",
        width=1500,
        height=1100,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.12,
            xanchor="center",
            x=0.5,
        ),
    )

    return Figure


def BuildTrainingSummaryTable(History, FeatureConfig):
    Summary = GetBestEpochs(History)
    Summary["FeatureConfig"] = FeatureConfig

    Columns = ["FeatureConfig"] + [
        Column for Column in Summary.keys()
        if Column != "FeatureConfig"
    ]

    return pd.DataFrame([Summary])[Columns]


def GenerateTrainingPlots(
    RunDirectory,
    FeatureConfig,
):
    RunDirectory = Path(RunDirectory)

    History = LoadTrainingHistory(
        RunDirectory=RunDirectory,
        FeatureConfig=FeatureConfig,
    )

    FiguresDirectory = RunDirectory / "Figures" / "TrainingCurves"
    TablesDirectory = RunDirectory / "Tables"
    FiguresDirectory.mkdir(parents=True, exist_ok=True)
    TablesDirectory.mkdir(parents=True, exist_ok=True)

    SummaryTable = BuildTrainingSummaryTable(
        History=History,
        FeatureConfig=FeatureConfig,
    )

    SummaryPath = TablesDirectory / f"TrainingCurveSummary{FeatureConfig}.csv"
    SummaryTable.to_csv(SummaryPath, index=False)

    Dashboard = PlotTrainingDashboard(
        History=History,
        FeatureConfig=FeatureConfig,
    )

    SaveFigure(
        Dashboard,
        HtmlPath=FiguresDirectory / f"TrainingDashboard{FeatureConfig}.html",
        PngPath=FiguresDirectory / f"TrainingDashboard{FeatureConfig}.png",
        Width=1500,
        Height=1100,
    )

    MetricSpecs = [
        ("Loss", "TrainLoss", "ValLoss", "Loss"),
        ("Dice", "TrainDice", "ValDice", "Dice"),
        ("IoU", "TrainIoU", "ValIoU", "IoU"),
        ("Precision", "TrainPrecision", "ValPrecision", "Precision"),
        ("Recall", "TrainRecall", "ValRecall", "Recall"),
    ]

    for MetricName, TrainColumn, ValColumn, YAxisTitle in MetricSpecs:
        Figure = PlotMetricCurve(
            History=History,
            FeatureConfig=FeatureConfig,
            MetricName=MetricName,
            TrainColumn=TrainColumn,
            ValColumn=ValColumn,
            YAxisTitle=YAxisTitle,
        )

        SaveFigure(
            Figure,
            HtmlPath=FiguresDirectory / f"Training{MetricName}{FeatureConfig}.html",
            PngPath=FiguresDirectory / f"Training{MetricName}{FeatureConfig}.png",
            Width=1000,
            Height=600,
        )

    return {
        "History": History,
        "SummaryTable": SummaryTable,
        "SummaryPath": SummaryPath,
        "FiguresDirectory": FiguresDirectory,
    }