import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.colors import PowerNorm


def AddMaskContour(Axis, Mask, Color, LineWidth=3.0):
    Mask = (Mask > 0).astype(float)

    if Mask.sum() == 0:
        return

    Axis.contour(
        Mask,
        levels=[0.5],
        colors=Color,
        linewidths=LineWidth,
    )


def BuildLegend(PredColor, PredLabel):
    return [
        Line2D([0], [0], color="white", lw=3.0, label="GT plume"),
        Line2D([0], [0], color=PredColor, lw=3.0, label=PredLabel),
    ]


def PlotCH4Prediction(
    Axis,
    CH4Show,
    GTMask,
    PredMask,
    Title,
    PredColor,
    PredLabel,
):
    Axis.imshow(
        CH4Show,
        cmap="Spectral_r",
        vmin=0.0,
        vmax=1.0,
    )

    AddMaskContour(Axis, GTMask, Color="white", LineWidth=3.0)
    AddMaskContour(Axis, PredMask, Color=PredColor, LineWidth=3.0)

    Axis.set_title(Title, fontsize=10)
    Axis.axis("off")

    Axis.legend(
        handles=BuildLegend(PredColor, PredLabel),
        loc="lower right",
        fontsize=8,
        frameon=True,
        facecolor="black",
        edgecolor="white",
        labelcolor="white",
    )


def PlotProbabilityMap(
    Axis,
    Probability,
    GTMask,
    PredMask,
    Title,
    PredColor,
    PredLabel,
    Gamma=0.45,
):
    Image = Axis.imshow(
        Probability,
        cmap="magma",
        norm=PowerNorm(gamma=Gamma, vmin=0.0, vmax=1.0),
    )

    Axis.contour(
        Probability,
        levels=[0.10, 0.25, 0.50, 0.75, 0.90],
        colors=["deepskyblue", "cyan", "lime", "yellow", "white"],
        linewidths=0.8,
        alpha=0.85,
    )

    AddMaskContour(Axis, GTMask, Color="white", LineWidth=3.0)
    AddMaskContour(Axis, PredMask, Color=PredColor, LineWidth=3.0)

    Axis.set_title(Title, fontsize=10)
    Axis.axis("off")

    Axis.legend(
        handles=BuildLegend(PredColor, PredLabel),
        loc="lower right",
        fontsize=8,
        frameon=True,
        facecolor="black",
        edgecolor="white",
        labelcolor="white",
    )

    return Image


def SavePredictionFigure(
    OutputPath,
    CH4Show,
    Probability,
    GTMask,
    PredMask,
    Metrics,
    SampleId,
    Metadata,
    FeatureConfig,
    Threshold=0.5,
    PredColor="red",
):
    """
    Guarda una figura por muestra.

    Paneles:
        1. CH4 + GT + Pred
        2. Probability map
    """

    OutputPath.parent.mkdir(parents=True, exist_ok=True)

    PredLabel = f"Pred plume {FeatureConfig}"

    Figure, Axes = plt.subplots(1, 2, figsize=(12, 5))

    PlotCH4Prediction(
        Axis=Axes[0],
        CH4Show=CH4Show,
        GTMask=GTMask,
        PredMask=PredMask,
        Title=(
            f"CH4 + GT + Pred ({FeatureConfig})\n"
            f"IoU={Metrics['IoU']:.4f} | Dice={Metrics['Dice']:.4f}"
        ),
        PredColor=PredColor,
        PredLabel=PredLabel,
    )

    Image = PlotProbabilityMap(
        Axis=Axes[1],
        Probability=Probability,
        GTMask=GTMask,
        PredMask=PredMask,
        Title=(
            f"Probability map ({FeatureConfig})\n"
            f"Precision={Metrics['Precision']:.4f} | Recall={Metrics['Recall']:.4f}"
        ),
        PredColor=PredColor,
        PredLabel=PredLabel,
    )

    Colorbar = Figure.colorbar(
        Image,
        ax=Axes[1],
        fraction=0.046,
        pad=0.04,
    )
    Colorbar.set_label("Predicted probability")
    Colorbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    Title = (
        f"Sample {SampleId}\n"
        f"Country={Metadata.get('Country', '')} | "
        f"Location={Metadata.get('Location', '')} | "
        f"Sector={Metadata.get('Sector', '')} | "
        f"Obs={Metadata.get('Observability', '')} | "
        f"Clear={Metadata.get('PercentageClear', '')} | "
        f"Threshold={Threshold}"
    )

    Figure.suptitle(Title, fontsize=12)
    Figure.tight_layout(rect=[0, 0, 1, 0.92])

    Figure.savefig(OutputPath, dpi=180, bbox_inches="tight")
    plt.close(Figure)