import numpy as np
import matplotlib.pyplot as plt


# Sentinel-2 band indices, 0-indexed
# Dataset S2: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12
S2Bands = {
    "B01": 0,
    "B02": 1,
    "B03": 2,
    "B04": 3,
    "B05": 4,
    "B06": 5,
    "B07": 6,
    "B08": 7,
    "B8A": 8,
    "B09": 9,
    "B10": 10,
    "B11": 11,
    "B12": 12,
}


def PercentileStretch(Image, PercentLow=2, PercentHigh=98):
    """
    Estiramiento por percentiles para visualizar RGB o composiciones de 3 bandas.

    Entrada esperada:
    - Image con forma (3, H, W)
    """

    Image = Image.astype(np.float32)
    Output = np.zeros_like(Image, dtype=np.float32)

    for BandIndex in range(Image.shape[0]):
        Band = Image[BandIndex]
        Valid = Band[np.isfinite(Band)]

        if len(Valid) == 0:
            continue

        Low, High = np.percentile(Valid, [PercentLow, PercentHigh])

        Output[BandIndex] = np.clip(
            (Band - Low) / (High - Low + 1e-10),
            0,
            1,
        )

    return np.moveaxis(Output, 0, -1)


def NormalizeForDisplay(Array, PercentLow=2, PercentHigh=98):
    """
    Normaliza una banda 2D para visualización.
    """

    Array = Array.astype(np.float32)
    Valid = Array[np.isfinite(Array)]

    if len(Valid) == 0:
        return np.zeros_like(Array, dtype=np.float32)

    Low, High = np.percentile(Valid, [PercentLow, PercentHigh])

    Output = np.clip(
        (Array - Low) / (High - Low + 1e-10),
        0,
        1,
    )

    return Output


def MakeWindText(Metadata):
    """
    Crea texto corto con información de viento.
    """

    WindU = Metadata.get("meteo:wind_u", None)
    WindV = Metadata.get("meteo:wind_v", None)
    WindSource = Metadata.get("detection:wind_source", None)

    if WindU is None or WindV is None:
        return "Wind: no disponible"

    try:
        WindSpeed = float(np.sqrt(float(WindU) ** 2 + float(WindV) ** 2))
        return f"Wind u={float(WindU):.2f}, v={float(WindV):.2f}, speed={WindSpeed:.2f} m/s | {WindSource}"
    except Exception:
        return f"Wind u={WindU}, v={WindV} | {WindSource}"


def MakeSolarText(Metadata):
    """
    Crea texto corto con geometría solar/observación.
    """

    SZA = Metadata.get("satellite:sza", None)
    VZA = Metadata.get("satellite:vza", None)

    TextParts = []

    if SZA is not None:
        try:
            TextParts.append(f"SZA={float(SZA):.2f}°")
        except Exception:
            TextParts.append(f"SZA={SZA}")

    if VZA is not None:
        try:
            TextParts.append(f"VZA={float(VZA):.2f}°")
        except Exception:
            TextParts.append(f"VZA={VZA}")

    if not TextParts:
        return "Solar/View geometry: no disponible"

    return " | ".join(TextParts)


def PlotTacoSampleOverview(SampleData, ShowFigure=True, SavePath=None):
    """
    Visualiza una muestra TACO Sentinel-2.

    Muestra:
    - Target RGB
    - Reference RGB
    - Target SWIR B12/B11/B8A
    - Reference SWIR B12/B11/B8A
    - CH4
    - Plume ground truth
    - Overlay B12 + plume
    - DEM

    Por defecto NO guarda la figura.
    """

    SampleId = SampleData["SampleId"]
    Metadata = SampleData["Metadata"]

    Target = SampleData["Target"]
    Reference = SampleData["Reference"]
    Plume = SampleData["Plume"]
    CH4 = SampleData["CH4"]
    Dem = SampleData["Dem"]

    B02 = S2Bands["B02"]
    B03 = S2Bands["B03"]
    B04 = S2Bands["B04"]
    B8A = S2Bands["B8A"]
    B11 = S2Bands["B11"]
    B12 = S2Bands["B12"]

    TargetRGB = PercentileStretch(Target[[B04, B03, B02]])
    ReferenceRGB = PercentileStretch(Reference[[B04, B03, B02]])

    TargetSWIR = PercentileStretch(Target[[B12, B11, B8A]])
    ReferenceSWIR = PercentileStretch(Reference[[B12, B11, B8A]])

    TargetB12 = NormalizeForDisplay(Target[B12])
    CH4Display = CH4.astype(np.float32)
    DemDisplay = NormalizeForDisplay(Dem)

    Figure, Axes = plt.subplots(2, 4, figsize=(18, 9))

    Figure.suptitle(
        f"SampleId: {SampleId}\n{MakeWindText(Metadata)}\n{MakeSolarText(Metadata)}",
        fontsize=11,
    )

    Axes[0, 0].imshow(TargetRGB)
    Axes[0, 0].set_title("Target RGB")

    Axes[0, 1].imshow(ReferenceRGB)
    Axes[0, 1].set_title("Reference RGB")

    Axes[0, 2].imshow(TargetSWIR)
    Axes[0, 2].set_title("Target B12-B11-B8A")

    Axes[0, 3].imshow(ReferenceSWIR)
    Axes[0, 3].set_title("Reference B12-B11-B8A")

    ImCH4 = Axes[1, 0].imshow(CH4Display, cmap="RdYlBu_r")
    Axes[1, 0].set_title("CH4 enhancement")
    Figure.colorbar(ImCH4, ax=Axes[1, 0], fraction=0.046, pad=0.04)

    Axes[1, 1].imshow(Plume, cmap="gray", vmin=0, vmax=1)
    Axes[1, 1].set_title(f"Plume ground truth ({int(np.nansum(Plume > 0))} px)")

    Axes[1, 2].imshow(TargetB12, cmap="magma")
    Axes[1, 2].imshow(np.ma.masked_where(Plume <= 0, Plume), cmap="gray", alpha=0.45)
    Axes[1, 2].set_title("Overlay Target B12 + plume")

    Axes[1, 3].imshow(DemDisplay, cmap="terrain")
    Axes[1, 3].set_title("DEM")

    for Axis in Axes.ravel():
        Axis.axis("off")

    plt.tight_layout()

    if SavePath is not None:
        Figure.savefig(SavePath, dpi=150, bbox_inches="tight")

    if ShowFigure:
        plt.show()
    else:
        plt.close(Figure)

    return Figure