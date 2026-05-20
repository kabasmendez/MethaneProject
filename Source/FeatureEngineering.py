import numpy as np


# Sentinel-2 band order in MethaneSET-S2 tensors:
# B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12
S2_BAND_INDEX = {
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


EPS = 1e-6


def GetBand(Image, BandName):
    """
    Extrae una banda Sentinel-2 desde un tensor con forma:
    (13, H, W)
    """

    if BandName not in S2_BAND_INDEX:
        raise ValueError(f"Banda no reconocida: {BandName}")

    BandIndex = S2_BAND_INDEX[BandName]

    if Image.ndim != 3:
        raise ValueError(f"La imagen debe tener forma (Bands, H, W). Forma recibida: {Image.shape}")

    if Image.shape[0] <= BandIndex:
        raise ValueError(
            f"La imagen tiene {Image.shape[0]} bandas, no se puede extraer {BandName}"
        )

    return Image[BandIndex].astype(np.float32)


def SafeDivide(Numerator, Denominator, Epsilon=EPS):
    """
    División segura para evitar Inf y NaN.
    """

    Result = Numerator / (Denominator + Epsilon)
    Result = np.nan_to_num(Result, nan=0.0, posinf=0.0, neginf=0.0)

    return Result.astype(np.float32)


def ComputeNDSWIRI(B11, B12):
    """
    NDSWIRI = (B11 - B12) / (B11 + B12)

    Índice sensible a contraste SWIR.
    """

    return SafeDivide(B11 - B12, B11 + B12)


def ComputeRatioB12B11(B12, B11):
    """
    Ratio espectral B12 / B11.
    """

    return SafeDivide(B12, B11)


def ComputeRatioB12B8A(B12, B8A):
    """
    Ratio espectral B12 / B8A.
    """

    return SafeDivide(B12, B8A)


def ComputeLocalAnomaly(Band, WindowSize=9):
    """
    Anomalía local simple:
    Band - media local.

    Implementación ligera con scipy.ndimage.uniform_filter.
    """

    from scipy.ndimage import uniform_filter

    Band = Band.astype(np.float32)

    LocalMean = uniform_filter(Band, size=WindowSize, mode="reflect")
    Anomaly = Band - LocalMean

    return np.nan_to_num(Anomaly, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def ComputeMBMP(TargetB12, ReferenceB12):
    """
    MBMP clásico preliminar.

    Aquí se implementa como diferencia relativa entre target y reference:

        MBMP = (TargetB12 - ReferenceB12) / ReferenceB12

    Esta función queda aislada para poder reemplazarla si el notebook de
    referencia define otra variante exacta.
    """

    MBMP = SafeDivide(TargetB12 - ReferenceB12, ReferenceB12)

    return MBMP.astype(np.float32)


def RidgeClean2D(Image, Sigma=1.0):
    """
    Limpieza tipo ridge simple y conservadora.

    Objetivo:
    - remover tendencia suave local
    - preservar anomalías de menor escala

    No pretende ser una implementación definitiva del paper;
    queda como versión base verificable y reemplazable.
    """

    from scipy.ndimage import gaussian_filter

    Image = Image.astype(np.float32)

    Smooth = gaussian_filter(Image, sigma=Sigma)
    Cleaned = Image - Smooth

    return np.nan_to_num(Cleaned, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def ComputeMBMPPlus(TargetB12, ReferenceB12, Sigma=1.0):
    """
    MBMPPlus preliminar con limpieza tipo ridge.

    Paso 1:
        MBMP clásico

    Paso 2:
        limpieza de tendencia suave
    """

    MBMP = ComputeMBMP(TargetB12, ReferenceB12)
    MBMPPlus = RidgeClean2D(MBMP, Sigma=Sigma)

    return MBMPPlus.astype(np.float32)


def ComputeDualEnhancementB12B11(TargetB12, TargetB11, ReferenceB12, ReferenceB11):
    """
    Realce dual B12/B11.

    Calcula la diferencia relativa entre el ratio target y reference:

        RatioTarget = TargetB12 / TargetB11
        RatioReference = ReferenceB12 / ReferenceB11
        DualEnhancement = RatioTarget - RatioReference
    """

    RatioTarget = ComputeRatioB12B11(TargetB12, TargetB11)
    RatioReference = ComputeRatioB12B11(ReferenceB12, ReferenceB11)

    DualEnhancement = RatioTarget - RatioReference
    DualEnhancement = np.nan_to_num(
        DualEnhancement,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return DualEnhancement.astype(np.float32)


def NormalizeChannelRobust(Channel, PercentLow=1, PercentHigh=99):
    """
    Normalización robusta por percentiles.

    Devuelve un canal aproximadamente en rango [0, 1].
    """

    Channel = Channel.astype(np.float32)
    Valid = Channel[np.isfinite(Channel)]

    if len(Valid) == 0:
        return np.zeros_like(Channel, dtype=np.float32)

    Low, High = np.percentile(Valid, [PercentLow, PercentHigh])

    Normalized = (Channel - Low) / (High - Low + EPS)
    Normalized = np.clip(Normalized, 0.0, 1.0)
    Normalized = np.nan_to_num(Normalized, nan=0.0, posinf=0.0, neginf=0.0)

    return Normalized.astype(np.float32)


def BuildFeatureDictionary(Target, Reference):
    """
    Construye todas las variables candidatas necesarias para Config A y B.

    Target y Reference tienen forma:
        (13, H, W)
    """

    Target = Target.astype(np.float32)
    Reference = Reference.astype(np.float32)

    TargetB8A = GetBand(Target, "B8A")
    TargetB11 = GetBand(Target, "B11")
    TargetB12 = GetBand(Target, "B12")

    ReferenceB8A = GetBand(Reference, "B8A")
    ReferenceB11 = GetBand(Reference, "B11")
    ReferenceB12 = GetBand(Reference, "B12")

    NDSWIRI = ComputeNDSWIRI(TargetB11, TargetB12)
    RatioB12B11 = ComputeRatioB12B11(TargetB12, TargetB11)
    RatioB12B8A = ComputeRatioB12B8A(TargetB12, TargetB8A)

    MBMP = ComputeMBMP(TargetB12, ReferenceB12)
    MBMPPlus = ComputeMBMPPlus(TargetB12, ReferenceB12)
    DualEnhancementB12B11 = ComputeDualEnhancementB12B11(
        TargetB12,
        TargetB11,
        ReferenceB12,
        ReferenceB11,
    )

    LocalAnomalyB12 = ComputeLocalAnomaly(TargetB12)

    Features = {
        "B8A": TargetB8A,
        "B11": TargetB11,
        "B12": TargetB12,
        "ReferenceB8A": ReferenceB8A,
        "ReferenceB11": ReferenceB11,
        "ReferenceB12": ReferenceB12,
        "NDSWIRI": NDSWIRI,
        "RatioB12B11": RatioB12B11,
        "RatioB12B8A": RatioB12B8A,
        "MBMP": MBMP,
        "MBMPPlus": MBMPPlus,
        "DualEnhancementB12B11": DualEnhancementB12B11,
        "LocalAnomalyB12": LocalAnomalyB12,
    }

    return Features


def BuildFeatureTensor(Target, Reference, FeatureNames, Normalize=True):
    """
    Construye tensor de entrada para la red.

    FeatureNames define el orden de canales.
    """

    FeatureDictionary = BuildFeatureDictionary(Target, Reference)

    Channels = []

    for FeatureName in FeatureNames:
        if FeatureName not in FeatureDictionary:
            raise ValueError(
                f"Feature no disponible: {FeatureName}. "
                f"Disponibles: {list(FeatureDictionary.keys())}"
            )

        Channel = FeatureDictionary[FeatureName].astype(np.float32)

        if Normalize:
            Channel = NormalizeChannelRobust(Channel)

        Channels.append(Channel)

    Tensor = np.stack(Channels, axis=0).astype(np.float32)
    Tensor = np.nan_to_num(Tensor, nan=0.0, posinf=0.0, neginf=0.0)

    return Tensor, FeatureDictionary


def BuildConfigATensor(Target, Reference, Normalize=True):
    """
    Config A:
    7 canales con MBMP clásico.
    """

    FeatureNames = [
        "B8A",
        "B11",
        "B12",
        "NDSWIRI",
        "RatioB12B11",
        "RatioB12B8A",
        "MBMP",
    ]

    Tensor, FeatureDictionary = BuildFeatureTensor(
        Target,
        Reference,
        FeatureNames,
        Normalize=Normalize,
    )

    return Tensor, FeatureNames, FeatureDictionary


def BuildConfigBTensor(Target, Reference, Normalize=True):
    """
    Config B:
    9 canales con MBMPPlus y realce dual B12/B11.
    """

    FeatureNames = [
        "B8A",
        "B11",
        "B12",
        "NDSWIRI",
        "RatioB12B11",
        "RatioB12B8A",
        "MBMP",
        "MBMPPlus",
        "DualEnhancementB12B11",
    ]

    Tensor, FeatureDictionary = BuildFeatureTensor(
        Target,
        Reference,
        FeatureNames,
        Normalize=Normalize,
    )

    return Tensor, FeatureNames, FeatureDictionary


def ValidateFeatureTensor(Tensor, ExpectedChannels):
    """
    Valida un tensor de características.
    """

    Validation = {
        "Shape": tuple(Tensor.shape),
        "ExpectedChannels": int(ExpectedChannels),
        "ObservedChannels": int(Tensor.shape[0]) if Tensor.ndim == 3 else None,
        "Height": int(Tensor.shape[1]) if Tensor.ndim == 3 else None,
        "Width": int(Tensor.shape[2]) if Tensor.ndim == 3 else None,
        "Dtype": str(Tensor.dtype),
        "HasNaN": bool(np.isnan(Tensor).any()),
        "HasInf": bool(np.isinf(Tensor).any()),
        "Min": float(np.nanmin(Tensor)),
        "Max": float(np.nanmax(Tensor)),
        "Mean": float(np.nanmean(Tensor)),
        "Std": float(np.nanstd(Tensor)),
        "IsValid": bool(
            Tensor.ndim == 3
            and Tensor.shape[0] == ExpectedChannels
            and not np.isnan(Tensor).any()
            and not np.isinf(Tensor).any()
        ),
    }

    return Validation


def SummarizeFeatureChannels(Tensor, FeatureNames, SampleId, ConfigName):
    """
    Crea resumen por canal.
    """

    Rows = []

    for Index, FeatureName in enumerate(FeatureNames):
        Channel = Tensor[Index]

        Rows.append(
            {
                "SampleId": SampleId,
                "Config": ConfigName,
                "ChannelIndex": Index,
                "FeatureName": FeatureName,
                "Min": float(np.nanmin(Channel)),
                "Max": float(np.nanmax(Channel)),
                "Mean": float(np.nanmean(Channel)),
                "Std": float(np.nanstd(Channel)),
                "HasNaN": bool(np.isnan(Channel).any()),
                "HasInf": bool(np.isinf(Channel).any()),
            }
        )

    return Rows