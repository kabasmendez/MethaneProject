from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


def FindSampleIndexById(SampleTable, SampleId):
    """
    Busca la posición entera de una muestra a partir de su id.

    SampleTable corresponde a ds.data convertido a pandas.
    """

    Matches = SampleTable.index[SampleTable["id"] == SampleId].tolist()

    if len(Matches) == 0:
        raise ValueError(f"No se encontró SampleId en ds.data: {SampleId}")

    return int(Matches[0])


def ReadTacoSampleByIndex(Dataset, Index):
    """
    Lee una muestra TACO usando el índice entero.

    Según el notebook de referencia, la forma correcta es:

        sample = ds.data.read(Index)

    y luego:

        sample.read("target")
        sample.read("reference")
        sample.read("plume")
        sample.read("ch4")
        sample.read("dem")
    """

    Sample = Dataset.data.read(Index)

    return Sample


def ReadRasterFromSample(Sample, AssetName, ReadAllBands=True):
    """
    Lee un raster asociado a una muestra.

    AssetName puede ser:
    - target
    - reference
    - plume
    - ch4
    - dem

    Devuelve:
    - Array numpy
    - Perfil rasterio
    - Ruta VSI o ruta interna usada por rasterio
    """

    AssetPath = Sample.read(AssetName)

    with rasterio.open(AssetPath) as Source:
        if ReadAllBands:
            Array = Source.read().astype(np.float32)
        else:
            Array = Source.read(1).astype(np.float32)

        Profile = Source.profile.copy()

    return Array, Profile, AssetPath


def ReadFullTacoSample(Dataset, SampleTable, SampleId):
    """
    Lee todos los productos principales de una muestra.

    Devuelve un diccionario con:
    - metadata
    - target
    - reference
    - plume
    - ch4
    - dem
    """

    Index = FindSampleIndexById(SampleTable, SampleId)
    Sample = ReadTacoSampleByIndex(Dataset, Index)

    Metadata = SampleTable.loc[Index].to_dict()

    Target, TargetProfile, TargetPath = ReadRasterFromSample(
        Sample,
        "target",
        ReadAllBands=True,
    )

    Reference, ReferenceProfile, ReferencePath = ReadRasterFromSample(
        Sample,
        "reference",
        ReadAllBands=True,
    )

    Plume, PlumeProfile, PlumePath = ReadRasterFromSample(
        Sample,
        "plume",
        ReadAllBands=False,
    )

    CH4, CH4Profile, CH4Path = ReadRasterFromSample(
        Sample,
        "ch4",
        ReadAllBands=False,
    )

    Dem, DemProfile, DemPath = ReadRasterFromSample(
        Sample,
        "dem",
        ReadAllBands=False,
    )

    Result = {
        "SampleId": SampleId,
        "Index": Index,
        "Metadata": Metadata,
        "Sample": Sample,
        "Target": Target,
        "Reference": Reference,
        "Plume": Plume,
        "CH4": CH4,
        "Dem": Dem,
        "Profiles": {
            "Target": TargetProfile,
            "Reference": ReferenceProfile,
            "Plume": PlumeProfile,
            "CH4": CH4Profile,
            "Dem": DemProfile,
        },
        "Paths": {
            "Target": TargetPath,
            "Reference": ReferencePath,
            "Plume": PlumePath,
            "CH4": CH4Path,
            "Dem": DemPath,
        },
    }

    return Result


def ValidateReadSample(SampleData):
    """
    Validación rápida de dimensiones y contenido.
    """

    Target = SampleData["Target"]
    Reference = SampleData["Reference"]
    Plume = SampleData["Plume"]
    CH4 = SampleData["CH4"]

    Validation = {
        "SampleId": SampleData["SampleId"],
        "TargetShape": tuple(Target.shape),
        "ReferenceShape": tuple(Reference.shape),
        "PlumeShape": tuple(Plume.shape),
        "CH4Shape": tuple(CH4.shape),
        "TargetFinite": bool(np.isfinite(Target).any()),
        "ReferenceFinite": bool(np.isfinite(Reference).any()),
        "PlumePixels": int(np.nansum(Plume > 0)),
        "CH4Finite": bool(np.isfinite(CH4).any()),
    }

    return Validation