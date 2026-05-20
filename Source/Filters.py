import pandas as pd


def DetectFilterColumns(SampleTable):
    """
    Detecta columnas reales dentro de ds.data.

    En MethaneSET-S2-Finetune, las columnas esperadas son:
    - id
    - detection:sector
    - detection:isplume
    - quality:percentage_clear
    - quality:observability
    - plume:geometry
    - meteo:wind_u
    - meteo:wind_v
    - detection:wind_source
    - satellite:sza
    - satellite:vza
    - split
    - stac:crs
    - stac:geotransform
    - stac:tensor_shape
    """

    ExpectedColumns = {
        "SampleId": "id",
        "Sector": "detection:sector",
        "IsPlume": "detection:isplume",
        "PercentageClear": "quality:percentage_clear",
        "Observability": "quality:observability",
        "PlumeGeometry": "plume:geometry",
        "WindU": "meteo:wind_u",
        "WindV": "meteo:wind_v",
        "WindSource": "detection:wind_source",
        "SolarZenith": "satellite:sza",
        "ViewZenith": "satellite:vza",
        "OriginalSplit": "split",
        "Crs": "stac:crs",
        "GeoTransform": "stac:geotransform",
        "TensorShape": "stac:tensor_shape",
        "HasDem": "HasDem",
        "HasPlume": "HasPlume",
        "HasCH4": "HasCH4",
        "HasReference": "HasReference",
        "HasTarget": "HasTarget",
    }

    Rows = []
    DetectedColumns = {}

    for Concept, Column in ExpectedColumns.items():
        Exists = Column in SampleTable.columns
        DetectedColumns[Concept] = Column if Exists else None

        Rows.append(
            {
                "Concept": Concept,
                "DetectedColumn": Column if Exists else "",
                "Exists": Exists,
            }
        )

    DetectedColumnsTable = pd.DataFrame(Rows)

    return DetectedColumnsTable, DetectedColumns


def AddFilterReport(Report, Filter, Column, Before, After, Applied, Comment):
    Report.append(
        {
            "Filter": Filter,
            "Column": Column,
            "Before": int(Before),
            "After": int(After),
            "Removed": int(Before - After),
            "Applied": bool(Applied),
            "Comment": Comment,
        }
    )


def NormalizeTextSeries(Series):
    return Series.astype(str).str.strip().str.lower()


def ApplyMandatoryFilters(SampleTable, DetectedColumns, Config):
    """
    Aplica filtros obligatorios sobre una tabla de muestras ds.data enriquecida.

    Filtros del proyecto:
    1. Sector Oil and Gas
    2. Percentage clear >= 90 si MaxCloudPercentage = 10
    3. Observability == clear
    4. IsPlume == True
    5. PlumeGeometry no nulo
    6. HasTarget == True
    7. HasReference == True
    8. HasPlume == True
    """

    Filtered = SampleTable.copy()
    Report = []

    FiltersConfig = Config.get("Filters", {})

    SectorExpected = str(FiltersConfig.get("Sector", "Oil and Gas"))
    MaxCloudPercentage = float(FiltersConfig.get("MaxCloudPercentage", 10))
    MinPercentageClear = 100.0 - MaxCloudPercentage

    RequireObservable = bool(FiltersConfig.get("RequireObservable", True))
    RequireGeometry = bool(FiltersConfig.get("RequireGeometry", True))
    RequirePlumeOnly = bool(FiltersConfig.get("RequirePlumeOnly", True))

    InitialCount = len(Filtered)

    AddFilterReport(
        Report,
        "InitialSamples",
        None,
        InitialCount,
        InitialCount,
        True,
        "Tabla inicial de muestras ds.data enriquecida con productos",
    )

    # 1. Sector
    Column = DetectedColumns.get("Sector")

    if Column and Column in Filtered.columns:
        Before = len(Filtered)
        Values = NormalizeTextSeries(Filtered[Column])
        SectorNormalized = SectorExpected.lower()

        Filtered = Filtered[Values == SectorNormalized]

        After = len(Filtered)

        AddFilterReport(
            Report,
            "Sector",
            Column,
            Before,
            After,
            True,
            f"Sector == {SectorExpected}",
        )
    else:
        AddFilterReport(
            Report,
            "Sector",
            Column,
            len(Filtered),
            len(Filtered),
            False,
            "No se encontro columna de sector",
        )

    # 2. Percentage clear
    Column = DetectedColumns.get("PercentageClear")

    if Column and Column in Filtered.columns:
        Before = len(Filtered)
        PercentageClear = pd.to_numeric(Filtered[Column], errors="coerce")

        Filtered = Filtered[PercentageClear >= MinPercentageClear]

        After = len(Filtered)

        AddFilterReport(
            Report,
            "PercentageClear",
            Column,
            Before,
            After,
            True,
            f"quality:percentage_clear >= {MinPercentageClear}",
        )
    else:
        AddFilterReport(
            Report,
            "PercentageClear",
            Column,
            len(Filtered),
            len(Filtered),
            False,
            "No se encontro columna quality:percentage_clear",
        )

    # 3. Observability
    Column = DetectedColumns.get("Observability")

    if RequireObservable and Column and Column in Filtered.columns:
        Before = len(Filtered)
        Values = NormalizeTextSeries(Filtered[Column])

        Filtered = Filtered[Values == "clear"]

        After = len(Filtered)

        AddFilterReport(
            Report,
            "Observability",
            Column,
            Before,
            After,
            True,
            "quality:observability == clear",
        )
    else:
        AddFilterReport(
            Report,
            "Observability",
            Column,
            len(Filtered),
            len(Filtered),
            False,
            "Filtro no aplicado o columna no encontrada",
        )

    # 4. IsPlume
    Column = DetectedColumns.get("IsPlume")

    if RequirePlumeOnly and Column and Column in Filtered.columns:
        Before = len(Filtered)

        Filtered = Filtered[Filtered[Column].astype(bool)]

        After = len(Filtered)

        AddFilterReport(
            Report,
            "IsPlume",
            Column,
            Before,
            After,
            True,
            "detection:isplume == True",
        )
    else:
        AddFilterReport(
            Report,
            "IsPlume",
            Column,
            len(Filtered),
            len(Filtered),
            False,
            "Filtro no aplicado o columna no encontrada",
        )

    # 5. Plume geometry
    Column = DetectedColumns.get("PlumeGeometry")

    if RequireGeometry and Column and Column in Filtered.columns:
        Before = len(Filtered)

        Filtered = Filtered[Filtered[Column].notna()]

        After = len(Filtered)

        AddFilterReport(
            Report,
            "PlumeGeometry",
            Column,
            Before,
            After,
            True,
            "plume:geometry no nulo",
        )
    else:
        AddFilterReport(
            Report,
            "PlumeGeometry",
            Column,
            len(Filtered),
            len(Filtered),
            False,
            "Filtro no aplicado o columna no encontrada",
        )

    # 6. Required products
    RequiredProductFlags = [
        ("HasTarget", "Producto target requerido"),
        ("HasReference", "Producto reference requerido"),
        ("HasPlume", "Producto plume requerido como ground truth"),
    ]

    for Column, Comment in RequiredProductFlags:
        if Column in Filtered.columns:
            Before = len(Filtered)

            Filtered = Filtered[Filtered[Column].astype(bool)]

            After = len(Filtered)

            AddFilterReport(
                Report,
                Column,
                Column,
                Before,
                After,
                True,
                Comment,
            )
        else:
            AddFilterReport(
                Report,
                Column,
                Column,
                len(Filtered),
                len(Filtered),
                False,
                f"No se encontro columna {Column}",
            )

    FilterReport = pd.DataFrame(Report)

    return Filtered, FilterReport