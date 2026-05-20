from pathlib import Path

import pandas as pd


def TacoToPandas(TacoObject):
    """
    Convierte objetos de tacoreader a pandas.DataFrame.

    tacoreader puede devolver objetos tipo TacoDataFramePandas, que tienen
    comportamiento similar a pandas, pero no necesariamente soportan .copy()
    ni pd.DataFrame(objeto) directamente.
    """

    if isinstance(TacoObject, pd.DataFrame):
        return TacoObject.copy()

    # Caso 1: método explícito de conversión
    for MethodName in ["to_pandas", "to_pandas_dataframe", "to_dataframe", "to_df"]:
        if hasattr(TacoObject, MethodName):
            Method = getattr(TacoObject, MethodName)
            Result = Method()
            if isinstance(Result, pd.DataFrame):
                return Result.copy()

    # Caso 2: atributo interno que ya sea DataFrame
    for AttributeName in ["df", "_df", "data", "_data"]:
        if hasattr(TacoObject, AttributeName):
            Result = getattr(TacoObject, AttributeName)
            if isinstance(Result, pd.DataFrame):
                return Result.copy()

    # Caso 3: objeto con columns y acceso por columna
    if hasattr(TacoObject, "columns"):
        Columns = list(TacoObject.columns)
        Data = {}

        for Column in Columns:
            try:
                Data[Column] = list(TacoObject[Column])
            except Exception:
                pass

        if len(Data) > 0:
            return pd.DataFrame(Data)

    # Caso 4: objeto con iloc
    if hasattr(TacoObject, "iloc"):
        try:
            Result = TacoObject.iloc[:]
            if isinstance(Result, pd.DataFrame):
                return Result.copy()
        except Exception:
            pass

    raise TypeError(
        f"No fue posible convertir el objeto TACO a pandas.DataFrame. Tipo recibido: {type(TacoObject)}"
    )


def LoadTacoDataset(DataRoot, DatasetName):
    """
    Carga el dataset TACO desde la ruta local del servidor.

    En este proyecto:
    - ds.data contiene una fila por muestra.
    - ds.flatten() contiene los productos asociados a cada muestra.
    """

    import tacoreader

    DatasetPath = Path(DataRoot) / DatasetName

    if not DatasetPath.exists():
        raise FileNotFoundError(f"No existe la ruta del dataset TACO: {DatasetPath}")

    tacoreader.use("pandas")

    Dataset = tacoreader.load(str(DatasetPath))

    DatasetInfo = {
        "DataRoot": str(DataRoot),
        "DatasetName": DatasetName,
        "DatasetPath": str(DatasetPath),
    }

    return Dataset, DatasetInfo


def GetTacoSampleTable(Dataset):
    """
    Devuelve la tabla principal de muestras.

    Esta es la tabla correcta para filtros y splits.
    Cada fila corresponde a una muestra/evento.
    """

    SampleTable = TacoToPandas(Dataset.data)

    return SampleTable


def GetTacoFlattenedTable(Dataset):
    """
    Devuelve la tabla plana auxiliar de TACO.

    Esta tabla NO debe usarse directamente para entrenar,
    porque contiene productos asociados a cada muestra.

    Sirve para identificar:
    - dem
    - plume
    - ch4
    - reference
    - target
    """

    FlattenedTable = TacoToPandas(Dataset.flatten())

    return FlattenedTable


def GetTacoProductTable(FlattenedTable):
    """
    Construye una tabla de productos por muestra a partir de ds.flatten().

    Esperado:
    - l0:id  = id de la muestra
    - l1:id  = producto: dem, plume, ch4, reference, target
    - l1:type = FILE
    """

    RequiredColumns = ["l0:id", "l1:id", "l1:type"]

    MissingColumns = [
        Column for Column in RequiredColumns
        if Column not in FlattenedTable.columns
    ]

    if MissingColumns:
        raise ValueError(
            f"No se encontraron columnas requeridas en flatten(): {MissingColumns}"
        )

    ProductTable = (
        FlattenedTable[RequiredColumns]
        .drop_duplicates()
        .sort_values(["l0:id", "l1:id"])
        .reset_index(drop=True)
    )

    return ProductTable


def GetTacoProductPresence(ProductTable):
    """
    Resume qué productos tiene cada muestra.

    Crea banderas:
    - HasDem
    - HasPlume
    - HasCH4
    - HasReference
    - HasTarget
    """

    ProductPresence = (
        ProductTable
        .groupby("l0:id")["l1:id"]
        .apply(lambda Values: sorted(set(Values.dropna())))
        .reset_index(name="Products")
    )

    ProductPresence["HasDem"] = ProductPresence["Products"].apply(
        lambda Products: "dem" in Products
    )

    ProductPresence["HasPlume"] = ProductPresence["Products"].apply(
        lambda Products: "plume" in Products
    )

    ProductPresence["HasCH4"] = ProductPresence["Products"].apply(
        lambda Products: "ch4" in Products
    )

    ProductPresence["HasReference"] = ProductPresence["Products"].apply(
        lambda Products: "reference" in Products
    )

    ProductPresence["HasTarget"] = ProductPresence["Products"].apply(
        lambda Products: "target" in Products
    )

    ProductPresence["ProductCount"] = ProductPresence["Products"].apply(len)

    return ProductPresence


def MergeSampleTableWithProductPresence(SampleTable, ProductPresence):
    """
    Une la tabla de muestras ds.data con la disponibilidad de productos.

    SampleTable usa:
    - id

    ProductPresence usa:
    - l0:id

    Se hace:
    SampleTable.id == ProductPresence.l0:id
    """

    if "id" not in SampleTable.columns:
        raise ValueError("SampleTable no contiene la columna 'id'.")

    if "l0:id" not in ProductPresence.columns:
        raise ValueError("ProductPresence no contiene la columna 'l0:id'.")

    MergedTable = SampleTable.merge(
        ProductPresence,
        left_on="id",
        right_on="l0:id",
        how="left",
    )

    ProductColumns = [
        "HasDem",
        "HasPlume",
        "HasCH4",
        "HasReference",
        "HasTarget",
    ]

    for Column in ProductColumns:
        if Column in MergedTable.columns:
            MergedTable[Column] = MergedTable[Column].fillna(False).astype(bool)

    if "ProductCount" in MergedTable.columns:
        MergedTable["ProductCount"] = MergedTable["ProductCount"].fillna(0).astype(int)

    return MergedTable


def SummarizeColumns(DataFrame):
    """
    Genera resumen simple de columnas.
    """

    Rows = []

    for Column in DataFrame.columns:
        Rows.append(
            {
                "Column": Column,
                "Dtype": str(DataFrame[Column].dtype),
                "NonNull": int(DataFrame[Column].notna().sum()),
                "Null": int(DataFrame[Column].isna().sum()),
            }
        )

    return pd.DataFrame(Rows)


def SummarizeProductPresence(ProductPresence):
    """
    Resume disponibilidad de productos.
    """

    ProductColumns = [
        "HasDem",
        "HasPlume",
        "HasCH4",
        "HasReference",
        "HasTarget",
    ]

    Rows = []

    for Column in ProductColumns:
        if Column in ProductPresence.columns:
            Rows.append(
                {
                    "ProductFlag": Column,
                    "AvailableCount": int(ProductPresence[Column].sum()),
                    "TotalSamples": int(len(ProductPresence)),
                }
            )

    return pd.DataFrame(Rows)