import pandas as pd
from sklearn.model_selection import train_test_split


def GetSampleIdColumn(SampleTable):
    """
    Selecciona la columna de ID de muestra.

    Para ds.data, la columna correcta es:
    - id
    """

    Preferred = [
        "id",
        "SampleId",
    ]

    for Column in Preferred:
        if Column in SampleTable.columns:
            return Column, SampleTable.copy()

    CandidateColumns = []

    for Column in SampleTable.columns:
        Lower = str(Column).lower()
        if Lower == "id" or Lower.endswith(":id") or "sample" in Lower:
            CandidateColumns.append(Column)

    if CandidateColumns:
        return CandidateColumns[0], SampleTable.copy()

    Table = SampleTable.copy()
    Table["SampleId"] = [f"Sample{Index:06d}" for Index in range(len(Table))]

    return "SampleId", Table


def CreateTrainValTestSplit(SampleTable, Config):
    """
    Crea particiones Train, Val y Test después de aplicar filtros.

    No se usa el split original del dataset como partición final,
    porque el proyecto reconstruye splits después de aplicar filtros.
    """

    Seed = int(Config.get("Seed", 42))

    SplitConfig = Config.get("Split", {})

    TrainRatio = float(SplitConfig.get("Train", 0.70))
    ValRatio = float(SplitConfig.get("Val", 0.15))
    TestRatio = float(SplitConfig.get("Test", 0.15))

    TotalRatio = TrainRatio + ValRatio + TestRatio

    if abs(TotalRatio - 1.0) > 1e-6:
        raise ValueError("Las proporciones Train, Val y Test deben sumar 1.0")

    if len(SampleTable) < 10:
        raise ValueError("No hay suficientes muestras para crear Train Val Test.")

    IdColumn, Table = GetSampleIdColumn(SampleTable)

    TrainTable, TempTable = train_test_split(
        Table,
        train_size=TrainRatio,
        random_state=Seed,
        shuffle=True,
    )

    RelativeValRatio = ValRatio / (ValRatio + TestRatio)

    ValTable, TestTable = train_test_split(
        TempTable,
        train_size=RelativeValRatio,
        random_state=Seed,
        shuffle=True,
    )

    TrainTable = TrainTable.copy()
    ValTable = ValTable.copy()
    TestTable = TestTable.copy()

    TrainTable["Split"] = "Train"
    ValTable["Split"] = "Val"
    TestTable["Split"] = "Test"

    SplitTable = pd.concat(
        [TrainTable, ValTable, TestTable],
        ignore_index=True,
    )

    SplitSummary = pd.DataFrame(
        [
            {
                "Split": "Train",
                "Count": len(TrainTable),
                "Percentage": round(100 * len(TrainTable) / len(SplitTable), 2),
            },
            {
                "Split": "Val",
                "Count": len(ValTable),
                "Percentage": round(100 * len(ValTable) / len(SplitTable), 2),
            },
            {
                "Split": "Test",
                "Count": len(TestTable),
                "Percentage": round(100 * len(TestTable) / len(SplitTable), 2),
            },
        ]
    )

    return SplitTable, SplitSummary, IdColumn


def SaveSplitIds(SplitTable, IdColumn, TablesDirectory):
    """
    Guarda los IDs de cada partición.
    """

    TablesDirectory.mkdir(parents=True, exist_ok=True)

    for SplitName in ["Train", "Val", "Test"]:
        OutputPath = TablesDirectory / f"{SplitName}Ids.csv"

        SplitIds = SplitTable.loc[
            SplitTable["Split"] == SplitName,
            [IdColumn],
        ].copy()

        SplitIds = SplitIds.rename(columns={IdColumn: "SampleId"})

        SplitIds.to_csv(OutputPath, index=False)