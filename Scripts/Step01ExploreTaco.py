import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ProjectRoot = Path(__file__).resolve().parents[1]
sys.path.append(str(ProjectRoot))

from Source.TacoIndex import LoadTacoFlattenedIndex


def LoadConfig(ConfigPath):
    with open(ConfigPath, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def SaveJson(Data, OutputPath):
    with open(OutputPath, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=4, ensure_ascii=False)


def FindColumns(Columns, Keywords):
    Matches = []

    for Column in Columns:
        Lower = str(Column).lower()
        if all(Key.lower() in Lower for Key in Keywords):
            Matches.append(Column)

    return Matches


def SummarizeColumn(DataFrame, Column, MaxValues=30):
    if Column not in DataFrame.columns:
        return {
            "Column": Column,
            "Exists": False,
        }

    Series = DataFrame[Column]

    Summary = {
        "Column": Column,
        "Exists": True,
        "Dtype": str(Series.dtype),
        "TotalRows": int(len(Series)),
        "NonNull": int(Series.notna().sum()),
        "Null": int(Series.isna().sum()),
    }

    if Series.dtype == "object" or str(Series.dtype) == "bool":
        Counts = Series.value_counts(dropna=False).head(MaxValues)
        Summary["TopValues"] = {
            str(Index): int(Value)
            for Index, Value in Counts.items()
        }
    else:
        Numeric = pd.to_numeric(Series, errors="coerce")
        Summary["Min"] = float(Numeric.min()) if Numeric.notna().any() else None
        Summary["Max"] = float(Numeric.max()) if Numeric.notna().any() else None
        Summary["Mean"] = float(Numeric.mean()) if Numeric.notna().any() else None
        Summary["TopValues"] = {
            str(Index): int(Value)
            for Index, Value in Series.value_counts(dropna=False).head(MaxValues).items()
        }

    return Summary


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True)
    Parser.add_argument("--run", required=True)
    Args = Parser.parse_args()

    Config = LoadConfig(Path(Args.config))
    RunDirectory = Path(Args.run)
    TablesDirectory = RunDirectory / "Tables"
    TablesDirectory.mkdir(parents=True, exist_ok=True)

    Dataset, FlattenedIndex, DatasetInfo = LoadTacoFlattenedIndex(
        Config["DataRoot"],
        Config["DatasetName"],
    )

    Columns = list(FlattenedIndex.columns)
    ExploreSample = FlattenedIndex.head(1000).copy()


    ColumnTable = pd.DataFrame(
        {
            "Column": Columns,
            "Dtype": [str(ExploreSample[Column].dtype) for Column in Columns],
            "NonNullSample": [int(ExploreSample[Column].notna().sum()) for Column in Columns],
            "NullSample": [int(ExploreSample[Column].isna().sum()) for Column in Columns],
        }
    )

    ColumnTable.to_csv(TablesDirectory / "TacoColumnsDetailed.csv", index=False)

    ColumnCandidates = {
        "SampleId": FindColumns(Columns, ["id"]),
        "Type": FindColumns(Columns, ["type"]),
        "Sector": FindColumns(Columns, ["detection", "sector"]),
        "IsPlume": FindColumns(Columns, ["detection", "isplume"]),
        "PercentageClear": FindColumns(Columns, ["quality", "percentage_clear"]),
        "Observability": FindColumns(Columns, ["quality", "observability"]),
        "PlumeGeometry": FindColumns(Columns, ["plume", "geometry"]),
        "WindU": FindColumns(Columns, ["meteo", "wind_u"]),
        "WindV": FindColumns(Columns, ["meteo", "wind_v"]),
        "WindSource": FindColumns(Columns, ["detection", "wind_source"]),
        "SolarZenith": FindColumns(Columns, ["satellite", "sza"]),
        "ViewZenith": FindColumns(Columns, ["satellite", "vza"]),
        "Split": FindColumns(Columns, ["split"]),
        "TensorShape": FindColumns(Columns, ["stac", "tensor_shape"]),
        "GeoTransform": FindColumns(Columns, ["stac", "geotransform"]),
        "Crs": FindColumns(Columns, ["stac", "crs"]),
    }

    CandidateRows = []

    for Concept, Matches in ColumnCandidates.items():
        CandidateRows.append(
            {
                "Concept": Concept,
                "DetectedColumns": " | ".join(map(str, Matches)),
                "Count": len(Matches),
            }
        )

    pd.DataFrame(CandidateRows).to_csv(
        TablesDirectory / "TacoDetectedColumnsExploration.csv",
        index=False,
    )

    PreferredColumns = {
        "SampleId": "l0:id" if "l0:id" in Columns else None,
        "Sector": "l0:detection:sector" if "l0:detection:sector" in Columns else None,
        "IsPlume": "l0:detection:isplume" if "l0:detection:isplume" in Columns else None,
        "PercentageClear": "l0:quality:percentage_clear" if "l0:quality:percentage_clear" in Columns else None,
        "Observability": "l0:quality:observability" if "l0:quality:observability" in Columns else None,
        "PlumeGeometry": "l0:plume:geometry" if "l0:plume:geometry" in Columns else None,
        "WindU": "l0:meteo:wind_u" if "l0:meteo:wind_u" in Columns else None,
        "WindV": "l0:meteo:wind_v" if "l0:meteo:wind_v" in Columns else None,
        "WindSource": "l0:detection:wind_source" if "l0:detection:wind_source" in Columns else None,
        "SolarZenith": "l0:satellite:sza" if "l0:satellite:sza" in Columns else None,
        "ViewZenith": "l0:satellite:vza" if "l0:satellite:vza" in Columns else None,
        "Split": "l0:split" if "l0:split" in Columns else None,
        "TensorShape": "l0:stac:tensor_shape" if "l0:stac:tensor_shape" in Columns else None,
        "GeoTransform": "l0:stac:geotransform" if "l0:stac:geotransform" in Columns else None,
        "Crs": "l0:stac:crs" if "l0:stac:crs" in Columns else None,
    }

    ExplorationSummary = {
        "DatasetInfo": {
            "DatasetPath": DatasetInfo["DatasetPath"],
            "TotalRows": DatasetInfo["TotalRows"],
            "TotalColumns": DatasetInfo["TotalColumns"],
        },
        "DetectedCandidates": ColumnCandidates,
        "PreferredColumns": PreferredColumns,
        "ColumnSummaries": {},
    }

    for Concept, Column in PreferredColumns.items():
        if Column is not None:
            ExplorationSummary["ColumnSummaries"][Concept] = SummarizeColumn(
                ExploreSample,
                Column,
            )

    SaveJson(ExplorationSummary, RunDirectory / "TacoExploration.json")

    print("[OK] Exploracion TACO completada")
    print(f"[OK] Filas: {len(FlattenedIndex)}")
    print(f"[OK] Columnas: {len(FlattenedIndex.columns)}")
    print(f"[OK] Resultados en: {TablesDirectory}")
    print("[OK] Archivo: TacoExploration.json")


if __name__ == "__main__":
    Main()