import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from Source.ReadTacoSample import ReadFullTacoSample
from Source.FeatureEngineering import (
    BuildConfigATensor,
    BuildConfigBTensor,
)


class MethaneSegmentationDataset(Dataset):
    """
    Dataset PyTorch para segmentación de plumas de metano.

    Cada muestra devuelve:
    - X: tensor de entrada Config A o Config B
    - Y: máscara plume binaria
    - Metadata: diccionario mínimo para auditoría
    """

    def __init__(
        self,
        TacoDataset,
        SampleTable,
        SplitTable,
        FeatureConfig="ConfigA",
        Normalize=True,
        ReturnMetadata=True,
    ):
        self.TacoDataset = TacoDataset
        self.SampleTable = SampleTable
        self.SplitTable = SplitTable.reset_index(drop=True).copy()
        self.FeatureConfig = FeatureConfig
        self.Normalize = Normalize
        self.ReturnMetadata = ReturnMetadata

        if "id" not in self.SplitTable.columns:
            raise ValueError("SplitTable debe contener columna 'id'.")

        if FeatureConfig not in ["ConfigA", "ConfigB"]:
            raise ValueError("FeatureConfig debe ser 'ConfigA' o 'ConfigB'.")

    def __len__(self):
        return len(self.SplitTable)

    def __getitem__(self, Index):
        Row = self.SplitTable.iloc[Index]
        SampleId = str(Row["id"])

        SampleData = ReadFullTacoSample(
            self.TacoDataset,
            self.SampleTable,
            SampleId,
        )

        Target = SampleData["Target"]
        Reference = SampleData["Reference"]
        Plume = SampleData["Plume"]

        if self.FeatureConfig == "ConfigA":
            X, FeatureNames, _ = BuildConfigATensor(
                Target,
                Reference,
                Normalize=self.Normalize,
            )
        else:
            X, FeatureNames, _ = BuildConfigBTensor(
                Target,
                Reference,
                Normalize=self.Normalize,
            )

        Y = (Plume > 0).astype(np.float32)
        Y = np.expand_dims(Y, axis=0)

        XTensor = torch.from_numpy(X.astype(np.float32))
        YTensor = torch.from_numpy(Y.astype(np.float32))

        Metadata = {
            "SampleId": SampleId,
            "FeatureConfig": self.FeatureConfig,
            "FeatureNames": FeatureNames,
            "Country": Row.get("site:country", None),
            "LocationName": Row.get("site:location_name", None),
            "CaseStudy": Row.get("detection:case_study", None),
            "OriginalSplit": Row.get("split", None),
            "CurrentSplit": Row.get("Split", None),
            "PercentageClear": Row.get("quality:percentage_clear", None),
            "Observability": Row.get("quality:observability", None),
            "WindU": Row.get("meteo:wind_u", None),
            "WindV": Row.get("meteo:wind_v", None),
            "SolarZenith": Row.get("satellite:sza", None),
            "ViewZenith": Row.get("satellite:vza", None),
            "PlumePixels": int(Y.sum()),
        }

        if self.ReturnMetadata:
            return XTensor, YTensor, Metadata

        return XTensor, YTensor


def LoadSplitTable(TablesDirectory, SplitName=None):
    """
    Carga SplitSampleIndex.csv y opcionalmente filtra Train, Val o Test.
    """

    SplitPath = TablesDirectory / "SplitSampleIndex.csv"

    if not SplitPath.exists():
        raise FileNotFoundError(
            f"No existe {SplitPath}. Ejecuta primero Step01BuildDatasetIndex.py"
        )

    SplitTable = pd.read_csv(SplitPath)

    if SplitName is not None:
        if "Split" not in SplitTable.columns:
            raise ValueError("SplitSampleIndex.csv no contiene columna 'Split'.")

        SplitTable = SplitTable[SplitTable["Split"] == SplitName].copy()

    return SplitTable.reset_index(drop=True)


def CreateMethaneDatasets(
    TacoDataset,
    SampleTable,
    TablesDirectory,
    FeatureConfig="ConfigA",
    Normalize=True,
):
    """
    Crea datasets Train, Val y Test.
    """

    TrainTable = LoadSplitTable(TablesDirectory, "Train")
    ValTable = LoadSplitTable(TablesDirectory, "Val")
    TestTable = LoadSplitTable(TablesDirectory, "Test")

    TrainDataset = MethaneSegmentationDataset(
        TacoDataset,
        SampleTable,
        TrainTable,
        FeatureConfig=FeatureConfig,
        Normalize=Normalize,
        ReturnMetadata=True,
    )

    ValDataset = MethaneSegmentationDataset(
        TacoDataset,
        SampleTable,
        ValTable,
        FeatureConfig=FeatureConfig,
        Normalize=Normalize,
        ReturnMetadata=True,
    )

    TestDataset = MethaneSegmentationDataset(
        TacoDataset,
        SampleTable,
        TestTable,
        FeatureConfig=FeatureConfig,
        Normalize=Normalize,
        ReturnMetadata=True,
    )

    return TrainDataset, ValDataset, TestDataset