import argparse
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml


def LoadConfig(ConfigPath):
    ConfigPath = Path(ConfigPath)
    if not ConfigPath.exists():
        raise FileNotFoundError(f"No existe el archivo de configuracion: {ConfigPath}")

    with open(ConfigPath, "r", encoding="utf-8") as File:
        Config = yaml.safe_load(File)

    return Config


def GetTimestamp():
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def CreateRunDirectory(Config):
    Timestamp = GetTimestamp()
    ExperimentName = Config.get("ExperimentName", "Experiment")
    OutputRoot = Path(Config["OutputRoot"])

    RunName = f"{Timestamp}{ExperimentName}"
    RunDirectory = OutputRoot / RunName

    Subdirectories = [
        RunDirectory,
        RunDirectory / "Logs",
        RunDirectory / "Tables",
        RunDirectory / "Figures",
        RunDirectory / "Reports",
        RunDirectory / "Checkpoints",
        RunDirectory / "Metrics",
    ]

    for Directory in Subdirectories:
        Directory.mkdir(parents=True, exist_ok=True)

    return RunDirectory, RunName


def SaveYaml(Data, PathOut):
    with open(PathOut, "w", encoding="utf-8") as File:
        yaml.safe_dump(Data, File, sort_keys=False, allow_unicode=True)


def SaveJson(Data, PathOut):
    with open(PathOut, "w", encoding="utf-8") as File:
        json.dump(Data, File, indent=4, ensure_ascii=False)


def CheckOptionalPackage(PackageName):
    try:
        __import__(PackageName)
        return True
    except Exception:
        return False


def BuildAuditInfo(Config, RunName, RunDirectory):
    AuditInfo = {
        "RunName": RunName,
        "RunDirectory": str(RunDirectory),
        "CreatedAt": datetime.now().isoformat(),
        "Python": sys.version,
        "Platform": platform.platform(),
        "ProjectName": Config.get("ProjectName"),
        "ExperimentName": Config.get("ExperimentName"),
        "FeatureConfig": Config.get("FeatureConfig"),
        "DataRoot": Config.get("DataRoot"),
        "DatasetName": Config.get("DatasetName"),
        "OutputRoot": Config.get("OutputRoot"),
        "Packages": {
            "yaml": True,
            "numpy": CheckOptionalPackage("numpy"),
            "pandas": CheckOptionalPackage("pandas"),
            "torch": CheckOptionalPackage("torch"),
            "rasterio": CheckOptionalPackage("rasterio"),
            "tacoreader": CheckOptionalPackage("tacoreader"),
        },
    }

    if AuditInfo["Packages"]["torch"]:
        import torch

        AuditInfo["Torch"] = {
            "Version": torch.__version__,
            "CudaAvailable": torch.cuda.is_available(),
            "CudaVersion": torch.version.cuda,
            "GpuCount": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "GpuNames": [
                torch.cuda.get_device_name(Index)
                for Index in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else [],
        }

    return AuditInfo


def WriteLog(RunDirectory, Message):
    LogPath = RunDirectory / "Logs" / "Execution.log"
    Time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LogPath, "a", encoding="utf-8") as File:
        File.write(f"[{Time}] {Message}\n")


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--config", required=True, help="Ruta al archivo YAML de configuracion")
    Args = Parser.parse_args()

    ConfigPath = Path(Args.config)

    Config = LoadConfig(ConfigPath)
    RunDirectory, RunName = CreateRunDirectory(Config)

    SaveYaml(Config, RunDirectory / "ConfigUsed.yaml")

    AuditInfo = BuildAuditInfo(Config, RunName, RunDirectory)
    SaveJson(AuditInfo, RunDirectory / "AuditInfo.json")

    WriteLog(RunDirectory, "Configuracion de auditoria creada correctamente")
    WriteLog(RunDirectory, f"Archivo de configuracion usado: {ConfigPath}")
    WriteLog(RunDirectory, f"Carpeta de ejecucion: {RunDirectory}")

    print(f"[OK] Configuracion cargada: {ConfigPath}")
    print(f"[OK] Carpeta de ejecucion creada: {RunDirectory}")
    print(f"[OK] Auditoria inicial guardada")


if __name__ == "__main__":
    Main()