import html
import json
from pathlib import Path

import pandas as pd
import yaml


def ReadJson(PathLike):
    PathLike = Path(PathLike)
    with open(PathLike, "r", encoding="utf-8") as File:
        return json.load(File)


def ReadYaml(PathLike):
    PathLike = Path(PathLike)
    with open(PathLike, "r", encoding="utf-8") as File:
        return yaml.safe_load(File)


def SafeReadCsv(PathLike):
    PathLike = Path(PathLike)

    if not PathLike.exists():
        return None

    return pd.read_csv(PathLike)


def SafeReadJson(PathLike):
    PathLike = Path(PathLike)

    if not PathLike.exists():
        return None

    return ReadJson(PathLike)


def FormatNumber(Value, Digits=4):
    if Value is None:
        return ""

    try:
        return f"{float(Value):.{Digits}f}"
    except Exception:
        return str(Value)


def Escape(Value):
    return html.escape(str(Value))


def DataFrameToHtmlTable(Table, MaxRows=None, FloatDigits=4):
    if Table is None:
        return "<p><em>No disponible.</em></p>"

    if MaxRows is not None:
        Table = Table.head(MaxRows).copy()

    Rows = []

    Rows.append("<table>")
    Rows.append("<thead>")
    Rows.append("<tr>")

    for Column in Table.columns:
        Rows.append(f"<th>{Escape(Column)}</th>")

    Rows.append("</tr>")
    Rows.append("</thead>")
    Rows.append("<tbody>")

    for _, Row in Table.iterrows():
        Rows.append("<tr>")

        for Column in Table.columns:
            Value = Row[Column]

            if isinstance(Value, float):
                Text = FormatNumber(Value, FloatDigits)
            else:
                Text = Escape(Value)

            Rows.append(f"<td>{Text}</td>")

        Rows.append("</tr>")

    Rows.append("</tbody>")
    Rows.append("</table>")

    return "\n".join(Rows)


def DictToHtmlTable(Data, FloatDigits=4):
    if Data is None:
        return "<p><em>No disponible.</em></p>"

    Rows = []
    Rows.append("<table>")
    Rows.append("<thead><tr><th>Campo</th><th>Valor</th></tr></thead>")
    Rows.append("<tbody>")

    for Key, Value in Data.items():
        if isinstance(Value, float):
            Text = FormatNumber(Value, FloatDigits)
        else:
            Text = Escape(Value)

        Rows.append(f"<tr><td>{Escape(Key)}</td><td>{Text}</td></tr>")

    Rows.append("</tbody>")
    Rows.append("</table>")

    return "\n".join(Rows)


def GetRelativePath(PathLike, BaseDirectory):
    PathLike = Path(PathLike)
    BaseDirectory = Path(BaseDirectory)

    try:
        return PathLike.relative_to(BaseDirectory)
    except Exception:
        return PathLike


def ListFigureFiles(FigureDirectory, MaxFiles=12):
    FigureDirectory = Path(FigureDirectory)

    if not FigureDirectory.exists():
        return []

    Files = sorted(
        list(FigureDirectory.glob("*.png"))
        + list(FigureDirectory.glob("*.jpg"))
        + list(FigureDirectory.glob("*.jpeg"))
    )

    return Files[:MaxFiles]


def BuildImageGallery(Files, ReportDirectory, Title):
    if not Files:
        return "<p><em>No hay figuras disponibles.</em></p>"

    Blocks = [f"<h3>{Escape(Title)}</h3>", "<div class='gallery'>"]

    for FilePath in Files:
        Relative = GetRelativePath(FilePath, ReportDirectory)
        Blocks.append(
            "<figure>"
            f"<img src='{Escape(Relative)}' alt='{Escape(FilePath.name)}'>"
            f"<figcaption>{Escape(FilePath.name)}</figcaption>"
            "</figure>"
        )

    Blocks.append("</div>")

    return "\n".join(Blocks)


def BuildHtmlDocument(Title, Body):
    Css = """
    body {
        font-family: Arial, sans-serif;
        margin: 32px;
        color: #222;
        background: #fafafa;
        line-height: 1.45;
    }
    h1, h2, h3 {
        color: #1f2937;
    }
    h1 {
        border-bottom: 3px solid #1f2937;
        padding-bottom: 8px;
    }
    h2 {
        margin-top: 32px;
        border-bottom: 1px solid #d1d5db;
        padding-bottom: 4px;
    }
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 12px 0 24px 0;
        background: white;
        font-size: 13px;
    }
    th, td {
        border: 1px solid #d1d5db;
        padding: 6px 8px;
        text-align: left;
        vertical-align: top;
    }
    th {
        background: #e5e7eb;
        font-weight: 700;
    }
    tr:nth-child(even) {
        background: #f9fafb;
    }
    code {
        background: #eef2ff;
        padding: 2px 4px;
        border-radius: 4px;
    }
    pre {
        background: #111827;
        color: #f9fafb;
        padding: 12px;
        border-radius: 8px;
        overflow-x: auto;
    }
    .summary-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(280px, 1fr));
        gap: 16px;
    }
    .card {
        background: white;
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    .metric {
        font-size: 28px;
        font-weight: 700;
        color: #0f766e;
    }
    .small {
        color: #6b7280;
        font-size: 12px;
    }
    .gallery {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
        gap: 18px;
        margin-top: 12px;
    }
    figure {
        margin: 0;
        background: white;
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 10px;
    }
    figure img {
        width: 100%;
        height: auto;
        display: block;
        border-radius: 4px;
    }
    figcaption {
        margin-top: 8px;
        font-size: 12px;
        color: #4b5563;
        word-break: break-all;
    }
    .note {
        background: #fff7ed;
        border-left: 4px solid #f97316;
        padding: 12px;
        margin: 16px 0;
    }
    .ok {
        background: #ecfdf5;
        border-left: 4px solid #10b981;
        padding: 12px;
        margin: 16px 0;
    }
    """

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{Escape(Title)}</title>
<style>
{Css}
</style>
</head>
<body>
{Body}
</body>
</html>
"""