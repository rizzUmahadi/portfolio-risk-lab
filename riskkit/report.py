"""Export results to a multi-sheet Excel workbook."""

from __future__ import annotations

import io

import pandas as pd


def to_excel(sheets: dict[str, pd.DataFrame | pd.Series]) -> bytes:
    """Write each DataFrame to its own sheet and return the file as bytes."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            if df is None:
                continue
            frame = df.to_frame() if isinstance(df, pd.Series) else df
            frame.to_excel(xw, sheet_name=name[:31])
            ws = xw.sheets[name[:31]]
            for col in ws.columns:  # rough auto-width
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
    return buf.getvalue()
