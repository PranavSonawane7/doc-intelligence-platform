"""
CSV/Excel Parser

Extracts content from CSV and Excel files using pandas.

Features:
- CSV parsing with auto-delimiter detection
- Excel support (.xlsx, .xls)
- Column statistics
- Data preview
"""

import time
from typing import List, Dict, Any, Optional
import io

import pandas as pd

from etl.parsers.base import BaseParser, ParsedDocument, PageContent


class CSVParser(BaseParser):
    """
    Parser for CSV and Excel files.
    
    Uses pandas for robust handling of:
    - Various delimiters (comma, tab, semicolon)
    - Multiple sheets (Excel)
    - Data type inference
    """
    
    supported_extensions = [".csv", ".xlsx", ".xls"]
    
    async def parse(self, content: bytes, filename: str) -> ParsedDocument:
        """
        Parse CSV/Excel file and extract content.
        
        Args:
            content: File bytes
            filename: Original filename
            
        Returns:
            ParsedDocument with formatted table content and metadata
        """
        start_time = time.time()
        
        file_ext = filename.lower().split('.')[-1]
        
        if file_ext == "csv":
            df = self._read_csv(content)
            sheets = {"Sheet1": df}
        else:
            sheets = self._read_excel(content)
        
        # Build text representation
        text_parts = []
        pages = []
        
        for sheet_name, df in sheets.items():
            # Create text representation of the data
            sheet_text = self._dataframe_to_text(df, sheet_name)
            text_parts.append(sheet_text)
            
            pages.append(PageContent(
                page_number=len(pages) + 1,
                content=sheet_text,
                metadata={
                    "sheet_name": sheet_name,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "column_names": list(df.columns)
                }
            ))
        
        full_text = "\n\n".join(text_parts)
        
        # Calculate statistics
        total_rows = sum(len(df) for df in sheets.values())
        total_cols = max(len(df.columns) for df in sheets.values())
        
        parse_time = int((time.time() - start_time) * 1000)
        
        return ParsedDocument(
            full_text=full_text,
            pages=pages,
            filename=filename,
            file_type=file_ext,
            file_size=len(content),
            page_count=len(sheets),
            metadata={
                "total_rows": total_rows,
                "total_columns": total_cols,
                "sheet_count": len(sheets),
                "sheet_names": list(sheets.keys()),
                "column_stats": self._get_column_stats(list(sheets.values())[0])
            },
            parse_time_ms=parse_time
        )
    
    def _read_csv(self, content: bytes) -> pd.DataFrame:
        """Read CSV with auto-detection of delimiter."""
        # Try common delimiters
        for delimiter in [',', ';', '\t', '|']:
            try:
                df = pd.read_csv(
                    io.BytesIO(content),
                    delimiter=delimiter,
                    encoding='utf-8',
                    on_bad_lines='skip'
                )
                if len(df.columns) > 1:
                    return df
            except Exception:
                continue
        
        # Fallback to comma delimiter
        return pd.read_csv(
            io.BytesIO(content),
            encoding='utf-8',
            on_bad_lines='skip'
        )
    
    def _read_excel(self, content: bytes) -> Dict[str, pd.DataFrame]:
        """Read Excel file with all sheets."""
        excel_file = pd.ExcelFile(io.BytesIO(content))
        sheets = {}
        
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(excel_file, sheet_name=sheet_name)
            sheets[sheet_name] = df
        
        return sheets
    
    def _dataframe_to_text(self, df: pd.DataFrame, sheet_name: str = "") -> str:
        """
        Convert DataFrame to readable text format.
        
        Creates a formatted table representation with:
        - Column headers
        - Data rows (limited for large datasets)
        - Summary statistics
        """
        lines = []
        
        if sheet_name:
            lines.append(f"=== {sheet_name} ===\n")
        
        # Column headers
        lines.append("Columns: " + ", ".join(df.columns.astype(str)))
        lines.append(f"Rows: {len(df)}\n")
        
        # Data preview (first 100 rows max)
        preview_rows = min(100, len(df))
        lines.append("Data:")
        
        for idx, row in df.head(preview_rows).iterrows():
            row_text = " | ".join(str(v)[:100] for v in row.values)
            lines.append(f"  {row_text}")
        
        if len(df) > preview_rows:
            lines.append(f"  ... and {len(df) - preview_rows} more rows")
        
        return "\n".join(lines)
    
    def _get_column_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get basic statistics for DataFrame columns."""
        stats = {}
        
        for col in df.columns:
            col_stats = {
                "dtype": str(df[col].dtype),
                "null_count": int(df[col].isnull().sum()),
                "unique_count": int(df[col].nunique())
            }
            
            # Numeric stats
            if pd.api.types.is_numeric_dtype(df[col]):
                col_stats.update({
                    "min": float(df[col].min()) if not df[col].isnull().all() else None,
                    "max": float(df[col].max()) if not df[col].isnull().all() else None,
                    "mean": float(df[col].mean()) if not df[col].isnull().all() else None
                })
            
            stats[str(col)] = col_stats
        
        return stats
    
    async def get_dataframe(self, content: bytes, filename: str) -> pd.DataFrame:
        """
        Get raw DataFrame for further processing.
        
        Useful for anomaly detection and data analysis.
        """
        file_ext = filename.lower().split('.')[-1]
        
        if file_ext == "csv":
            return self._read_csv(content)
        else:
            sheets = self._read_excel(content)
            # Return first sheet
            return list(sheets.values())[0]
