"""
Data loading utilities for FL framework.

Supports:
- Local CSV files
- Google Sheets (public or with share link)
- Remote CSV URLs
"""
from __future__ import annotations

import logging
import re
from typing import Optional
from urllib.parse import urlparse

import pandas as pd

logger = logging.getLogger(__name__)


def is_google_sheets_url(url: str) -> bool:
    """Check if a URL is a Google Sheets link."""
    return "docs.google.com/spreadsheets" in url


def convert_sheets_url_to_csv(url: str, gid: int = 0) -> str:
    """
    Convert Google Sheets sharing URL to CSV export URL.
    
    Parameters
    ----------
    url : Google Sheets URL (edit or view link)
    gid : Sheet ID (0 for first sheet, check URL for multi-sheet docs)
    
    Returns
    -------
    Direct CSV export URL
    
    Examples
    --------
    >>> url = "https://docs.google.com/spreadsheets/d/ABC123/edit?usp=sharing"
    >>> convert_sheets_url_to_csv(url)
    'https://docs.google.com/spreadsheets/d/ABC123/export?format=csv&gid=0'
    """
    # Extract sheet ID from various Google Sheets URL formats
    pattern = r'/spreadsheets/d/([a-zA-Z0-9-_]+)'
    match = re.search(pattern, url)
    
    if not match:
        raise ValueError(f"Could not extract sheet ID from URL: {url}")
    
    sheet_id = match.group(1)
    
    # Check if gid is specified in the original URL
    gid_match = re.search(r'[#&]gid=(\d+)', url)
    if gid_match:
        gid = int(gid_match.group(1))
    
    export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    logger.debug(f"Converted Google Sheets URL: {export_url}")
    return export_url


def load_dataframe(
    source: str,
    *,
    sheet_gid: int = 0,
    csv_kwargs: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Load a pandas DataFrame from various sources.
    
    Automatically detects and handles:
    - Local file paths (CSV)
    - Google Sheets URLs
    - Remote CSV URLs
    
    Parameters
    ----------
    source : File path, Google Sheets URL, or remote CSV URL
    sheet_gid : For Google Sheets with multiple sheets, specify the sheet ID (default: 0)
    csv_kwargs : Additional kwargs passed to pd.read_csv()
    
    Returns
    -------
    DataFrame
    
    Examples
    --------
    # Local file
    >>> df = load_dataframe("data/training.csv")
    
    # Google Sheets
    >>> url = "https://docs.google.com/spreadsheets/d/12Yd07ibYfk1G1a_EiwU6lZfL0ILAqUTMBUh5YP8vzEY/edit?usp=sharing"
    >>> df = load_dataframe(url)
    
    # Remote CSV
    >>> df = load_dataframe("https://example.com/data.csv")
    """
    csv_kwargs = csv_kwargs or {}
    
    # Google Sheets
    if is_google_sheets_url(source):
        logger.info(f"Loading data from Google Sheets: {source[:60]}...")
        csv_url = convert_sheets_url_to_csv(source, gid=sheet_gid)
        try:
            df = pd.read_csv(csv_url, **csv_kwargs)
            logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from Google Sheets")
            return df
        except Exception as e:
            raise ValueError(
                f"Failed to load Google Sheets. Make sure the sheet is publicly accessible "
                f"or 'Anyone with the link' can view. Error: {e}"
            )
    
    # Remote URL (not Google Sheets)
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        logger.info(f"Loading data from remote URL: {source}")
        df = pd.read_csv(source, **csv_kwargs)
        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from remote URL")
        return df
    
    # Local file
    logger.info(f"Loading data from local file: {source}")
    df = pd.read_csv(source, **csv_kwargs)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from local file")
    return df
