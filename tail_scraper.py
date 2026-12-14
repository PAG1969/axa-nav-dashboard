import json
from pathlib import Path
from datetime import date
import pandas as pd
import requests
from bs4 import BeautifulSoup

CACHE_DIR = Path("holdings_cache")
ALIAS_MAP_PATH = Path("name_to_ticker.json")

DEFAULT_ALIASES = {
    "JFROG LTD": "FROG",
    "LAM RESEARCH CORP": "LRCX",
    "ASTERA LABS INC": "ALAB",
    "CIENA CORP": "CIEN",
    "META PLATFORMS INC": "META",
    "AMAZON.COM INC": "AMZN",
    "TESLA INC": "TSLA",
    "TAIWAN SEMICONDUCTOR MANUFACTURING": "TSM",
    "SK HYNIX": "000660.KS",
}


def load_alias_map() -> dict[str, str]:
    if ALIAS_MAP_PATH.exists():
        return json.loads(ALIAS_MAP_PATH.read_text(encoding="utf-8"))
    ALIAS_MAP_PATH.write_text(json.dumps(DEFAULT_ALIASES, indent=2), encoding="utf-8")
    return DEFAULT_ALIASES


def fetch_html(url: str, timeout: int = 20) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-GB,en;q=0.9",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def parse_holdings_table(html: str, alias_map: dict[str, str]) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    rows = []

    for idx, tr in enumerate(soup.select("table tr"), start=1):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) < 2:
            continue

        raw_name = cells[0]
        norm_name = " ".join(raw_name.upper().split())

        # Extract first percentage-like cell if present
        weight_pct = None
        for cell in cells[1:]:
            cleaned = cell.replace("%", "").strip()
            try:
                val = float(cleaned)
                if 0.0 < val < 50.0:
                    weight_pct = val
                    break
            except ValueError:
                continue

        ticker = alias_map.get(norm_name)
        rows.append({
            "raw_rank": idx,
            "holding_name": raw_name,
            "ticker": ticker,
            "weight_pct": weight_pct,
        })

    df = pd.DataFrame(rows).dropna(subset=["weight_pct"]).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def get_tail_11_to_20(url: str, run_date: str | None = None) -> pd.DataFrame:
    d_str = run_date or date.today().isoformat()
    out_dir = CACHE_DIR / d_str
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "holdings_11_20.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    html = fetch_html(url)
    (out_dir / "raw_page.html").write_text(html, encoding="utf-8")

    alias_map = load_alias_map()
    df_all = parse_holdings_table(html, alias_map)
    tail_df = df_all.iloc[10:20].copy()  # Ranks 11 through 20 (0-indexed 10..19)
    tail_df.to_csv(csv_path, index=False)
    return tail_df
