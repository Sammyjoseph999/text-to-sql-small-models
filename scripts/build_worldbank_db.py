from pathlib import Path

from sqlbench.worldbank import build

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    print(build(ROOT / "data" / "worldbank_indicators.csv", ROOT / "data" / "worldbank.duckdb"))
