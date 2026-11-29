"""A small DuckDB database from World Bank indicators for East African countries.

Stored in long form, as a statistics office would: questions about "the country with the
highest X" or "growth between two years" need joins, filters and pivots, not one lookup.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

INDICATORS = [
    # code, column in the source file, name, unit
    ("NY.GDP.PCAP.KD", "gdp_per_capita", "GDP per capita", "constant 2015 US$"),
    ("NV.AGR.TOTL.ZS", "agriculture_share_gdp", "Agriculture, forestry and fishing, value added", "% of GDP"),
    ("SL.AGR.EMPL.ZS", "agriculture_share_jobs", "Employment in agriculture", "% of total employment"),
    ("FP.CPI.TOTL.ZG", "inflation", "Inflation, consumer prices", "annual %"),
    ("IT.NET.USER.ZS", "internet_users", "Individuals using the Internet", "% of population"),
    ("SP.POP.TOTL", "population", "Population, total", "people"),
]

SCHEMA = """
CREATE TABLE country (
    code VARCHAR PRIMARY KEY,   -- ISO 3166 alpha-3, e.g. 'KEN'; 'SSF' is a regional aggregate
    name VARCHAR NOT NULL,
    is_aggregate BOOLEAN NOT NULL  -- TRUE for regions (Sub-Saharan Africa), FALSE for countries
);
CREATE TABLE indicator (
    code VARCHAR PRIMARY KEY,   -- World Bank indicator code, e.g. 'NY.GDP.PCAP.KD'
    name VARCHAR NOT NULL,
    unit VARCHAR NOT NULL
);
CREATE TABLE observation (
    country_code VARCHAR NOT NULL REFERENCES country(code),
    indicator_code VARCHAR NOT NULL REFERENCES indicator(code),
    year INTEGER NOT NULL,
    value DOUBLE NOT NULL,       -- missing values are absent rows, not NULLs
    PRIMARY KEY (country_code, indicator_code, year)
);
"""


def build(csv_path: str | Path, db_path: str | Path) -> Path:
    """Create (or replace) the DuckDB file from the wide CSV."""
    wide = pd.read_csv(csv_path)
    db_path = Path(db_path)
    db_path.unlink(missing_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(SCHEMA)
    countries = wide[["country_code", "country"]].drop_duplicates()
    con.executemany("INSERT INTO country VALUES (?, ?, ?)",
                    [(c, n, c == "SSF") for c, n in countries.values.tolist()])
    con.executemany("INSERT INTO indicator VALUES (?, ?, ?)", [(c, n, u) for c, _, n, u in INDICATORS])
    rows = []
    for code, column, _, _ in INDICATORS:
        part = wide[["country_code", "year", column]].dropna()
        rows += [(cc, code, int(y), float(v)) for cc, y, v in part.itertuples(index=False)]
    con.executemany("INSERT INTO observation VALUES (?, ?, ?, ?)", rows)
    con.close()
    return db_path
