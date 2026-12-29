"""Write data/wb_questions.jsonl: questions over the World Bank database with gold SQL.
Written with a language model's help; each gold query is checked to run and return rows (tests/test_sqlbench.py)."""

import json
from pathlib import Path

GDP, AGR, JOBS, INF, NET, POP = ("NY.GDP.PCAP.KD", "NV.AGR.TOTL.ZS", "SL.AGR.EMPL.ZS", "FP.CPI.TOTL.ZG",
                                 "IT.NET.USER.ZS", "SP.POP.TOTL")


def v(c, i, y):
    return f"(SELECT value FROM observation WHERE country_code = '{c}' AND indicator_code = '{i}' AND year = {y})"


Q = [
    # level 1: one table or one join, direct lookup
    ("easy", "What was Kenya's population in 2020?", f"SELECT value FROM observation WHERE country_code = 'KEN' AND indicator_code = '{POP}' AND year = 2020"),
    ("easy", "What was inflation in Ethiopia in 2022, in percent?", f"SELECT value FROM observation WHERE country_code = 'ETH' AND indicator_code = '{INF}' AND year = 2022"),
    ("easy", "List the names of all countries in the database, excluding regional aggregates.", "SELECT name FROM country WHERE NOT is_aggregate"),
    ("easy", "Which indicators are measured in percent of something? Give their names.", "SELECT name FROM indicator WHERE unit LIKE '%\\%%' ESCAPE '\\'"),
    ("easy", "What is the unit of the GDP per capita indicator?", f"SELECT unit FROM indicator WHERE code = '{GDP}'"),
    ("easy", "In which years did Uganda's internet use exceed 10% of the population?", f"SELECT year FROM observation WHERE country_code = 'UGA' AND indicator_code = '{NET}' AND value > 10"),
    ("easy", "What was Rwanda's GDP per capita in 2000 and in 2023? Give year and value.", f"SELECT year, value FROM observation WHERE country_code = 'RWA' AND indicator_code = '{GDP}' AND year IN (2000, 2023)"),
    ("easy", "How many years of inflation data are there for Burundi?", f"SELECT COUNT(*) FROM observation WHERE country_code = 'BDI' AND indicator_code = '{INF}'"),
    # level 2: aggregation, ranking, excluding the aggregate
    ("medium", "Which country had the highest GDP per capita in 2023? Give its name.", f"SELECT c.name FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{GDP}' AND o.year = 2023 ORDER BY o.value DESC LIMIT 1"),
    ("medium", "Which country had the lowest share of employment in agriculture in 2022? Give its name.", f"SELECT c.name FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{JOBS}' AND o.year = 2022 ORDER BY o.value ASC LIMIT 1"),
    ("medium", "What was the average annual inflation in Kenya from 2010 to 2019 inclusive?", f"SELECT AVG(value) FROM observation WHERE country_code = 'KEN' AND indicator_code = '{INF}' AND year BETWEEN 2010 AND 2019"),
    ("medium", "What was the total population of the six countries combined in 2023 (not counting the regional aggregate)?", f"SELECT SUM(o.value) FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{POP}' AND o.year = 2023"),
    ("medium", "In which year did Ethiopia have its highest inflation, and what was it?", f"SELECT year, value FROM observation WHERE country_code = 'ETH' AND indicator_code = '{INF}' ORDER BY value DESC LIMIT 1"),
    ("medium", "Rank the six countries by share of the population using the internet in 2021, highest first. Give name and value.", f"SELECT c.name, o.value FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{NET}' AND o.year = 2021 ORDER BY o.value DESC"),
    ("medium", "How many country-years had inflation above 20%, counting only countries (not regions)?", f"SELECT COUNT(*) FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{INF}' AND o.value > 20"),
    ("medium", "For each country, what was its highest agriculture share of GDP over the whole period? Give name and value.", f"SELECT c.name, MAX(o.value) FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{AGR}' GROUP BY c.name"),
    ("medium", "Which countries had GDP per capita above the Sub-Saharan Africa average in 2023? Give names.", f"SELECT c.name FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{GDP}' AND o.year = 2023 AND o.value > {v('SSF', GDP, 2023)}"),
    ("medium", "What was the first year in which more than 1% of Burundi's population used the internet?", f"SELECT MIN(year) FROM observation WHERE country_code = 'BDI' AND indicator_code = '{NET}' AND value > 1"),
    ("medium", "Which indicator has the most observations in the database? Give its name.", "SELECT i.name FROM observation o JOIN indicator i ON i.code = o.indicator_code GROUP BY i.name ORDER BY COUNT(*) DESC LIMIT 1"),
    # level 3: change over time, pivots, windows, ratios
    ("hard", "By how many percent did Rwanda's GDP per capita grow between 2000 and 2023?", f"SELECT 100 * ({v('RWA', GDP, 2023)} / {v('RWA', GDP, 2000)} - 1)"),
    ("hard", "Which country's GDP per capita grew the most, in percent, between 2000 and 2023? Give its name.", f"SELECT c.name FROM country c JOIN observation a ON a.country_code = c.code AND a.indicator_code = '{GDP}' AND a.year = 2000 JOIN observation b ON b.country_code = c.code AND b.indicator_code = '{GDP}' AND b.year = 2023 WHERE NOT c.is_aggregate ORDER BY b.value / a.value DESC LIMIT 1"),
    ("hard", "For each country, give the change in the agriculture share of employment between 1991 and 2022, in percentage points. Give name and change.", f"SELECT c.name, b.value - a.value FROM country c JOIN observation a ON a.country_code = c.code AND a.indicator_code = '{JOBS}' AND a.year = 1991 JOIN observation b ON b.country_code = c.code AND b.indicator_code = '{JOBS}' AND b.year = 2022 WHERE NOT c.is_aggregate"),
    ("hard", "In how many years was Kenya's inflation higher than Tanzania's?", f"SELECT COUNT(*) FROM observation k JOIN observation t ON t.year = k.year AND t.country_code = 'TZA' AND t.indicator_code = '{INF}' WHERE k.country_code = 'KEN' AND k.indicator_code = '{INF}' AND k.value > t.value"),
    ("hard", "What was Uganda's GDP per capita growth in 2010 compared with 2009, in percent?", f"SELECT 100 * ({v('UGA', GDP, 2010)} / {v('UGA', GDP, 2009)} - 1)"),
    ("hard", "Which year had the largest gap between Kenya's and Burundi's GDP per capita, and what was the gap?", f"SELECT k.year, k.value - b.value AS gap FROM observation k JOIN observation b ON b.year = k.year AND b.country_code = 'BDI' AND b.indicator_code = '{GDP}' WHERE k.country_code = 'KEN' AND k.indicator_code = '{GDP}' ORDER BY gap DESC LIMIT 1"),
    ("hard", "Total GDP is GDP per capita times population. What was Ethiopia's total GDP in 2023 in constant 2015 US dollars?", f"SELECT g.value * p.value FROM observation g JOIN observation p ON p.country_code = g.country_code AND p.year = g.year AND p.indicator_code = '{POP}' WHERE g.country_code = 'ETH' AND g.indicator_code = '{GDP}' AND g.year = 2023"),
    ("hard", "For each country, in which year was its inflation highest? Give name, year and value.", f"SELECT name, year, value FROM (SELECT c.name, o.year, o.value, ROW_NUMBER() OVER (PARTITION BY c.name ORDER BY o.value DESC) AS r FROM observation o JOIN country c ON c.code = o.country_code WHERE NOT c.is_aggregate AND o.indicator_code = '{INF}') WHERE r = 1"),
    ("hard", "How many years did Tanzania's population take to double from its 1990 level? Give the first year it was at least twice the 1990 value.", f"SELECT MIN(year) FROM observation WHERE country_code = 'TZA' AND indicator_code = '{POP}' AND value >= 2 * {v('TZA', POP, 1990)}"),
    ("hard", "In 2022, which country had the largest gap between its agriculture share of employment and its agriculture share of GDP? Give name and gap in percentage points.", f"SELECT c.name, j.value - g.value AS gap FROM observation j JOIN observation g ON g.country_code = j.country_code AND g.year = j.year AND g.indicator_code = '{AGR}' JOIN country c ON c.code = j.country_code WHERE NOT c.is_aggregate AND j.indicator_code = '{JOBS}' AND j.year = 2022 ORDER BY gap DESC LIMIT 1"),
    ("hard", "What was the population-weighted average internet use across the six countries in 2022, in percent?", f"SELECT SUM(n.value * p.value) / SUM(p.value) FROM observation n JOIN observation p ON p.country_code = n.country_code AND p.year = n.year AND p.indicator_code = '{POP}' JOIN country c ON c.code = n.country_code WHERE NOT c.is_aggregate AND n.indicator_code = '{NET}' AND n.year = 2022"),
]

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "wb_questions.jsonl"
    with out.open("w") as f:
        for i, (level, question, sql) in enumerate(Q, 1):
            f.write(json.dumps({"qid": f"wb-{i:02d}", "db_id": "worldbank", "difficulty": level,
                                "question": question, "gold_sql": sql}) + "\n")
    print(len(Q), "questions ->", out)
