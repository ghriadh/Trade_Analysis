# 12 business questions in SQL

Twelve questions about world trade, each answered with one SQL query on the gold star schema (UN Comtrade and World Bank, 2015-2024). Every file holds the question, the query, its result and a one-sentence conclusion.

## Run them

The database is in the repository, so there is nothing to load:

```bash
pip install duckdb
python sql/business_questions/run.py       # all 12 queries
python sql/business_questions/run.py 04    # one query
```

## Questions and answers

| # | Question | Conclusion | SQL skills |
|---|---|---|---|
| [01](01_top_export_partners.sql) | Who are France's 10 largest export customers in 2024, and how much of its exports do they absorb? | Six customers take just over half of French exports (51%), and five of them are European. Germany alone takes 13%. | star-schema joins, CTE, RANK, running total (window frame) |
| [02](02_yearly_trade_growth.sql) | How have France's exports, imports and trade balance moved year by year? | France never closes its goods deficit. It peaked at $207bn in 2022, when imports grew 21% against 13% for exports, and was back to $116bn in 2024. | conditional aggregation (pivot), LAG, year-over-year growth |
| [03](03_world_growth_constant_panel.sql) | Did world exports really stall in 2024, or are some countries simply missing from the data? | The 3.2% fall in 2024 is a data gap: only 136 countries had reported, against 163 in 2023. On the 129 countries present every year, exports grew by 1.4%. | HAVING COUNT(DISTINCT), semi-join on a balanced panel, LAG, data-quality reasoning |
| [04](04_export_concentration_hhi.sql) | Which large exporters rely on the fewest customers? (2023, exports above $20bn) | Mexico and Canada are the most exposed large exporters: each sells nearly 80% of its goods to the USA, so one trade decision there reaches most of their exports. | window share, HHI = SUM(share^2), conditional aggregation, HAVING |
| [05](05_persistent_deficits.sql) | Which countries ran a goods deficit in every year, and who carries the largest one? | The USA has the largest deficit, about $1tn a year on average. France ranks 4th: its exports cover 84% of its imports, better than the UK (67%) or India (66%). | two-level aggregation, HAVING with several conditions, CASE inside COUNT/SUM |
| [06](06_asymmetric_dependency.sql) | Where is a trade relationship most one-sided? (2023, countries trading above $50bn) | The USA is 64% of Canada's trade, but Canada is only 15% of US trade. China holds the same position towards commodity exporters such as DR Congo, Angola, Peru and Chile. | self-join (A->B matched with B->A), window share, derived gap |
| [07](07_regional_leaders.sql) | Who are the top 3 exporters in each region, and how much of the region do they hold? (2023) | Leadership is concentrated in the Americas (USA 51%) and Oceania (Australia 87%), and shared in Europe, where Germany leads with 21%. Russia is absent: it has no 2023 data. | RANK with PARTITION BY, top-N per group, window share, join across layers |
| [08](08_inflation_distribution.sql) | How did inflation shift for the typical country, and did countries diverge? | Median inflation went from 1.9% in 2020 to 8.0% in 2022, then back to 3.0% in 2024. The mean is always higher because a few hyperinflation cases pull it up, so the median is the figure to quote. | PERCENTILE_CONT (median and quartiles), why the mean misleads, filtering out aggregates |
| [09](09_export_growth_and_rank_change.sql) | Which exporters grew fastest between 2015 and 2023, and how many places did they gain? | Slovenia and Viet Nam grew by more than 10% a year. Viet Nam did it from a base six times larger and rose from 25th to 21st. Much of Slovenia's gain is trade with Switzerland ($0.5bn in 2015, $16.2bn in 2023). | self-join on two periods, CAGR with POWER, RANK on both dates |
| [10](10_longest_growth_streak.sql) | Which countries grew their exports for at least 5 years in a row? (2015-2024, exports above $20bn) | Only four large exporters grew for five years or more. Viet Nam, Ireland and China grew straight through the 2020 shock, and Switzerland's run was still going in 2024. | gaps and islands, LAG that respects missing years, ROW_NUMBER |
| [11](11_income_vs_diversification.sql) | Do richer countries sell to a more diversified set of customers? (2023) | Yes. The median HHI falls at each income step, from 0.146 to 0.092, and the richest quartile sells to twice as many partners as the poorest (212 against 107). This is a correlation, not proof of cause. | joining two fact tables (trade + World Bank), NTILE, median by group |
| [12](12_mirror_data_gap.sql) | Do France's partners report the same trade as France does? (2023, top 10 customers) | Only 2 of the 10 largest customers match France's figures within 10%. Most EU partners report less and China reports 34% more. Likely causes are origin rules, transit through third countries and freight costs, so bilateral balances should be quoted with their source. | self-join on mirrored flows, LEFT JOIN to keep silent partners, CASE, data-quality check |

## Tables used

| Table | Content |
|---|---|
| `gold.trade_data` | Fact table: one row per reporter, partner, flow and year, in USD |
| `gold.indicators_values` | Fact table: 16 World Bank indicators per country and year |
| `gold.entities` | Countries, plus `World` and World Bank groups |
| `gold.trade_flow`, `gold.indicators` | Flow and indicator labels |
| `silver.countries` | Region of each country (query 07 only) |

## Data traps handled in the queries

- **`World` is stored as a partner.** Adding it to the other partners would double every total.
- **2025 is partial** (59 reporters), so it is excluded.
- **2024 is incomplete** (136 reporters, against 163 in 2023). Country rankings use 2023, and query 03 measures the effect.
- **Some countries skip years.** Query 10 treats a missing year as a break, not as growth.
- **"Areas, nes" is not a country.** Several oil exporters declare most of their sales under this label; queries 04 and 11 leave them out.
- **Morocco's 2024 figures look wrong.** Its declared exports jump from $42.5bn to $80.6bn while Spain and France report almost stable imports from Morocco. No conclusion here relies on them; without Morocco, the 1.4% growth in query 03 becomes 1.2%.

Values are nominal US dollars and cover goods only, not services.
