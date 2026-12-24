# ETL in pure SQL

This folder rebuilds the project's bronze, silver and gold layers in SQL only, on DuckDB. It is the second implementation of the pandas pipeline and follows the same rules.

```mermaid
flowchart LR
    A[UN Comtrade<br/>World Bank<br/>raw CSV] --> B[bronze<br/>load as is]
    B --> C[silver<br/>clean, cast, deduplicate]
    C --> D{gold gates<br/>references valid?}
    D -- yes --> E[gold<br/>star schema]
    D -- no --> F[stop with an error]
```

| Layer | What the SQL does | Techniques |
|---|---|---|
| [`bronze/`](bronze/) | Loads the CSV files; large tables go through partitioned Parquet | `read_csv_auto`, `COPY ... PARTITION_BY` |
| [`silver/`](silver/) | Measures quality, removes duplicates, fixes corrupted country names, casts types | `COUNT(*) FILTER`, `QUALIFY ROW_NUMBER()`, `CASE` |
| [`gold/`](gold/) | Checks references, then builds dimensions and fact tables with surrogate keys | CTEs, `FULL OUTER JOIN`, `ROW_NUMBER()`, `error()` |
| [`pipelines/`](pipelines/) | Runs the scripts in the right order | DuckDB CLI `.read`, `ATTACH` |

## Gold model

- Facts: `trade_data` (543,998 rows) and `indicators_values` (42,560 rows)
- Dimensions: `entities`, `products`, `trade_flow`, `indicators`

`trade_data` joins `entities` twice: once for the reporter, once for the partner.

## Quality gates

The gold scripts look for broken references before they build a table (`entities` is the exception: it is the reference itself). If they find one, they stop and name the missing codes, so an incomplete fact table is never published.

**A real case.** Five countries have different numeric codes in the two sources:

| Country | Comtrade | World Bank |
|---|---|---|
| France | 251 | 250 |
| USA | 842 | 840 |
| India | 699 | 356 |
| Norway | 579 | 578 |
| Switzerland | 757 | 756 |

Queried with the World Bank codes, Comtrade returns nothing for these reporters. The gate in [`gold/trade_data.sql`](gold/trade_data.sql) detects the gap and stops the run. [`bronze/trade_data_correction.sql`](bronze/trade_data_correction.sql) then adds the data extracted with the right codes.

## Run order

From the project root, with the DuckDB CLI:

```bash
duckdb :memory: < src/sql/pipelines/run_bronze.sql
duckdb :memory: < src/sql/pipelines/run_silver.sql
duckdb :memory: < src/sql/pipelines/run_gold.sql                    # stops at the trade_data gate, by design
duckdb :memory: < src/sql/pipelines/run_trade_data_correction.sql   # adds the five countries and finishes
```

The raw extraction files are too large for the repository, so a fresh clone must run the extraction first. The resulting tables are available in `data/sql/trade_analysis_sql_demo.duckdb` (gold and analysis schemas).

## What comes next

- Full analysis in SQL: [`analysis/trade_analysis.ipynb`](analysis/trade_analysis.ipynb)
- Short version, 12 questions: [`sql/business_questions/`](../../sql/business_questions/)
