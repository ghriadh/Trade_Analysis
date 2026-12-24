"""
SQL page — business questions answered in SQL + the pure-SQL ETL.

Everything shown here is read from the repository, nothing is duplicated:
  - sql/business_questions/*.sql   question, conclusion, skills and query
  - src/sql/{bronze,silver,gold}/  ETL scripts
Queries run live on the DuckDB file shipped with the project.
"""

import json
import re
import sys
import time
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.i18n import get_lang, t
from utils.styles import badge, finding, inject_styles, kpi, section_label, thin_divider

inject_styles()

DB_PATH       = ROOT / "data" / "trade_analysis.duckdb"
QUESTIONS_DIR = ROOT / "sql" / "business_questions"
ETL_DIR       = ROOT / "src" / "sql"
GITHUB        = "https://github.com/ghriadh/Trade_Analysis/blob/feature/sql-etl"

STRINGS = {
    "en": {
        "eyebrow": "SQL",
        "title": "SQL: from raw files to business answers",
        "caption": "Business questions answered in SQL · pure-SQL ETL · full SQL notebook",
        "kpi_questions": "Business questions",
        "kpi_rows": "Trade rows queried",
        "kpi_backends": "Database backends",
        "tab_questions": "Business questions",
        "tab_etl": "ETL in SQL",
        "pick_question": "Choose a question",
        "answer": "Answer",
        "result": "Result",
        "query": "SQL query",
        "run_info": "{n} rows, computed live on DuckDB in {s:.2f} s",
        "query_error": "This query could not run: {e}",
        "no_db": "Database file not found: {path}",
        "backends_note": (
            "This page runs on DuckDB. The same gold tables also exist on SQL Server and "
            "Databricks: see the Architecture page."
        ),
        "notebook": "Full SQL analysis notebook on GitHub",
        "etl_intro": (
            "The bronze, silver and gold layers are also built in SQL only, on DuckDB. "
            "This is the second version of the pandas pipeline and follows the same rules."
        ),
        "bronze": "Loads the raw CSV files as they are. Large tables go through partitioned Parquet.",
        "silver": "Measures quality, removes duplicates, fixes corrupted country names, casts types.",
        "gold": "Checks references, then builds the star schema: 4 dimensions and 2 fact tables.",
        "gates_title": "Quality gates",
        "gates_1": (
            "<strong>A broken reference stops the run.</strong> The gold scripts look for unknown "
            "codes before they build a table. If they find one, they stop and name the missing codes, "
            "so an incomplete table is never published."
        ),
        "gates_2": (
            "<strong>A real case: five countries have two different codes.</strong> Queried with the "
            "World Bank codes, Comtrade returns nothing for them. The gate detects the gap, and a "
            "correction script adds the data extracted with the right codes."
        ),
        "col_country": "Country",
        "code_title": "Read the code",
        "pick_table": "Table",
        "pick_layer": "Layer",
        "exports": "Exports",
        "imports": "Imports",
        "bn": "USD billion",
        "all_reporters": "All reporting countries",
        "panel": "Same 129 countries every year",
        "growth_pct": "Export growth (%)",
        "share_exports": "Share of exports (%)",
        "share_top": "Share of exports going to the top customer (%)",
        "avg_balance": "Average yearly balance (USD billion)",
        "dep_ab": "Weight of the partner in the country's trade",
        "dep_ba": "Weight of the country in the partner's trade",
        "share_trade": "Share of total trade (%)",
        "share_region": "Share of the region's exports (%)",
        "median": "Median",
        "mean": "Mean",
        "iqr": "Middle half of countries",
        "inflation": "Inflation (%)",
        "cagr": "Average yearly export growth, 2015-2023 (%)",
        "streak": "Consecutive years of growth",
        "hhi": "Median customer concentration (HHI)",
        "quartiles": ["Poorest quarter", "2nd quarter", "3rd quarter", "Richest quarter"],
        "gap": "Partner's figure compared with France's (%)",
    },
    "fr": {
        "eyebrow": "SQL",
        "title": "SQL : des fichiers bruts aux réponses métier",
        "caption": "Questions métier en SQL · ETL en SQL pur · notebook SQL complet",
        "kpi_questions": "Questions métier",
        "kpi_rows": "Lignes de commerce interrogées",
        "kpi_backends": "Moteurs de base de données",
        "tab_questions": "Questions métier",
        "tab_etl": "ETL en SQL",
        "pick_question": "Choisissez une question",
        "answer": "Réponse",
        "result": "Résultat",
        "query": "Requête SQL",
        "run_info": "{n} lignes, calculées en direct sur DuckDB en {s:.2f} s",
        "query_error": "Cette requête n'a pas pu s'exécuter : {e}",
        "no_db": "Base de données introuvable : {path}",
        "backends_note": (
            "Cette page utilise DuckDB. Les mêmes tables gold existent aussi sur SQL Server et "
            "Databricks : voir la page Architecture."
        ),
        "notebook": "Notebook d'analyse SQL complet sur GitHub",
        "etl_intro": (
            "Les couches bronze, silver et gold sont aussi construites uniquement en SQL, sur DuckDB. "
            "C'est la deuxième version du pipeline pandas, avec les mêmes règles."
        ),
        "bronze": "Charge les fichiers CSV tels quels. Les grandes tables passent par du Parquet partitionné.",
        "silver": "Mesure la qualité, supprime les doublons, corrige les noms de pays abîmés, convertit les types.",
        "gold": "Vérifie les références, puis construit le schéma en étoile : 4 dimensions et 2 tables de faits.",
        "gates_title": "Contrôles qualité",
        "gates_1": (
            "<strong>Une référence cassée arrête l'exécution.</strong> Les scripts gold cherchent les "
            "codes inconnus avant de construire une table. S'ils en trouvent un, ils s'arrêtent et affichent les "
            "codes manquants : une table incomplète n'est jamais publiée."
        ),
        "gates_2": (
            "<strong>Un cas réel : cinq pays ont deux codes différents.</strong> Interrogé avec les codes "
            "de la Banque mondiale, Comtrade ne renvoie rien pour eux. Le contrôle détecte ce trou, et un "
            "script de correction ajoute les données extraites avec les bons codes."
        ),
        "col_country": "Pays",
        "code_title": "Lire le code",
        "pick_table": "Table",
        "pick_layer": "Couche",
        "exports": "Exportations",
        "imports": "Importations",
        "bn": "Milliards USD",
        "all_reporters": "Tous les pays déclarants",
        "panel": "Les mêmes 129 pays chaque année",
        "growth_pct": "Croissance des exportations (%)",
        "share_exports": "Part des exportations (%)",
        "share_top": "Part des exportations vers le premier client (%)",
        "avg_balance": "Solde annuel moyen (milliards USD)",
        "dep_ab": "Poids du partenaire dans le commerce du pays",
        "dep_ba": "Poids du pays dans le commerce du partenaire",
        "share_trade": "Part du commerce total (%)",
        "share_region": "Part des exportations de la région (%)",
        "median": "Médiane",
        "mean": "Moyenne",
        "iqr": "Moitié centrale des pays",
        "inflation": "Inflation (%)",
        "cagr": "Croissance annuelle moyenne des exportations, 2015-2023 (%)",
        "streak": "Années de hausse consécutives",
        "hhi": "Concentration médiane des clients (HHI)",
        "quartiles": ["Quart le plus pauvre", "2e quart", "3e quart", "Quart le plus riche"],
        "gap": "Chiffre du partenaire par rapport à celui de la France (%)",
    },
}


def _s(key: str):
    return t(STRINGS, key)


# ════════════════════════════════════════════════════════════════
# LOADING — .sql files are the single source for text and code
# ════════════════════════════════════════════════════════════════

def parse_question(text: str) -> dict:
    """Split a business-question file into its header fields and its query."""
    header, _, body = text.replace("\r\n", "\n").partition("\n\n")
    fields = {"question": "", "skills": "", "conclusion": ""}
    current = None
    for line in header.splitlines():
        line = line.removeprefix("--").strip()
        if m := re.match(r"Q\d+\.\s*(.*)", line):
            current, line = "question", m.group(1)
        elif m := re.match(r"(Skills|Conclusion):\s*(.*)", line):
            current, line = m.group(1).lower(), m.group(2)
        if current:
            fields[current] = f"{fields[current]} {line}".strip()
    fields["query"] = body.split("-- RESULT")[0].strip()
    return fields


def load_questions() -> dict[str, dict]:
    questions = {
        path.name[:2]: parse_question(path.read_text(encoding="utf-8"))
        for path in sorted(QUESTIONS_DIR.glob("[0-9][0-9]_*.sql"))
    }
    if get_lang() == "fr":
        path = QUESTIONS_DIR / "translations_fr.json"
        french = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for number, texts in french.items():
            if number in questions:
                questions[number].update(texts)
    return questions


@st.cache_data(show_spinner=False)
def run_query(sql: str) -> tuple[pd.DataFrame, float]:
    """Run a repository query; return the result and its duration in seconds."""
    start = time.perf_counter()
    try:
        with duckdb.connect(str(DB_PATH), read_only=True) as con:
            df = con.execute(sql).df()
    except duckdb.ConnectionException:
        # DuckDB refuses a read-only connection while another page holds the same
        # file open read-write: go through the project's own connector instead.
        from src.db.connector import DuckDBConnector
        engine = DuckDBConnector({"path": str(DB_PATH)}).get_engine()
        try:
            with engine.connect() as con:
                df = con.exec_driver_sql(sql).cursor.df()
        finally:
            engine.dispose()
    return df, time.perf_counter() - start


# ════════════════════════════════════════════════════════════════
# CHARTS
# ════════════════════════════════════════════════════════════════

AMBER, BLUE, GREY = "#D97706", "#3B82F6", "#7090B0"


def _layout(fig: go.Figure, height: int = 400, **kwargs) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#1F3050", plot_bgcolor="#162035", height=height,
        font=dict(family="IBM Plex Sans", color="#C4D5E8", size=13),
        margin=dict(l=20, r=40, t=50, b=40),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)"),
        bargap=0.35, hoverlabel=dict(bgcolor="#1A2840", font_color="#EEF4FB"),
        **kwargs,
    )
    fig.update_xaxes(gridcolor="#263A5A", linecolor="#304870", zerolinecolor="#4A6890", automargin=True)
    fig.update_yaxes(gridcolor="#263A5A", linecolor="#304870", zerolinecolor="#4A6890", automargin=True)
    return fig


def _bars(labels, values, title: str, fmt: str = ".1f", color=AMBER) -> go.Figure:
    """Horizontal ranked bars, first row on top."""
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker=dict(color=color, cornerradius=4),
        texttemplate=f"%{{x:{fmt}}}", textposition="outside", cliponaxis=False,
        hovertemplate=f"<b>%{{y}}</b><br>{title}: %{{x:{fmt}}}<extra></extra>",
    ))
    _layout(fig, height=110 + 30 * len(labels), showlegend=False)
    fig.update_xaxes(title=title)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def _line(x, y, name: str, color: str, unit: str = "", **kwargs) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, mode="lines+markers",
        line=dict(color=color, width=2, **kwargs), marker=dict(size=8),
        hovertemplate=f"{name}: %{{y:.1f}}{unit}<extra></extra>",
    )


def _lines(traces: list, title: str) -> go.Figure:
    fig = _layout(go.Figure(traces), hovermode="x unified")
    fig.update_xaxes(dtick=1, showgrid=False)
    fig.update_yaxes(title=title)
    return fig


def chart_02(df):
    return _lines([
        _line(df.year, df.exports_bn_usd, _s("exports"), AMBER),
        _line(df.year, df.imports_bn_usd, _s("imports"), BLUE),
    ], _s("bn"))


def chart_03(df):
    df = df.dropna(subset=["naive_growth_pct"])
    return _lines([
        _line(df.year, df.naive_growth_pct, _s("all_reporters"), GREY, " %"),
        _line(df.year, df.panel_growth_pct, _s("panel"), AMBER, " %"),
    ], _s("growth_pct"))


def chart_06(df):
    labels = df.country + " → " + df.partner
    fig = go.Figure()
    for column, name, color in [
        ("country_on_partner_pct", _s("dep_ab"), AMBER),
        ("partner_on_country_pct", _s("dep_ba"), BLUE),
    ]:
        fig.add_trace(go.Bar(
            x=df[column], y=labels, name=name, orientation="h",
            marker=dict(color=color, cornerradius=4),
            hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:.1f}} %<extra></extra>",
        ))
    _layout(fig, height=560, barmode="group", bargroupgap=0.1)
    fig.update_xaxes(title=_s("share_trade"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def chart_08(df):
    edge = dict(mode="lines", line=dict(width=0), hoverinfo="skip")
    return _lines([
        go.Scatter(x=df.year, y=df.p75_pct, showlegend=False, **edge),
        go.Scatter(x=df.year, y=df.p25_pct, name=_s("iqr"), fill="tonexty",
                   fillcolor="rgba(217,119,6,0.22)", **edge),
        _line(df.year, df["mean_pct"], _s("mean"), GREY, " %"),
        _line(df.year, df["median_pct"], _s("median"), AMBER, " %"),
    ], _s("inflation"))


def chart_11(df):
    names = [_s("quartiles")[int(q) - 1] for q in df.income_quartile]
    return _bars(names, df.median_hhi, _s("hhi"), ".3f")


CHARTS = {
    "01": lambda df: _bars(df.partner, df.share_pct, _s("share_exports")),
    "02": chart_02,
    "03": chart_03,
    "04": lambda df: _bars(df.country + " → " + df.top_partner, df.top_partner_pct, _s("share_top")),
    "05": lambda df: _bars(df.country, df.avg_balance_bn_usd, _s("avg_balance"), ",.0f"),
    "06": chart_06,
    "07": lambda df: _bars(df.region + " · " + df.country, df.region_share_pct, _s("share_region")),
    "08": chart_08,
    "09": lambda df: _bars(df.country, df.cagr_pct, _s("cagr")),
    "10": lambda df: _bars(
        df.country + " (" + df.first_year.astype(str) + "-" + df.last_year.astype(str) + ")",
        df.streak_years, _s("streak"), "d"),
    "11": chart_11,
    "12": lambda df: _bars(df.partner, df.gap_pct, _s("gap"), "+.1f",
                           [AMBER if gap > 0 else BLUE for gap in df.gap_pct]),
}


# ════════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════════

st.markdown(f'<div class="page-eyebrow">{_s("eyebrow")}</div>', unsafe_allow_html=True)
st.title(_s("title"))
st.caption(_s("caption"))

if not DB_PATH.exists():
    st.error(_s("no_db").format(path=DB_PATH.relative_to(ROOT)))
    st.stop()

questions = load_questions()
n_rows = int(run_query("SELECT COUNT(*) AS n FROM gold.trade_data")[0]["n"][0])

for col, (label, value, color) in zip(st.columns(3), [
    (_s("kpi_questions"), str(len(questions)), "teal"),
    (_s("kpi_rows"), f"{n_rows / 1000:.0f}K", "amber"),
    (_s("kpi_backends"), "3", "blue"),
]):
    col.markdown(kpi(label, value, color), unsafe_allow_html=True)

st.caption(_s("backends_note"))

tab_questions, tab_etl = st.tabs([_s("tab_questions"), _s("tab_etl")])


# ════════════════════════════════════════════════════════════════
# TAB 1 — BUSINESS QUESTIONS
# ════════════════════════════════════════════════════════════════

with tab_questions:
    number = st.selectbox(
        _s("pick_question"), list(questions),
        format_func=lambda n: f"{n} · {questions[n]['question']}",
        key="sql_question",
    )
    q = questions[number]

    section_label(_s("answer"))
    finding(q["conclusion"])

    try:
        df, seconds = run_query(q["query"])
    except Exception as e:
        st.error(_s("query_error").format(e=e))
    else:
        try:
            figure = CHARTS[number](df)
        except (KeyError, AttributeError):
            figure = None                # query rewritten with other columns: keep the table
        if figure is not None:
            st.plotly_chart(figure, width="stretch", key=f"sql_chart_{number}")

        section_label(_s("result"))
        st.dataframe(df, width="stretch", hide_index=True)
        st.caption(_s("run_info").format(n=len(df), s=seconds))

    section_label(_s("query"))
    skills = re.split(r",\s*(?![^()]*\))", q["skills"])
    st.markdown(" ".join(badge(s, "ext") for s in skills if s), unsafe_allow_html=True)
    st.code(q["query"], language="sql")


# ════════════════════════════════════════════════════════════════
# TAB 2 — ETL IN SQL
# ════════════════════════════════════════════════════════════════

LAYERS = {
    "bronze": "🟡 Bronze",
    "silver": "🔵 Silver",
    "gold":   "🟢 Gold",
}

with tab_etl:
    st.markdown(_s("etl_intro"))

    for col, (layer, title) in zip(st.columns(3), LAYERS.items()):
        col.markdown(
            f'<div class="med-card med-{layer}"><div class="med-title">{title}</div>'
            f'<div class="med-footer" style="font-size:14px;">{_s(layer)}</div></div>',
            unsafe_allow_html=True)

    section_label(_s("gates_title"))
    finding(_s("gates_1"))
    finding(_s("gates_2"))

    codes, _ = run_query("""
        SELECT country_name, CAST(country_code AS INTEGER) AS comtrade, wb_country_code AS world_bank
        FROM gold.entities
        WHERE country_code <> wb_country_code
          AND wb_country_code NOT IN (0, 999)
        ORDER BY country_name
    """)
    st.dataframe(codes, hide_index=True, column_config={
        "country_name": _s("col_country"), "comtrade": "Comtrade", "world_bank": "World Bank",
    })

    section_label(_s("code_title"))
    col_layer, col_table = st.columns(2)
    layer = col_layer.selectbox(_s("pick_layer"), list(LAYERS), index=2,
                                format_func=LAYERS.get, key="sql_layer")
    tables = sorted(p.stem for p in (ETL_DIR / layer).glob("*.sql"))
    table = col_table.selectbox(_s("pick_table"), tables,
                                index=tables.index("trade_data"), key=f"sql_table_{layer}")
    st.code((ETL_DIR / layer / f"{table}.sql").read_text(encoding="utf-8"), language="sql")

thin_divider()
st.markdown(f"📓 [{_s('notebook')}]({GITHUB}/src/sql/analysis/trade_analysis.ipynb)")
