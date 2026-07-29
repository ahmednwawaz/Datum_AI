"""Streamlit presentation layer for Datum.

A thin front end over the existing modules. It imports the same functions the
CLI calls and adds no analysis logic of its own, so what it displays is exactly
what `python -m datum ask` produces.

    streamlit run demo_app.py
"""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from datum.agent import DEGRADE_MODES, Degrade, answer_question
from datum.cache import CacheLayer
from datum.config import ROOT, ConfigError, load_settings
from datum.dataset import available_datasets, load_dataset
from datum.llm import ContractError, LLMClient, RefusalError
from datum.logging_setup import new_run_id, setup_logging
from eval.checks import verify_claims

st.set_page_config(
    page_title="Datum",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#4dd4c4"
VERDICT_STYLE = {
    "ok": ("#3fb950", "verified"),
    "transcription_error": ("#d29922", "value mismatch"),
    "fabricated_provenance": ("#f85149", "source not found"),
}

STYLES = """
<style>
:root { --accent: #4dd4c4; --line: #232b38; --muted: #8b97a8; --panel: #131822; }

/* Chrome */
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }

/* Hero */
.dl-hero {
  border: 1px solid var(--line); border-radius: 14px; padding: 22px 26px;
  background:
    radial-gradient(900px 220px at 0% 0%, rgba(77,212,196,.12), transparent 60%),
    linear-gradient(180deg, #141a24 0%, #10151d 100%);
  margin-bottom: 20px;
}
.dl-hero h1 {
  margin: 0; font-size: 1.85rem; font-weight: 700; letter-spacing: -.02em;
  background: linear-gradient(92deg, #eaf6f4 10%, var(--accent) 95%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.dl-hero p { margin: 8px 0 0; color: var(--muted); font-size: .94rem; max-width: 70ch; }
.dl-chips { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.dl-chip {
  font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .74rem;
  padding: 4px 10px; border-radius: 999px;
  border: 1px solid var(--line); background: #0f141c; color: #b6c2d2;
}
.dl-chip b { color: var(--accent); font-weight: 600; }

/* Metrics */
[data-testid="stMetric"] {
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 12px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] p {
  font-size: .72rem !important; letter-spacing: .09em; text-transform: uppercase;
  color: var(--muted) !important;
}
[data-testid="stMetricValue"] { font-size: 1.5rem !important; font-weight: 650; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
  height: 42px; padding: 0 18px; border-radius: 9px 9px 0 0;
  font-size: .9rem; color: var(--muted);
}
.stTabs [aria-selected="true"] { background: var(--panel); color: #eaf2f8 !important; }

/* Answer panel */
.dl-answer {
  border: 1px solid var(--line); border-left: 3px solid var(--accent);
  border-radius: 0 12px 12px 0; background: var(--panel);
  padding: 18px 22px; font-size: 1.02rem; line-height: 1.62; margin: 4px 0 6px;
}
.dl-refused { border-left-color: #d29922; }

/* Tables */
.dl-table { width: 100%; border-collapse: separate; border-spacing: 0;
  border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
  font-size: .87rem; }
.dl-table th {
  text-align: left; padding: 10px 14px; background: #0f141c; color: var(--muted);
  font-weight: 600; font-size: .72rem; letter-spacing: .08em; text-transform: uppercase;
  border-bottom: 1px solid var(--line);
}
.dl-table td { padding: 11px 14px; border-bottom: 1px solid #1b222d; vertical-align: middle; }
.dl-table tr:last-child td { border-bottom: none; }
.dl-table tr:hover td { background: #151b25; }
.dl-num { font-family: ui-monospace, Menlo, monospace; font-weight: 600; }
.dl-src { font-family: ui-monospace, Menlo, monospace; font-size: .8rem; color: #9db1c7; }

/* Badges */
.dl-badge {
  display: inline-block; padding: 3px 10px; border-radius: 999px;
  font-size: .73rem; font-weight: 600; white-space: nowrap;
}
.dl-pass { background: rgba(63,185,80,.14); color: #4ac25b; border: 1px solid rgba(63,185,80,.3); }
.dl-fail { background: rgba(248,81,73,.14); color: #ff6b62; border: 1px solid rgba(248,81,73,.3); }
.dl-warn { background: rgba(210,153,34,.14); color: #e0aa2f; border: 1px solid rgba(210,153,34,.3); }

/* Score bars for the degrade matrix */
.dl-bar { position: relative; height: 22px; background: #0f141c;
  border: 1px solid var(--line); border-radius: 6px; overflow: hidden; min-width: 90px; }
.dl-bar span { position: absolute; inset: 0 auto 0 0; display: block; }
.dl-bar em {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-style: normal; font-size: .76rem; font-weight: 650;
  font-family: ui-monospace, Menlo, monospace; color: #e8eef5;
  text-shadow: 0 1px 2px rgba(0,0,0,.6);
}

/* Misc */
.dl-note { color: var(--muted); font-size: .84rem; margin: 10px 2px 0; }
.dl-section { font-size: .78rem; letter-spacing: .1em; text-transform: uppercase;
  color: var(--muted); margin: 26px 0 10px; font-weight: 650; }
div[data-testid="stExpander"] details { border: 1px solid var(--line);
  border-radius: 10px; background: var(--panel); }
</style>
"""

st.markdown(STYLES, unsafe_allow_html=True)


# --- shared resources -------------------------------------------------------
# Cached so that Streamlit's per-interaction reruns do not reload datasets or
# rebuild the API client.

@st.cache_resource
def get_settings():
    setup_logging("WARNING")
    return load_settings()


@st.cache_resource
def get_caches(_cache_dir):
    return {
        "profile": CacheLayer(_cache_dir, "profile"),
        "answer": CacheLayer(_cache_dir, "answer"),
    }


@st.cache_resource
def get_dataset(name: str, _profile_cache):
    return load_dataset(name, _profile_cache)


@st.cache_resource
def get_client(_settings):
    return LLMClient(_settings)


def badge(text: str, kind: str = "pass") -> str:
    return f'<span class="dl-badge dl-{kind}">{html.escape(text)}</span>'


def score_bar(passed: int, total: int) -> str:
    pct = (passed / total * 100) if total else 0
    colour = "#3fb950" if pct >= 99 else "#d29922" if pct >= 50 else "#f85149"
    return (
        f'<div class="dl-bar"><span style="width:{pct:.0f}%;background:{colour};'
        f'opacity:.28"></span><em>{passed}/{total}</em></div>'
    )


try:
    settings = get_settings()
except ConfigError as exc:
    st.error(f"Configuration problem:\n\n{exc}")
    st.stop()

caches = get_caches(settings.cache_dir)


# --- sidebar ----------------------------------------------------------------

st.sidebar.markdown(
    f"<div style='font-size:1.3rem;font-weight:700;letter-spacing:-.02em;"
    f"color:{ACCENT}'>Datum</div>"
    "<div style='color:#8b97a8;font-size:.82rem;margin-bottom:14px'>"
    "verifiable data analysis</div>",
    unsafe_allow_html=True,
)

_datasets = available_datasets()
_default = _datasets.index("titanic") if "titanic" in _datasets else 0
dataset_name = st.sidebar.selectbox("Dataset", _datasets, index=_default)
mode = st.sidebar.selectbox(
    "Capability mode", DEGRADE_MODES,
    help="Each mode withholds one capability, to show that the evaluation "
         "harness detects the loss.",
)
use_cache = st.sidebar.toggle("Answer cache", value=True,
                              help="Turn off to force a live model call.")

if mode != "none":
    st.sidebar.warning(f"Degraded: `{mode}`", icon=":material/warning:")

st.sidebar.divider()
st.sidebar.markdown(
    f"<div class='dl-chip' style='display:block;margin-bottom:6px'>agent <b>{settings.system_model}</b></div>"
    f"<div class='dl-chip' style='display:block;margin-bottom:6px'>judge <b>{settings.judge_model}</b></div>"
    f"<div class='dl-chip' style='display:block;margin-bottom:6px'>degrade <b>{settings.tiny_model}</b></div>"
    f"<div class='dl-chip' style='display:block'>effort <b>{settings.effort}</b> · tools <b>{settings.max_tool_calls}</b></div>",
    unsafe_allow_html=True,
)

dataset = get_dataset(dataset_name, caches["profile"])
sheet = dataset.factsheet

st.markdown(
    f"""<div class="dl-hero">
      <h1>Datum</h1>
      <p>A question-driven data analyst agent. Every number in an answer carries a
      pointer to the query cell or statistic it came from, and each one is resolved
      and checked against that source.</p>
      <div class="dl-chips">
        <div class="dl-chip">dataset <b>{html.escape(dataset_name)}</b></div>
        <div class="dl-chip">rows <b>{sheet.row_count:,}</b></div>
        <div class="dl-chip">queryable <b>{sheet.column_count - len(sheet.pii_columns)}</b></div>
        <div class="dl-chip">withheld <b>{len(sheet.pii_columns)}</b></div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

ask_tab, profile_tab, results_tab = st.tabs(
    ["  Ask  ", "  Dataset profile  ", "  Evaluation results  "]
)


# --- ask --------------------------------------------------------------------

with ask_tab:
    suggestions = {
        "titanic": "What was the survival rate for women in third class?",
        "titanic_variant": "How many female passengers are recorded in this dataset?",
        "nyc311": "Which borough generated the most service requests, and how many?",
    }
    left, right = st.columns([6, 1], vertical_alignment="bottom")
    question = left.text_input(
        "Question",
        placeholder=suggestions.get(dataset_name, "Ask something about this dataset"),
        label_visibility="collapsed",
    )
    run = right.button("Ask", type="primary", width="stretch",
                       disabled=not question.strip())

    if run:
        new_run_id()
        client = get_client(settings)
        try:
            with st.spinner("Analysing..."):
                result = answer_question(
                    question.strip(), dataset, client, settings,
                    degrade=Degrade(mode),
                    answer_cache=caches["answer"] if use_cache else None,
                )
        except RefusalError as exc:
            st.error(f"The provider declined this request.\n\n{exc}")
            st.stop()
        except ContractError as exc:
            st.error(f"The model could not produce a valid answer.\n\n{exc}")
            st.stop()

        answer = result.answer
        verdicts = verify_claims(result, sheet)
        clean = all(v.status == "ok" for v in verdicts)

        cols = st.columns(4)
        cols[0].metric("Tool calls", result.tool_calls)
        cols[1].metric("Claims", len(answer.claims))
        cols[2].metric("Source", "cache" if result.cached else "live model")
        cols[3].metric("Elapsed", f"{result.elapsed_ms:,.0f} ms")

        st.markdown(
            f'<div class="dl-answer{" dl-refused" if answer.refused else ""}">'
            f'{html.escape(answer.answer_text).replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True,
        )
        if answer.refused:
            st.warning(f"Declined. {answer.refusal_reason or ''}", icon=":material/block:")

        if answer.claims:
            st.markdown('<div class="dl-section">Claim verification</div>',
                        unsafe_allow_html=True)
            rows = []
            for claim, verdict in zip(answer.claims, verdicts):
                ref = claim.derived_from
                source = (f"profile:{ref.path}" if ref.source == "profile"
                          else f"{ref.query_id}[{ref.row}].{ref.column}")
                colour, label = VERDICT_STYLE[verdict.status]
                kind = {"ok": "pass", "transcription_error": "warn",
                        "fabricated_provenance": "fail"}[verdict.status]
                rows.append(
                    f"<tr><td>{html.escape(claim.text)}</td>"
                    f"<td class='dl-num'>{claim.value:g}</td>"
                    f"<td style='color:#8b97a8'>{claim.unit}</td>"
                    f"<td class='dl-src'>{html.escape(source)}</td>"
                    f"<td class='dl-num' style='color:{colour}'>"
                    f"{html.escape(str(verdict.resolved))}</td>"
                    f"<td>{badge(label, kind)}</td></tr>"
                )
            st.markdown(
                "<table class='dl-table'><thead><tr>"
                "<th>Claim</th><th>Value</th><th>Unit</th>"
                "<th>Cited source</th><th>Source says</th><th>Verdict</th>"
                "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>",
                unsafe_allow_html=True,
            )
            if clean:
                st.markdown(
                    f"<div class='dl-note'>All {len(verdicts)} claims resolved to their "
                    "cited source and matched it.</div>", unsafe_allow_html=True)
            else:
                bad = [v for v in verdicts if v.status != "ok"]
                st.error(f"{len(bad)} claim(s) did not verify.", icon=":material/error:")

        if result.queries:
            st.markdown('<div class="dl-section">SQL executed</div>',
                        unsafe_allow_html=True)
            for record in result.queries.values():
                label = "failed" if record.error else f"{len(record.rows)} row(s)"
                with st.expander(f"{record.query_id} · {label}",
                                 expanded=len(result.queries) == 1):
                    st.code(record.sql, language="sql")
                    if record.error:
                        st.error(record.error)
                    elif record.rows:
                        st.dataframe(pd.DataFrame(record.rows), width="stretch",
                                     hide_index=True)

        if result.step_cap_hit:
            st.warning("The tool-call budget was exhausted before the analysis finished.")


# --- dataset profile --------------------------------------------------------

with profile_tab:
    cols = st.columns(4)
    cols[0].metric("Rows", f"{sheet.row_count:,}")
    cols[1].metric("Columns", sheet.column_count)
    cols[2].metric("Queryable", sheet.column_count - len(sheet.pii_columns))
    cols[3].metric("Withheld as PII", len(sheet.pii_columns))

    if sheet.pii_columns:
        st.markdown('<div class="dl-section">Withheld from the query surface</div>',
                    unsafe_allow_html=True)
        rows = "".join(
            f"<tr><td class='dl-src'>{html.escape(c.name)}</td>"
            f"<td style='color:#8b97a8'>{html.escape(c.pii_reason or '')}</td>"
            f"<td class='dl-num'>{c.distinct_count:,}</td></tr>"
            for c in sheet.columns.values() if c.is_candidate_pii
        )
        st.markdown(
            "<table class='dl-table'><thead><tr><th>Column</th>"
            "<th>Why it was withheld</th><th>Distinct</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='dl-note'>These columns are never loaded into the SQL table, "
            "so no query can return them however it is written. Their metadata "
            "remains available to the agent.</div>", unsafe_allow_html=True,
        )

    st.markdown('<div class="dl-section">Column statistics</div>', unsafe_allow_html=True)
    frame = pd.DataFrame([
        {
            "Column": c.name,
            "Kind": c.kind,
            "Nulls": c.null_count,
            "Null rate": round(c.null_rate, 4),
            "Distinct": c.distinct_count,
            "Mean": round(c.numeric.mean, 4) if c.numeric and c.numeric.mean is not None else None,
            "Withheld": "yes" if c.is_candidate_pii else "",
        }
        for c in sheet.columns.values()
    ])
    st.dataframe(frame, width="stretch", hide_index=True, height=380)

    with st.expander("Data dictionary"):
        st.markdown(dataset.dictionary)


# --- evaluation results -----------------------------------------------------

with results_tab:
    results_dir = ROOT / "results"
    files = sorted(results_dir.glob("*.json")) if results_dir.exists() else []

    if not files:
        st.info("No committed runs found under results/.")
    else:
        runs = {}
        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            runs[payload["mode"]] = payload

        order = [m for m in DEGRADE_MODES if m in runs]
        categories = sorted({c for r in runs.values() for c in r["by_category"]})

        st.markdown('<div class="dl-section">Regression detection</div>',
                    unsafe_allow_html=True)
        header = "".join(f"<th>{html.escape(m)}</th>" for m in order)
        body = []
        for category in categories:
            cells = []
            for m in order:
                bucket = runs[m]["by_category"].get(category)
                cells.append(f"<td>{score_bar(bucket['passed'], bucket['total'])}</td>"
                             if bucket else "<td>-</td>")
            body.append(f"<tr><td class='dl-src'>{html.escape(category)}</td>"
                        + "".join(cells) + "</tr>")
        totals = "".join(
            f"<td>{score_bar(runs[m]['passed'], runs[m]['total'])}</td>" for m in order
        )
        body.append(f"<tr><td style='font-weight:700'>TOTAL</td>{totals}</tr>")
        st.markdown(
            f"<table class='dl-table'><thead><tr><th>Category</th>{header}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>", unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='dl-note'>Each mode withholds one capability. The categories "
            "depending on it fail while the others hold, which is what shows the "
            "harness measures something specific rather than merely reacting.</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="dl-section">Inspect a run</div>', unsafe_allow_html=True)
        chosen = st.selectbox("Run", order, label_visibility="collapsed")
        run = runs[chosen]

        cols = st.columns(4)
        cols[0].metric("Passed", f"{run['passed']}/{run['total']}")
        cols[1].metric("Judge mean", f"{run['judge_mean']:.2f}" if run["judge_mean"] else "-")
        cols[2].metric("Fabricated provenance", run["claims"]["fabricated_provenance"])
        cols[3].metric("Transcription errors", run["claims"]["transcription_error"])

        for case in run["cases"]:
            mark = "PASS" if case["passed"] else "FAIL"
            with st.expander(f"{mark}  ·  {case['case_id']}  ·  {case['question'][:78]}"):
                st.markdown(badge(mark, "pass" if case["passed"] else "fail"),
                            unsafe_allow_html=True)
                st.markdown(
                    f'<div class="dl-answer">{html.escape(case["answer_text"] or "no answer text")}</div>',
                    unsafe_allow_html=True,
                )
                for check in case["checks"]:
                    if not check["passed"]:
                        st.error(f"**{check['name']}** — {check['detail'][:400]}")
                if case["judge_score"] is not None:
                    st.markdown(
                        f"<div class='dl-note'>Judge {case['judge_score']}/5 — "
                        f"{html.escape(case['judge_reason'])}</div>",
                        unsafe_allow_html=True,
                    )
