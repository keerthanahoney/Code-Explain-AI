"""
CodeExplain AI — Streamlit Web Interface
========================================
Interactive Python code explanation and AST structural analysis dashboard.

Run from the project root:
    .\\venv\\Scripts\\streamlit.exe run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

# Ensure project root is importable when launched via `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.config import BASE_DIR
from src.prediction.codet5_explainer import CodeT5Explainer
from src.preprocessing.python_parser import (
    analyze_python_code,
    count_conditional_branches,
)

FINETUNED_CHECKPOINT_PATH: Path = (
    BASE_DIR
    / "models"
    / "runs"
    / "run_20261201_100920_548700"
    / "best_codet5_model"
)

SAMPLE_SNIPPETS: dict[str, str] = {
    "Custom (type or paste Python code)": "",
    "Simple Addition Function": (
        "def add(a, b):\n"
        "    return a + b"
    ),
    "Recursive Factorial": (
        "def factorial(n):\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    return n * factorial(n - 1)"
    ),
    "Binary Search (Loop + Conditions)": (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1"
    ),
    "BankAccount Class": (
        "class BankAccount:\n"
        "    def __init__(self, owner, balance=0.0):\n"
        "        self.owner = owner\n"
        "        self.balance = balance\n\n"
        "    def deposit(self, amount):\n"
        "        if amount <= 0:\n"
        "            raise ValueError('Amount must be positive')\n"
        "        self.balance += amount\n"
        "        return self.balance"
    ),
}


@st.cache_resource(show_spinner=False)
def load_explainer(model_path: str) -> CodeT5Explainer:
    """Load and cache the fine-tuned CodeT5Explainer once per server process."""
    ckpt = Path(model_path)
    if not ckpt.is_dir():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint directory not found: {ckpt}"
        )
    return CodeT5Explainer(model_name_or_path=str(ckpt))


def run_code_analysis(
    source_code: str,
    explainer: Optional[CodeT5Explainer],
) -> dict[str, Any]:
    """
    Validate Python syntax with AST and generate an AI summary when valid.
    Returns a structured UI payload for rendering without throwing uncaught errors.
    """
    if not isinstance(source_code, str) or not source_code.strip():
        ast_empty = analyze_python_code("")
        return {"status": "empty", "ast": ast_empty, "ai": None, "error": "Please enter Python code before clicking Explain Code."}

    ast_result = analyze_python_code(source_code)
    if not ast_result["valid_syntax"]:
        err = ast_result["syntax_error"]
        return {
            "status": "syntax_error",
            "ast": ast_result,
            "ai": None,
            "error": (
                f"Invalid Python syntax on line {err['line']}, column {err['column']}: "
                f"{err['message']}"
            ),
        }

    if explainer is None:
        return {
            "status": "inference_error",
            "ast": ast_result,
            "ai": None,
            "error": "CodeT5 model is unavailable. Check the checkpoint path and hardware logs.",
        }

    try:
        ai_result = explainer.explain_code(source_code)
    except Exception as exc:
        return {
            "status": "inference_error",
            "ast": ast_result,
            "ai": None,
            "error": f"Unexpected inference error: {exc}",
        }

    if not ai_result.get("success"):
        return {
            "status": "inference_error",
            "ast": ast_result,
            "ai": ai_result,
            "error": ai_result.get("error") or "CodeT5 inference failed.",
        }

    return {"status": "ok", "ast": ast_result, "ai": ai_result, "error": None}


def format_ast_copy_text(ast_result: dict[str, Any]) -> str:
    """Format the AST analysis dictionary into a clean copyable text report."""
    if not ast_result.get("valid_syntax"):
        return ast_result.get("summary", "Invalid Python syntax.")

    lines = [ast_result.get("summary", ""), ""]
    if ast_result["classes"]:
        lines.append("Classes:")
        for cls in ast_result["classes"]:
            bases = f"({', '.join(cls['bases'])})" if cls["bases"] else ""
            methods = ", ".join(cls["methods"]) if cls["methods"] else "none"
            lines.append(
                f"  - class {cls['name']}{bases} [lines {cls['line']}-{cls['end_line']}], methods: {methods}"
            )

    if ast_result["functions"]:
        lines.append("Functions / Methods:")
        for fn in ast_result["functions"]:
            prefix = "async def " if fn["is_async"] else "def "
            ret_ann = f" -> {fn['return_annotation']}" if fn["return_annotation"] else ""
            returns = (
                ", ".join(r["value"] for r in fn["returns"])
                if fn["returns"]
                else "none"
            )
            lines.append(
                f"  - {prefix}{fn['signature']}{ret_ann} [lines {fn['line']}-{fn['end_line']}], returns: {returns}"
            )

    if ast_result["loops"]:
        lines.append("Loops:")
        for lp in ast_result["loops"]:
            if lp["type"] in ("for", "async for"):
                desc = f"{lp['type']} {lp['target']} in {lp['iterable']}"
            else:
                desc = f"while {lp['condition']}"
            lines.append(f"  - line {lp['line']} ({lp['scope']}): {desc}")

    if ast_result["conditionals"]:
        lines.append("Conditionals:")
        for cond in ast_result["conditionals"]:
            elifs = (
                " | elif: "
                + ", ".join(
                    f"L{b['line']}: {b['condition']}"
                    for b in cond["elif_branches"]
                )
                if cond["elif_branches"]
                else ""
            )
            else_tag = " | else" if cond["has_else"] else ""
            lines.append(
                f"  - line {cond['line']} ({cond['scope']}): if {cond['condition']}{elifs}{else_tag}"
            )

    if ast_result["variables"]:
        lines.append(f"Variables: {', '.join(ast_result['variables'])}")

    if ast_result["imports"]:
        imp_strs = []
        for imp in ast_result["imports"]:
            if imp["type"] == "import":
                alias = f" as {imp['alias']}" if imp["alias"] else ""
                imp_strs.append(f"import {imp['module']}{alias}")
            else:
                imp_strs.append(f"from {imp['module']} import {', '.join(imp['names'])}")
        lines.append(f"Imports: {'; '.join(imp_strs)}")

    return "\n".join(lines).strip()


def _init_session_state() -> None:
    if "code_input" not in st.session_state:
        st.session_state["code_input"] = SAMPLE_SNIPPETS["Simple Addition Function"]
    if "sample_choice" not in st.session_state:
        st.session_state["sample_choice"] = "Simple Addition Function"
    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None


def _on_sample_change() -> None:
    choice = st.session_state.get("sample_choice", "Custom (type or paste Python code)")
    if choice != "Custom (type or paste Python code)":
        st.session_state["code_input"] = SAMPLE_SNIPPETS[choice]
        st.session_state["analysis_result"] = None


def _clear_editor() -> None:
    st.session_state["code_input"] = ""
    st.session_state["sample_choice"] = "Custom (type or paste Python code)"
    st.session_state["analysis_result"] = None


def _render_sidebar(explainer: Optional[CodeT5Explainer], load_error: Optional[str]) -> None:
    with st.sidebar:
        st.subheader("Model & Environment")
        st.caption(
            "Fine-tuned `Salesforce/codet5-small` checkpoint loaded directly from the run directory:"
        )
        st.code(
            "models/runs/run_20261201_100920_548700/best_codet5_model",
            language=None,
        )

        if load_error:
            st.error(f"Model load error: {load_error}")
        elif explainer is not None:
            info = explainer.get_model_info()
            col_a, col_b = st.columns(2)
            col_a.metric("Device", info["device"].upper())
            col_b.metric("Precision", "FP16" if info["fp16_enabled"] else "FP32")
            col_c, col_d = st.columns(2)
            col_c.metric("Parameters", f"{info['parameter_count'] / 1e6:.1f}M")
            col_d.metric("VRAM", f"{info['vram_allocated_mb']:.0f} MB")
            st.caption(f"GPU: `{info['gpu_name']}`")

        st.divider()
        st.markdown("**Prompt Configuration**")
        st.write("Uses the exact training prefix `summarize: ` (max 256 input tokens).")
        st.caption(
            "This model was trained on concise docstring summaries without comprehension-level prompts."
        )


def _render_ai_explanation(ai_result: dict[str, Any]) -> None:
    st.subheader("AI Explanation (Fine-Tuned CodeT5)")
    st.info(ai_result["explanation"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Generation Time", f"{ai_result.get('generation_time_sec', 0):.3f}s")
    m2.metric("Input Tokens", f"{ai_result.get('input_token_count', 0)} / 256")
    m3.metric("Output Tokens", str(ai_result.get("output_token_count", 0)))

    if ai_result.get("truncated"):
        st.warning(
            "Input exceeded 256 tokens and was truncated before inference; summary may omit later lines."
        )

    st.caption("Copy AI Explanation (use the copy button on the right):")
    st.code(ai_result["explanation"], language=None)


def _render_ast_analysis(ast_result: dict[str, Any]) -> None:
    st.subheader("AST Structural Code Analysis")
    st.caption(ast_result["summary"])

    branch_count = ast_result.get(
        "conditional_branch_count",
        count_conditional_branches(ast_result["conditionals"]),
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Functions", len(ast_result["functions"]))
    c2.metric("Classes", len(ast_result["classes"]))
    c3.metric("Loops", len(ast_result["loops"]))
    c4.metric("Conditionals", branch_count)

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Lines", ast_result["line_count"])
    c6.metric("Variables", len(ast_result["variables"]))
    c7.metric("Returns", len(ast_result["return_statements"]))
    c8.metric("Imports", len(ast_result["imports"]))

    tab_fn, tab_cls, tab_ctrl, tab_vars, tab_copy = st.tabs(
        ["Functions & Params", "Classes", "Loops & Conditions", "Variables & Imports", "Copy AST Report"]
    )

    with tab_fn:
        if not ast_result["functions"]:
            st.caption("No functions or methods found.")
        for fn in ast_result["functions"]:
            kind_label = "async function" if fn["is_async"] else "function"
            scope_note = f" in `{fn['parent_class']}`" if fn["parent_class"] else ""
            ret_ann = f" -> {fn['return_annotation']}" if fn["return_annotation"] else ""
            st.markdown(
                f"**`{fn['signature']}{ret_ann}`** ({kind_label}{scope_note}, lines {fn['line']}–{fn['end_line']})"
            )
            if fn["argument_details"]:
                st.dataframe(fn["argument_details"], width="stretch", hide_index=True)
            else:
                st.caption("Parameters: none")
            if fn["returns"]:
                ret_text = ", ".join(f"`{r['value']}` (line {r['line']})" for r in fn["returns"])
                st.markdown(f"Return statements: {ret_text}")

    with tab_cls:
        if not ast_result["classes"]:
            st.caption("No classes found.")
        for cls in ast_result["classes"]:
            bases = f"({', '.join(cls['bases'])})" if cls["bases"] else ""
            methods = ", ".join(f"`{m}`" for m in cls["methods"]) if cls["methods"] else "none"
            st.markdown(
                f"**`class {cls['name']}{bases}`** (lines {cls['line']}–{cls['end_line']}) — Methods: {methods}"
            )

    with tab_ctrl:
        st.markdown("**Loops**")
        if ast_result["loops"]:
            st.dataframe(ast_result["loops"], width="stretch", hide_index=True)
        else:
            st.caption("No loops detected.")

        st.markdown("**Conditionals**")
        if ast_result["conditionals"]:
            cond_rows = [
                {
                    "line": c["line"],
                    "scope": c["scope"],
                    "if_condition": c["condition"],
                    "elif_count": len(c["elif_branches"]),
                    "elif_conditions": (
                        "; ".join(f"L{b['line']}: {b['condition']}" for b in c["elif_branches"])
                        if c["elif_branches"]
                        else "none"
                    ),
                    "branches": c.get("branch_count", 1 + len(c["elif_branches"])),
                    "has_else": c["has_else"],
                }
                for c in ast_result["conditionals"]
            ]
            st.dataframe(cond_rows, width="stretch", hide_index=True)
        else:
            st.caption("No conditional branches detected.")

    with tab_vars:
        st.markdown("**Variables**")
        if ast_result["variable_details"]:
            st.dataframe(ast_result["variable_details"], width="stretch", hide_index=True)
        else:
            st.caption("No variable assignments detected.")

        st.markdown("**Imports**")
        if ast_result["imports"]:
            st.dataframe(ast_result["imports"], width="stretch", hide_index=True)
        else:
            st.caption("No imports detected.")

    with tab_copy:
        st.caption("Copy structural AST summary:")
        st.code(format_ast_copy_text(ast_result), language="text")


def main() -> None:
    st.set_page_config(
        page_title="CodeExplain AI",
        page_icon="</>",
        layout="wide",
    )

    _init_session_state()

    load_error: Optional[str] = None
    explainer: Optional[CodeT5Explainer] = None
    try:
        with st.spinner("Loading fine-tuned CodeT5 model..."):
            explainer = load_explainer(str(FINETUNED_CHECKPOINT_PATH))
    except Exception as exc:
        load_error = str(exc)

    _render_sidebar(explainer, load_error)

    st.title("CodeExplain AI")
    st.caption(
        "Intelligent Python Source Code Understanding using Python AST Analysis + Fine-Tuned CodeT5-small"
    )

    st.selectbox(
        "Load a sample Python snippet (optional)",
        options=list(SAMPLE_SNIPPETS.keys()),
        key="sample_choice",
        on_change=_on_sample_change,
    )

    source_code = st.text_area(
        "Python Source Code",
        key="code_input",
        height=260,
        placeholder="Paste or type a Python function, class, or snippet here...",
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        explain_clicked = st.button(
            "Explain Code",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        st.button(
            "Clear",
            on_click=_clear_editor,
            use_container_width=True,
        )

    if source_code.strip():
        with st.expander("Copy Source Code"):
            st.code(source_code, language="python")

    if explain_clicked:
        with st.spinner("Analyzing Python AST and generating AI explanation..."):
            st.session_state["analysis_result"] = run_code_analysis(source_code, explainer)

    result = st.session_state.get("analysis_result")
    if result is not None:
        st.divider()
        status = result["status"]
        if status == "empty":
            st.warning(result["error"])
        elif status == "syntax_error":
            err = result["ast"]["syntax_error"]
            st.error(result["error"])
            if err.get("text"):
                st.code(err["text"], language="python")
        elif status == "inference_error":
            st.error(result["error"])
            _render_ast_analysis(result["ast"])
        elif status == "ok":
            left_col, right_col = st.columns([1, 1.35], gap="large")
            with left_col:
                _render_ai_explanation(result["ai"])
            with right_col:
                _render_ast_analysis(result["ast"])


if __name__ == "__main__":
    main()
