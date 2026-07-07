import io
import contextlib
import pandas as pd
import numpy as np

def eda_phase(processed_df, processed_summary, preprocessing_code, preprocessing_logs, preprocessing_findings, ask_llm):
    eda_context = f"""
PREPROCESSING CODE: {preprocessing_code}
PREPROCESSING LOGS: {preprocessing_logs}
PREPROCESSING FINDINGS: {preprocessing_findings}
PROCESSED DATA SUMMARY: {processed_summary}
"""
    eda_prompt = f"""
You are a Senior Data Scientist.
eda context : {eda_context}
Generate executable Python code ONLY.
Use dataframe variable: processed_df
Tasks:
1. Print dataset shape and first five rows.
2. Descriptive stats for numerical and summary for categorical columns.
3. Distribution of every categorical column.
4. Correlation analysis on numerical columns.
5. Identify highly correlated numerical features.
6. Unique values for categorical columns with low cardinality.
Rules:
- Do not modify processed_df.
- Perform correlation analysis only on numerical columns.
- Use print() statements for all outputs.
- Return executable Python code only, no markdown.
"""
    eda_code = ask_llm(eda_prompt)

    with open("./outputs/eda_code.py", "w", encoding="utf-8") as f:
        f.write(eda_code)

    execution_globals = {"processed_df": processed_df, "pd": pd, "np": np}
    output_buffer = io.StringIO()
    
    with contextlib.redirect_stdout(output_buffer):
        code_to_exec = eda_code.replace("```python", "").replace("```", "")
        exec(code_to_exec, execution_globals)

    eda_results = output_buffer.getvalue()

    eda_interpret_prompt = f"""
You are a Senior Data Analyst.
PROCESSED DATA SUMMARY: {processed_summary}
PREPROCESSING FINDINGS: {preprocessing_findings}
EDA RESULTS: {eda_results}
Tasks:
1. Summarize characteristics, trends, and patterns.
2. Highlight significant feature statistics and distributions.
3. Explain notable correlations or relationships.
4. Identify features important for predictive modeling.
5. Provide business/domain insights based only on supplied results.
Keep summary professional and concise. Do not invent findings.
"""
    eda_findings = ask_llm(eda_interpret_prompt)

    with open("./outputs/eda_results.txt", "w", encoding="utf-8") as f:
        f.write(eda_findings)

    return {
        "eda_code": eda_code,
        "eda_results": eda_results,
        "eda_findings": eda_findings
    }