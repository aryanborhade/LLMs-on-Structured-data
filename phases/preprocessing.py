import os
import io
import contextlib
import pandas as pd
import numpy as np

def generate_summary(df):
    """Helper for processed_df summary since pipeline.py only handles raw_df summary."""
    return f"""
DATASET SUMMARY
Shape: {df.shape}
Columns: {list(df.columns)}
Missing Values: {df.isnull().sum().to_dict()}
Duplicate Rows: {df.duplicated().sum()}
Data Types: {df.dtypes.to_dict()}
Basic Statistics: {df.describe(include='all').to_string()}
"""

def preprocessing_phase(raw_df, ask_llm):
    os.makedirs("./outputs", exist_ok=True)
    
    # We pass raw_df summary here since it's used in the prompt
    raw_summary = generate_summary(raw_df)
    
    preprocessing_prompt = f"""
You are a Senior Data Scientist.
Dataset Summary:
{raw_summary}
Generate Python code ONLY.
Requirements:
1. Create: processed_df = raw_df.copy()
2. Handle missing values (Numeric → median, Categorical → mode)
3. Remove duplicate rows.
4. Handle outliers using IQR clipping.
5. Never use inplace=True.
6. Print missing values before/after and shape.
Rules:
- Input dataframe name: raw_df
- Output dataframe name: processed_df
- Return executable Python code only
- No explanations, remove code blocks
"""
    preprocessing_code = ask_llm(preprocessing_prompt)
    
    with open("./outputs/preprocessing_code.py", "w", encoding="utf-8") as f:
        f.write(preprocessing_code)

    execution_globals = {"raw_df": raw_df, "pd": pd, "np": np}
    output_buffer = io.StringIO()
    
    with contextlib.redirect_stdout(output_buffer):
        code_to_exec = preprocessing_code.replace("```python", "").replace("```", "")
        exec(code_to_exec, execution_globals)

    processed_df = execution_globals["processed_df"]
    preprocessing_logs = output_buffer.getvalue()
    processed_summary = generate_summary(processed_df)

    preprocessing_interpret_prompt = f"""
You are a Senior Data Analyst.
Preprocessing Code used: {preprocessing_code}
Execution Logs: {preprocessing_logs}
Dataset Before: {raw_summary}
Dataset After: {processed_summary}
Tasks:
1. Summarize preprocessing steps.
2. Explain missing value handling.
3. Explain duplicate handling.
4. Explain outlier treatment.
5. Explain data quality improvements.
6. Give concise professional findings.
"""
    preprocessing_findings = ask_llm(preprocessing_interpret_prompt)

    with open("./outputs/preprocessing_results.txt", "w", encoding="utf-8") as f:
        f.write(preprocessing_findings)

    return {
        "processed_df": processed_df,
        "processed_summary": processed_summary,
        "preprocessing_code": preprocessing_code,
        "preprocessing_logs": preprocessing_logs,
        "preprocessing_findings": preprocessing_findings
    }