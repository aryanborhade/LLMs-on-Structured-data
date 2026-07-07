import os
import io
import contextlib
import matplotlib.pyplot as plt

def visualization_phase(processed_df, processed_summary, preprocessing_code, preprocessing_findings, eda_code, eda_findings, target_information, ask_llm, pd, np):
    visualization_context = f"""
TARGET INFORMATION: {target_information}
PROCESSED DATA SUMMARY: {processed_summary}
PREPROCESSING FINDINGS: {preprocessing_findings}
EDA FINDINGS: {eda_findings}
"""
    visualization_prompt = f"""
You are a Senior Data Scientist.
Context: {visualization_context}
Generate Python code ONLY.
Tasks:
1. Generate meaningful visualizations based on the detected target variable.
2. Save every figure inside: ./outputs/visualizations/
Requirements:
- Use matplotlib only.
- Save every chart using plt.savefig() and close every figure after.
- Print filename after saving.
- Use dataframe variable processed_df.
- Return executable Python code only, no markdown.
"""
    visualization_code = ask_llm(visualization_prompt)

    with open("./outputs/visualization_code.py", "w", encoding="utf-8") as f:
        f.write(visualization_code)

    execution_globals = {"processed_df": processed_df, "pd": pd, "np": np, "plt": plt, "os": os}
    output_buffer = io.StringIO()
    
    with contextlib.redirect_stdout(output_buffer):
        code_to_exec = visualization_code.replace("```python", "").replace("```", "")
        exec(code_to_exec, execution_globals)

    visualization_logs = output_buffer.getvalue()

    visual_interpret_prompt = f"""
You are a Senior Data Analyst.
Target Detection: {target_information}
EDA Findings: {eda_findings}
Visualization Logs: {visualization_logs}
Tasks:
1. Explain generated visualizations.
2. Highlight business insights and relationships.
3. Give concise professional findings.
"""
    visual_findings = ask_llm(visual_interpret_prompt)

    with open("./outputs/visual_findings.txt", "w", encoding="utf-8") as f:
        f.write(visual_findings)

    return {
        "visualization_code": visualization_code,
        "visualization_logs": visualization_logs,
        "visual_findings": visual_findings
    }