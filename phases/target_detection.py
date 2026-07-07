def target_detection_phase(processed_summary, preprocessing_code, preprocessing_findings, eda_code, eda_findings, ask_llm):
    target_context = f"""
PROCESSED DATA SUMMARY: {processed_summary}
PREPROCESSING FINDINGS: {preprocessing_findings}
EDA FINDINGS: {eda_findings}
"""
    target_detection_prompt = f"""
You are a Senior Machine Learning Engineer.
Context: {target_context}
Tasks:
1. Identify the most suitable target column for machine learning.
2. Identify the problem type: Classification or Regression.
3. Explain why this target was selected and if it appears balanced.
Return format:
Target Column:
Problem Type:
Reason:
"""
    target_information = ask_llm(target_detection_prompt)

    with open("./outputs/target_detection.txt", "w", encoding="utf-8") as f:
        f.write(target_information)

    return {
        "target_information": target_information
    }