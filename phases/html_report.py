def html_report_phase(preprocessing_findings, eda_findings, target_information, visual_findings, model_recommendation, training_results, model_findings, ask_llm):
    report_context = f"""
PREPROCESSING: {preprocessing_findings}
EDA: {eda_findings}
TARGET: {target_information}
VISUALIZATION: {visual_findings}
RECOMMENDATION: {model_recommendation}
TRAINING: {training_results}
EVALUATION: {model_findings}
"""
    html_report_prompt = f"""
You are a Senior Data Science Consultant.
Below is the complete analysis of a structured dataset:
{report_context}
Create a professional HTML report.
Requirements:
- Add Executive Summary, Dataset Overview, and findings from all phases.
- Add Business Insights and Recommendations.
- Use proper HTML5 and inline CSS styling.
- HTML code should not be blank code should be generated compulsorily.
- Do not use markdown. Return ONLY valid HTML.
"""
    html_report = ask_llm(html_report_prompt)

    with open("./outputs/final_report.html", "w", encoding="utf-8") as f:
        f.write(html_report)

    return {
        "html_report": html_report
    }