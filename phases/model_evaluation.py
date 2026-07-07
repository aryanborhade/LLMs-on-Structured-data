def model_evaluation_phase(target_information, model_recommendation, training_results, ask_llm):
    model_evaluation_prompt = f"""
You are a Senior Machine Learning Consultant.
Target Information: {target_information}
Model Recommendation: {model_recommendation}
Training Results: {training_results}
Tasks:
1. Interpret the model performance.
2. Explain strengths and weaknesses.
3. Mention business impact.
4. State whether the model is ready for deployment.
Use only the supplied evaluation metrics.
"""
    model_findings = ask_llm(model_evaluation_prompt)

    with open("./outputs/model_findings.txt", "w", encoding="utf-8") as f:
        f.write(model_findings)

    return {
        "model_findings": model_findings
    }