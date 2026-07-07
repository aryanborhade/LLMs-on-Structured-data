def model_recommendation_phase(target_information, preprocessing_code, preprocessing_findings, eda_code, eda_findings, visualization_code, visual_findings, ask_llm):
    model_context = f"""
TARGET INFORMATION: {target_information}
EDA FINDINGS: {eda_findings}
VISUALIZATION FINDINGS: {visual_findings}
"""
    model_recommendation_prompt = f"""
You are a Senior Machine Learning Engineer.
Context: {model_context}
Tasks:
1. Recommend the top 5 machine learning models suitable for this dataset.
2. Rank them from best to worst.
3. Explain why each model is suitable (advantages/disadvantages).
4. Recommend ONE final model for implementation.
Return only the recommendation.
"""
    model_recommendation = ask_llm(model_recommendation_prompt)

    with open("./outputs/model_recommendation.txt", "w", encoding="utf-8") as f:
        f.write(model_recommendation)

    return {
        "model_recommendation": model_recommendation
    }