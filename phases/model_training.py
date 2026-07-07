import io
import contextlib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def model_training_phase(processed_df, target_information, model_recommendation, preprocessing_code, preprocessing_findings, eda_code, eda_findings, visualization_code, visual_findings, ask_llm, pd, np):
    training_context = f"""
TARGET INFORMATION: {target_information}
MODEL RECOMMENDATION: {model_recommendation}
EDA FINDINGS: {eda_findings}
"""
    training_prompt = f"""
You are a Senior Machine Learning Engineer.
Context: {training_context}
Generate executable Python code ONLY.
Requirements:
1. Prepare features and target. Encode categorical variables.
2. Perform train-test split.
3. Train the recommended model.
4. Predict on the test set.
5. Print Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
Rules:
- Use dataframe variable processed_df.
- Return executable Python code only, no markdown.
"""
    training_code = ask_llm(training_prompt)

    with open("./outputs/model_training_code.py", "w", encoding="utf-8") as f:
        f.write(training_code)

    execution_globals = {
        "processed_df": processed_df, "pd": pd, "np": np,
        "train_test_split": train_test_split, "LabelEncoder": LabelEncoder,
        "RandomForestClassifier": RandomForestClassifier, "LogisticRegression": LogisticRegression,
        "DecisionTreeClassifier": DecisionTreeClassifier, "XGBClassifier": XGBClassifier,
        "SVC": SVC, "KNeighborsClassifier": KNeighborsClassifier,
        "accuracy_score": accuracy_score, "precision_score": precision_score,
        "recall_score": recall_score, "f1_score": f1_score, "confusion_matrix": confusion_matrix
    }

    output_buffer = io.StringIO()
    with contextlib.redirect_stdout(output_buffer):
        code_to_exec = training_code.replace("```python", "").replace("```", "")
        exec(code_to_exec, execution_globals)

    training_results = output_buffer.getvalue()

    return {
        "training_code": training_code,
        "training_results": training_results
    }