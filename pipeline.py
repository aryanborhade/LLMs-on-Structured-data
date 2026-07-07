import os

import pandas as pd
import numpy as np

from dotenv import load_dotenv
from google import genai

# -----------------------------
# Import all phases
# -----------------------------

from phases.preprocessing import preprocessing_phase
from phases.eda import eda_phase
from phases.target_detection import target_detection_phase
from phases.visualization import visualization_phase
from phases.model_recommendation import model_recommendation_phase
from phases.model_training import model_training_phase
from phases.model_evaluation import model_evaluation_phase
from phases.html_report import html_report_phase


# ============================================================
# Gemini Initialization
# ============================================================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# ============================================================
# Common LLM Function
# ============================================================

def ask_llm(prompt):

    response = client.models.generate_content(

        model="gemini-3.1-flash-lite",

        contents=prompt

    )

    return response.text


# ============================================================
# Summary Function
# ============================================================

def generate_summary(df):

    summary = f"""
DATASET SUMMARY

Shape:
{df.shape}

Columns:
{list(df.columns)}

Missing Values:
{df.isnull().sum().to_dict()}

Duplicate Rows:
{df.duplicated().sum()}

Data Types:
{df.dtypes.to_dict()}

Basic Statistics:
{df.describe(include='all').to_string()}
"""

    return summary


# ============================================================
# Main Pipeline
# ============================================================

def run_pipeline(uploaded_file):

    os.makedirs(
        "./outputs",
        exist_ok=True
    )

    os.makedirs(
        "./outputs/visualizations",
        exist_ok=True
    )

    # ---------------------------------------------------------
    # Load Dataset
    # ---------------------------------------------------------

    raw_df = pd.read_csv(
        uploaded_file
    )

    raw_summary = generate_summary(
        raw_df
    )

    # ---------------------------------------------------------
    # PREPROCESSING
    # ---------------------------------------------------------

    preprocessing_results = preprocessing_phase(

    raw_df=raw_df,

    ask_llm=ask_llm

    )   

    processed_df = preprocessing_results[
        "processed_df"
    ]

    processed_summary = preprocessing_results[
        "processed_summary"
    ]

        # ---------------------------------------------------------
    # EDA
    # ---------------------------------------------------------

    eda_results = eda_phase(

    processed_df=processed_df,

    processed_summary=processed_summary,

    preprocessing_code=preprocessing_results[
        "preprocessing_code"
    ],

    preprocessing_logs=preprocessing_results[
        "preprocessing_logs"
    ],

    preprocessing_findings=preprocessing_results[
        "preprocessing_findings"
    ],

    ask_llm=ask_llm

)

    # ---------------------------------------------------------
    # TARGET DETECTION
    # ---------------------------------------------------------

    target_results = target_detection_phase(

        processed_summary=processed_summary,

        preprocessing_code=preprocessing_results[
            "preprocessing_code"
        ],

        preprocessing_findings=preprocessing_results[
            "preprocessing_findings"
        ],

        eda_code=eda_results[
            "eda_code"
        ],

        eda_findings=eda_results[
            "eda_findings"
        ],

        ask_llm=ask_llm

    )

    # ---------------------------------------------------------
    # VISUALIZATION
    # ---------------------------------------------------------

    visualization_results = visualization_phase(

        processed_df=processed_df,

        processed_summary=processed_summary,

        preprocessing_code=preprocessing_results[
            "preprocessing_code"
        ],

        preprocessing_findings=preprocessing_results[
            "preprocessing_findings"
        ],

        eda_code=eda_results[
            "eda_code"
        ],

        eda_findings=eda_results[
            "eda_findings"
        ],

        target_information=target_results[
            "target_information"
        ],

        ask_llm=ask_llm,

        pd=pd,

        np=np

    )

    # ---------------------------------------------------------
    # MODEL RECOMMENDATION
    # ---------------------------------------------------------

    recommendation_results = model_recommendation_phase(

        target_information=target_results[
            "target_information"
        ],

        preprocessing_code=preprocessing_results[
            "preprocessing_code"
        ],

        preprocessing_findings=preprocessing_results[
            "preprocessing_findings"
        ],

        eda_code=eda_results[
            "eda_code"
        ],

        eda_findings=eda_results[
            "eda_findings"
        ],

        visualization_code=visualization_results[
            "visualization_code"
        ],

        visual_findings=visualization_results[
            "visual_findings"
        ],

        ask_llm=ask_llm

    )

        # ---------------------------------------------------------
    # MODEL TRAINING
    # ---------------------------------------------------------

    training_results = model_training_phase(

        processed_df=processed_df,

        target_information=target_results[
            "target_information"
        ],

        model_recommendation=recommendation_results[
            "model_recommendation"
        ],

        preprocessing_code=preprocessing_results[
            "preprocessing_code"
        ],

        preprocessing_findings=preprocessing_results[
            "preprocessing_findings"
        ],

        eda_code=eda_results[
            "eda_code"
        ],

        eda_findings=eda_results[
            "eda_findings"
        ],

        visualization_code=visualization_results[
            "visualization_code"
        ],

        visual_findings=visualization_results[
            "visual_findings"
        ],

        ask_llm=ask_llm,

        pd=pd,

        np=np

    )

    # ---------------------------------------------------------
    # MODEL EVALUATION
    # ---------------------------------------------------------

    evaluation_results = model_evaluation_phase(

        target_information=target_results[
            "target_information"
        ],

        model_recommendation=recommendation_results[
            "model_recommendation"
        ],

        training_results=training_results[
            "training_results"
        ],

        ask_llm=ask_llm

    )

    # ---------------------------------------------------------
    # HTML REPORT
    # ---------------------------------------------------------

    report_results = html_report_phase(

        preprocessing_findings=preprocessing_results[
            "preprocessing_findings"
        ],

        eda_findings=eda_results[
            "eda_findings"
        ],

        target_information=target_results[
            "target_information"
        ],

        visual_findings=visualization_results[
            "visual_findings"
        ],

        model_recommendation=recommendation_results[
            "model_recommendation"
        ],

        training_results=training_results[
            "training_results"
        ],

        model_findings=evaluation_results[
            "model_findings"
        ],

        ask_llm=ask_llm

    )

    # ---------------------------------------------------------
    # RETURN EVERYTHING TO STREAMLIT
    # ---------------------------------------------------------

    return {

        "preprocessing": preprocessing_results,

        "eda": eda_results,

        "target_detection": target_results,

        "visualization": visualization_results,

        "model_recommendation": recommendation_results,

        "model_training": training_results,

        "model_evaluation": evaluation_results,

        "html_report": report_results

    }