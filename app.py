import streamlit as st
import pandas as pd
import streamlit.components.v1 as components
import os
import glob
from pipeline import run_pipeline

st.set_page_config(page_title="Automated Data Pipeline", layout="wide")

st.title("🤖 Automated Data Science Pipeline")
st.markdown("Upload a CSV file to automatically process, explore, visualize, and model the dataset using LLMs.")

# File Uploader
uploaded_file = st.file_uploader("Upload your CSV", type="csv")

if uploaded_file is not None:
    # 0. Data Loading Preview
    raw_df = pd.read_csv(uploaded_file)
    st.success(f"Dataset loaded successfully! Shape: {raw_df.shape}")
    
    # We must reset the file pointer to the beginning before passing it to the pipeline
    uploaded_file.seek(0)
    
    if st.button("Run Full Pipeline"):
        
        # Run the entire backend pipeline in one go
        with st.spinner("Executing Data Science Pipeline (this may take a few minutes)..."):
            results = run_pipeline(uploaded_file)
            st.success("Pipeline executed successfully!")

        # --- PHASE 1: PREPROCESSING ---
        with st.expander("1️⃣ Preprocessing Phase", expanded=True):
            tab1, tab2, tab3, tab4 = st.tabs(["Findings", "Execution Logs", "Generated Code", "Processed Data Summary"])
            
            with tab1:
                st.write(results["preprocessing"]["preprocessing_findings"])
            with tab2:
                st.code(results["preprocessing"]["preprocessing_logs"], language="text")
            with tab3:
                st.code(results["preprocessing"]["preprocessing_code"], language="python")
            with tab4:
                st.text(results["preprocessing"]["processed_summary"])
                
        # --- PHASE 2: EDA ---
        with st.expander("2️⃣ Exploratory Data Analysis", expanded=True):
            tab1, tab2, tab3 = st.tabs(["Findings", "EDA Results", "Generated Code"])
            
            with tab1:
                st.write(results["eda"]["eda_findings"])
            with tab2:
                st.code(results["eda"]["eda_results"], language="text")
            with tab3:
                st.code(results["eda"]["eda_code"], language="python")

        # --- PHASE 3: TARGET DETECTION ---
        with st.expander("3️⃣ Target Detection", expanded=True):
            tab1, = st.tabs(["Target Information"])
            
            with tab1:
                st.info(results["target_detection"]["target_information"])

        # --- PHASE 4: VISUALIZATION ---
        with st.expander("4️⃣ Visualization Generation", expanded=True):
            tab1, tab2, tab3, tab4 = st.tabs(["Findings", "Generated Plots", "Execution Logs", "Generated Code"])
            
            with tab1:
                st.write(results["visualization"]["visual_findings"])
            with tab2:
                viz_dir = "./outputs/visualizations/"
                if os.path.exists(viz_dir):
                    images = glob.glob(f"{viz_dir}/*.png")
                    cols = st.columns(3)
                    for i, img_path in enumerate(images):
                        with cols[i % 3]:
                            st.image(img_path, use_container_width=True)
            with tab3:
                st.code(results["visualization"]["visualization_logs"], language="text")
            with tab4:
                st.code(results["visualization"]["visualization_code"], language="python")

        # --- PHASE 5: MODEL RECOMMENDATION ---
        with st.expander("5️⃣ Model Recommendation", expanded=True):
            tab1, = st.tabs(["Recommendation Details"])
            
            with tab1:
                st.write(results["model_recommendation"]["model_recommendation"])

        # --- PHASE 6: MODEL TRAINING & EVALUATION ---
        with st.expander("6️⃣ Model Training & Evaluation", expanded=True):
            tab1, tab2, tab3 = st.tabs(["Evaluation Findings", "Training Results", "Generated Code"])
            
            with tab1:
                st.write(results["model_evaluation"]["model_findings"])
            with tab2:
                st.code(results["model_training"]["training_results"], language="text")
            with tab3:
                st.code(results["model_training"]["training_code"], language="python")

        # --- PHASE 7: FINAL HTML REPORT ---
        with st.expander("7️⃣ Final HTML Report", expanded=True):
            st.info("Scroll down to view the full HTML report below.")
            components.html(results["html_report"]["html_report"], height=800, scrolling=True)