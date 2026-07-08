📊 LLMs on Structured Data

An end-to-end automated Machine Learning and analytics platform powered by LLMs. This system accepts raw tabular CSV datasets and autonomously orchestrates data preprocessing, exploratory analysis, target detection, model execution, and comprehensive evaluation.

📺 Project Demonstration

Click below link to watch a full walkthrough of the system processing a live dataset, evaluating models, and generating the final HTML report.

[https://github.com/user-attachments/assets/b9fffdb3-85f2-4fef-a666-47992558c6bf](url)

💡 The Problem It Solves

The Manual Bottleneck: Traditional Data Science workflows (preprocessing, EDA, model training and evaluation) take 8 to 10 days of repetitive manual coding.

The Context Window Trap: Directly feeding massive structured datasets (like CSVs or SQL databases) into LLMs is impossible due to strict token limits and                               context window restrictions. It also poses severe data privacy and hallucination risks.

The Agentic Solution: Instead of sending the data to the LLM, this architecture sends the metadata. The LLM acts as a reasoning agent, generating the                                necessary Python code. The code is then executed locally. This entirely bypasses context limits, solves the token problem, and reduces                         an 8-day task to seconds.

Model Agnostic Flexibility: The architecture is designed to be flexible. You can easily swap the API key to use paid models (OpenAI, Gemini, Anthropic) or                                 local open-source models (via Ollama) depending on enterprise privacy and budget requirements.

🚀 Features

Modular Architecture: Clean separation of concerns with a centralized orchestration pipeline (pipeline.py) routing data to specialized phase modules.

Safe State Management: Utilizes Python's exec() within isolated namespaces (execution_globals) and captures stdout buffers to safely evaluate dynamically                             generated LLM code.

Interactive UI: Built with Streamlit for a clean, tabbed interface to review execution logs, generated code, and final results.

Automated Reporting: Generates a standalone HTML dashboard wrapping the entire analytical workflow.

🛠️ Tech Stack

Frontend: Streamlit

Backend: Native Python (Dependency Injection Architecture)

AI/LLM: Google Gemini API (Adaptable to any Open-Source/Paid API)

ML Libraries: Pandas, Numpy, Scikit-Learn, XGBoost, Matplotlib

⚙️ How to Run Locally

Clone the repository:

git clone https://github.com/aryanborhade/LLMs-on-Structured-Data.git

cd LLMs-on-Structured-Data

Install dependencies:

pip install -r requirements.txt


Set up your API Key:
Create a .env file in the root directory and add your API key:

GEMINI_API_KEY=your_actual_api_key_here


Run the Streamlit app:

streamlit run app.py
