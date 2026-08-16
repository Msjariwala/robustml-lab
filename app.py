import streamlit as st
from ui.dataset_page import render_dataset_page
from ui.model_page import render_model_page
from ui.attack_page import render_attack_page
from ui.poisoning_page import render_poisoning_page
from ui.defense_page import render_defense_page
from ui.playground_page import render_playground_page
from ui.results_page import render_results_page
from ui.matrix_page import render_matrix_page
from ui.analytics_page import render_analytics_page

# Configure the Streamlit page
st.set_page_config(
    page_title="RobustML Lab",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.sidebar.title("Navigation")
    
    pages = {
        "Project Info": render_project_info,
        "Dataset Lab": render_dataset_page,
        "Model Lab": render_model_page,
        "Evasion Attack Lab": render_attack_page,
        "Poisoning Lab": render_poisoning_page,
        "Defense Lab": render_defense_page,
        "Robustness Playground": render_playground_page,
        "Results Engine": render_results_page,
        "Experiment Matrix": render_matrix_page,
        "Analytics Dashboard": render_analytics_page
    }
    
    selection = st.sidebar.radio("Go to", list(pages.keys()))
    
    st.sidebar.divider()
    
    if st.sidebar.button("Reset Current Experiment", type="secondary"):
        from evaluation.experiment import Experiment
        st.session_state['experiment'] = Experiment()
        for key in ['X_train', 'X_test', 'y_train', 'y_test', 'clean_model', 'model_task', 'X_train_p', 'y_train_p']:
            if key in st.session_state:
                del st.session_state[key]
        st.sidebar.success("Experiment state completely reset.")
        st.rerun()
        
    st.sidebar.caption("RobustML Lab v1.0 | Fixed Random State: 42")
    
    page = pages[selection]
    page()

def render_project_info():
    st.title("RobustML Lab — Interactive Adversarial Machine Learning Attack & Defense Framework")
    st.write("Welcome to the RobustML Lab. This application serves as an interactive adversarial-ML laboratory.")
    
    st.header("Project Description")
    st.write("""
    The application allows for dataset validation, model selection, hyperparameter tuning, attack-strength tuning, defense configuration, real-time/interactive robustness visualization, and comparison of clean vs attacked vs defended performance.
    """)

    st.header("Supported Dataset Limitations")
    st.write("""
    **Supported:**
    - Tabular CSV
    - 100–100,000 rows
    - 2–100 numerical input features
    - One target column
    - Binary classification
    - Multi-class classification with 2–10 classes
    
    **Not Supported Yet:**
    - Images, Audio, Raw text/NLP
    - Time-series forecasting, Regression, Reinforcement learning
    - Categorical-heavy datasets or arbitrarily huge datasets
    """)

    st.header("Development Workflow")
    st.warning("""
    **Strict Phase-Gate Workflow:**
    This project is implemented in phases. Do not proceed to the next phase until the current phase is fully completed and verified.
    """)

if __name__ == "__main__":
    main()
