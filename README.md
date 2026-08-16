# RobustML Lab — Interactive Adversarial Machine Learning Attack & Defense Framework

## Description
RobustML Lab is an interactive web application for demonstrating Adversarial Machine Learning attacks and defenses. This tool serves as an interactive adversarial-ML laboratory with real-time robustness visualization, model selection, attack/defense tuning, and comparisons.

## Virtual Environment Instructions
To set up this project locally:

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:
   - **Windows:** `venv\Scripts\activate`
   - **macOS/Linux:** `source venv/bin/activate`

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:
   ```bash
   streamlit run app.py
   ```

## Supported Datasets

The application is initially designed to support:
- Tabular CSV formats
- 100–100,000 rows
- 2–100 numerical input features (for adversarial perturbation experiments)
- One target column
- Binary classification
- Multi-class classification with 2–10 classes

**Not supported in the current release:**
- Images, Audio, Raw text/NLP
- Time-series forecasting, Regression, Reinforcement learning
- Arbitrarily huge datasets or highly categorical-heavy datasets

## Strict Phase-Gate Workflow
This project adheres to a strict phase-gate workflow.
- **DO NOT proceed to the next phase until the current phase is fully completed and verified.**
- At the end of every phase, the functionality is tested and verified against acceptance criteria.
- Progressing requires explicit authorization ("Proceed to Phase N").
