import streamlit as st
import pandas as pd

def render_results_page():
    st.header("Results Engine")
    
    if 'experiment' not in st.session_state:
        st.warning("No experiment found. Please validate a dataset, apply preprocessing, and train a baseline model first.")
        return
        
    exp = st.session_state['experiment']
    
    st.subheader(f"Experiment Status - {exp.dataset_name}")
    st.write(f"**Timestamp:** {exp.timestamp}")
    st.write(f"**Random Seed:** {exp.random_seed}")
    
    # Preprocessing & Model summary
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Preprocessing")
        st.json(exp.preprocessing_config)
    with col2:
        st.markdown(f"### Model: {exp.model_name}")
        st.json(exp.model_config)
        if exp.attack_name:
            st.markdown(f"### Attack: {exp.attack_name}")
            st.json(exp.attack_config)
        if exp.defense_name:
            st.metric("Robustness Recovery", f"{exp.calculate_comparisons().get('robustness_recovery', 0.0):.2f}%", help="Percentage of the lost accuracy recovered by the defense.")
        
    st.divider()
    import copy
    
    if st.button("Save Experiment to Registry", type="primary"):
        if 'registry' not in st.session_state:
            st.session_state['registry'] = []
            
        saved_exp = copy.deepcopy(exp)
        st.session_state['registry'].append(saved_exp)
        st.success(f"Experiment {saved_exp.id} successfully saved to the Experiment Matrix!")
        
    import json
    import numpy as np

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NpEncoder, self).default(obj)

    report_text = f"RobustML Lab - Experiment Report\n"
    report_text += f"ID: {exp.id}\n"
    report_text += f"Dataset: {exp.dataset_name}\n"
    report_text += f"Model: {exp.model_name}\n"
    report_text += f"Attack: {exp.attack_name}\n"
    report_text += f"Defense: {exp.defense_name}\n\n"
    report_text += f"Clean Metrics: {json.dumps(exp.clean_metrics, indent=2, cls=NpEncoder) if exp.clean_metrics else 'None'}\n"
    report_text += f"Attack Metrics: {json.dumps(exp.attack_metrics, indent=2, cls=NpEncoder) if exp.attack_metrics else 'None'}\n"
    report_text += f"Defense Metrics: {json.dumps(exp.defense_metrics, indent=2, cls=NpEncoder) if exp.defense_metrics else 'None'}\n"
    
    st.download_button(
        label="Download Detailed Report (TXT)",
        data=report_text,
        file_name=f"experiment_report_{exp.id}.txt",
        mime="text/plain"
    )
        
    st.divider()
    
    # Results Table
    st.subheader("Performance Metrics")
    
    metrics_data = {"Metric": [], "Clean Baseline": []}
    
    has_attack = exp.attack_metrics is not None
    has_defense = exp.defense_metrics is not None
    
    if has_attack:
        metrics_data["Attacked"] = []
    if has_defense:
        metrics_data["Defended"] = []
        
    all_keys = set(exp.clean_metrics.keys())
    if has_attack:
        all_keys.update(exp.attack_metrics.keys())
    if has_defense:
        all_keys.update(exp.defense_metrics.keys())
        
    # Exclude non-numeric things like confusion_matrix
    numeric_keys = [k for k in all_keys if k != 'confusion_matrix']
    
    for k in numeric_keys:
        metrics_data["Metric"].append(k.capitalize().replace('_', ' '))
        
        val_clean = exp.clean_metrics.get(k, None)
        metrics_data["Clean Baseline"].append(f"{val_clean:.4f}" if isinstance(val_clean, float) else val_clean)
        
        if has_attack:
            val_att = exp.attack_metrics.get(k, None)
            metrics_data["Attacked"].append(f"{val_att:.4f}" if isinstance(val_att, float) else val_att)
        if has_defense:
            val_def = exp.defense_metrics.get(k, None)
            metrics_data["Defended"].append(f"{val_def:.4f}" if isinstance(val_def, float) else val_def)
            
    df_metrics = pd.DataFrame(metrics_data)
    st.dataframe(df_metrics, use_container_width=True)
    
    st.divider()
    
    # Comparisons
    comps = exp.calculate_comparisons()
    if comps:
        st.subheader("Robustness Analysis")
        col1, col2, col3 = st.columns(3)
        cols = [col1, col2, col3]
        idx = 0
        for k, v in comps.items():
            col = cols[idx % 3]
            if 'percentage' in k:
                col.metric(k.replace('_', ' ').capitalize(), f"{v:.2f}%")
            else:
                col.metric(k.replace('_', ' ').capitalize(), f"{v:.4f}")
            idx += 1
    else:
        st.info("Train an attack to see robustness comparisons.")
