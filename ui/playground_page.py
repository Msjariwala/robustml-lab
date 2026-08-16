import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from attacks.evasion import FeaturePerturbationAttack, evaluate_attack
from defenses.preprocessing import InputSanitizationDefense, evaluate_defense

def render_playground_page():
    st.header("Interactive Robustness Playground")
    
    if 'experiment' not in st.session_state or 'clean_model' not in st.session_state:
        st.warning("Please train a baseline model in the Model Lab first.")
        return
        
    exp = st.session_state['experiment']
    
    if st.session_state.get('model_task') not in ["Classification", "Deep Learning"]:
        st.error("Playground currently supports Classification and Deep Learning models only.")
        return
        
    st.subheader("1. Configure Robustness Curve")
    
    st.markdown("Vary the attack strength continuously and observe the decay in performance.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        min_eps = st.number_input("Min Attack Strength (Epsilon)", min_value=0.0, max_value=5.0, value=0.0, step=0.1)
    with col2:
        max_eps = st.number_input("Max Attack Strength (Epsilon)", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
    with col3:
        steps = st.slider("Number of Steps", min_value=5, max_value=50, value=10)
        
    use_defense = False
    if exp.defense_name:
        use_defense = st.checkbox(f"Include Defense: {exp.defense_name} (Threshold: {exp.defense_config.get('clip_threshold', 'N/A')})", value=True)
        
    if st.button("Generate Robustness Curve"):
        with st.spinner("Running experiments across attack strengths..."):
            
            eps_values = np.linspace(min_eps, max_eps, steps)
            
            results = []
            
            clean_acc = exp.clean_metrics['accuracy']
            clean_f1 = exp.clean_metrics['f1']
            
            model = st.session_state['clean_model']
            X_test = st.session_state['X_test']
            y_test = st.session_state['y_test']
            model_task = st.session_state['model_task']
            
            for eps in eps_values:
                # 1. Attack
                if exp.attack_name == "Feature Perturbation":
                    attacker = FeaturePerturbationAttack(epsilon=eps)
                elif exp.attack_name == "Gaussian Noise":
                    from attacks.evasion import GaussianNoiseAttack
                    attacker = GaussianNoiseAttack(std_dev=eps)
                elif exp.attack_name == "Feature Scaling Manipulation":
                    from attacks.evasion import FeatureScalingAttack
                    attacker = FeatureScalingAttack(scale_factor=1.0 + eps) # eps represents deviation from 1
                elif exp.attack_name == "FGSM":
                    from attacks.evasion import FGSMAttack
                    import torch.nn as nn
                    criterion = nn.CrossEntropyLoss()
                    attacker = FGSMAttack(epsilon=eps, model=model, criterion=criterion)
                else:
                    attacker = FeaturePerturbationAttack(epsilon=eps) # fallback
                
                X_adv, _, attack_metrics = evaluate_attack(model, X_test, y_test, attacker, model_task)
                
                res = {
                    "Attack Strength (Epsilon)": float(eps),
                    "Clean Accuracy": clean_acc,
                    "Attacked Accuracy": attack_metrics['accuracy'],
                    "Clean F1": clean_f1,
                    "Attacked F1": attack_metrics['f1'],
                    "Attack Success Rate (Acc Drop)": max(0, clean_acc - attack_metrics['accuracy'])
                }
                
                # 2. Defend
                if use_defense:
                    from defenses.preprocessing import evaluate_defense
                    
                    if exp.defense_name == "Input Sanitization":
                        from defenses.preprocessing import InputSanitizationDefense
                        threshold = exp.defense_config.get('clip_threshold', 3.0)
                        defense = InputSanitizationDefense(clip_min=-threshold, clip_max=threshold)
                        _, _, defense_metrics = evaluate_defense(model, X_adv, y_test, defense, model_task)
                        res["Defended Accuracy"] = defense_metrics['accuracy']
                        res["Defended F1"] = defense_metrics['f1']
                        
                    elif exp.defense_name == "Robust Scaling":
                        from defenses.preprocessing import RobustScalingDefense
                        defense = RobustScalingDefense()
                        defense.fit(st.session_state['X_train'])
                        _, _, defense_metrics = evaluate_defense(model, X_adv, y_test, defense, model_task)
                        res["Defended Accuracy"] = defense_metrics['accuracy']
                        res["Defended F1"] = defense_metrics['f1']
                        
                    elif exp.defense_name == "Isolation Forest Anomaly Detection":
                        from defenses.preprocessing import IsolationForestDefense
                        contam = exp.defense_config.get('contamination', 0.05)
                        defense = IsolationForestDefense(contamination=contam)
                        defense.fit(st.session_state['X_train'])
                        _, _, defense_metrics = evaluate_defense(model, X_adv, y_test, defense, model_task)
                        res["Defended Accuracy"] = defense_metrics['accuracy']
                        res["Defended F1"] = defense_metrics['f1']
                        
                    elif exp.defense_name == "Duplicate Detection":
                        from defenses.preprocessing import DuplicateDetectionDefense
                        defense = DuplicateDetectionDefense()
                        _, _, defense_metrics = evaluate_defense(model, X_adv, y_test, defense, model_task)
                        res["Defended Accuracy"] = defense_metrics['accuracy']
                        res["Defended F1"] = defense_metrics['f1']
                        
                    else:
                        # Retraining and Poisoning defenses are computationally too heavy for the 10-step playground loop
                        # or don't apply to the Evasion test-set directly. We skip applying them in the loop.
                        res["Defended Accuracy"] = res["Attacked Accuracy"]
                        res["Defended F1"] = res["Attacked F1"]
                    
                results.append(res)
                
            df_results = pd.DataFrame(results)
            
            st.subheader("2. Robustness Curve")
            
            # Plotly Graph for Accuracy
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(x=df_results["Attack Strength (Epsilon)"], y=df_results["Clean Accuracy"], mode='lines', name='Clean', line=dict(dash='dash', color='green')))
            fig_acc.add_trace(go.Scatter(x=df_results["Attack Strength (Epsilon)"], y=df_results["Attacked Accuracy"], mode='lines+markers', name='Attacked', line=dict(color='red')))
            
            if use_defense:
                fig_acc.add_trace(go.Scatter(x=df_results["Attack Strength (Epsilon)"], y=df_results["Defended Accuracy"], mode='lines+markers', name='Defended', line=dict(color='blue')))
                
            fig_acc.update_layout(title="Model Accuracy vs Attack Strength", xaxis_title="Attack Strength (Epsilon)", yaxis_title="Accuracy", yaxis_range=[0, 1.05])
            
            st.plotly_chart(fig_acc, use_container_width=True)
            
            # Plotly Graph for F1
            fig_f1 = go.Figure()
            fig_f1.add_trace(go.Scatter(x=df_results["Attack Strength (Epsilon)"], y=df_results["Clean F1"], mode='lines', name='Clean', line=dict(dash='dash', color='green')))
            fig_f1.add_trace(go.Scatter(x=df_results["Attack Strength (Epsilon)"], y=df_results["Attacked F1"], mode='lines+markers', name='Attacked', line=dict(color='red')))
            
            if use_defense:
                fig_f1.add_trace(go.Scatter(x=df_results["Attack Strength (Epsilon)"], y=df_results["Defended F1"], mode='lines+markers', name='Defended', line=dict(color='blue')))
                
            fig_f1.update_layout(title="Model F1 Score vs Attack Strength", xaxis_title="Attack Strength (Epsilon)", yaxis_title="F1 Score", yaxis_range=[0, 1.05])
            
            st.plotly_chart(fig_f1, use_container_width=True)
            
            # Data table
            st.subheader("3. Detailed Results Data")
            st.dataframe(df_results, use_container_width=True)
