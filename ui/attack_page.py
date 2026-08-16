import streamlit as st
import numpy as np
import pandas as pd
from attacks.evasion import FeaturePerturbationAttack, GaussianNoiseAttack, FeatureScalingAttack, FGSMAttack, evaluate_attack

def render_attack_page():
    st.header("Attack Lab")
    
    if 'experiment' not in st.session_state or 'clean_model' not in st.session_state:
        st.warning("Please complete the Model Lab (train a baseline model) first.")
        return
        
    exp = st.session_state['experiment']
    model_task = st.session_state.get('model_task')
    
    if model_task not in ["Classification", "Deep Learning"]:
        st.error("Phase 8 evasion attacks currently only support Classification and Deep Learning models.")
        return
        
    st.subheader("1. Configure Attack")
    
    attack_options = [
        "Feature Perturbation",
        "Gaussian Noise",
        "Feature Scaling Manipulation",
        "FGSM",
        "PGD"
    ]
    
    attack_type = st.selectbox("Attack Type", attack_options)
    
    if attack_type in ["FGSM", "PGD"] and model_task != "Deep Learning":
        st.error(f"The {attack_type} attack requires a differentiable model (e.g., PyTorch MLP). Please select a different attack or change your model in the Model Lab.")
        return
        
    st.markdown("#### Attack Parameters")
    col1, col2 = st.columns(2)
    
    attack_config = {}
    attacker = None
    
    with col1:
        if attack_type == "Feature Perturbation":
            st.info("Description: Adds bounded uniform noise to input features.")
            epsilon = st.slider("Epsilon (Max Noise)", 0.0, 2.0, 0.1, 0.05)
            attack_config = {"epsilon": epsilon}
            attacker = FeaturePerturbationAttack(epsilon=epsilon)
            
        elif attack_type == "Gaussian Noise":
            st.info("Description: Adds normally distributed noise to input features.")
            std_dev = st.slider("Standard Deviation", 0.0, 2.0, 0.1, 0.05)
            attack_config = {"std_dev": std_dev}
            attacker = GaussianNoiseAttack(std_dev=std_dev)
            
        elif attack_type == "Feature Scaling Manipulation":
            st.info("Description: Multiplies features by a scaling factor to shift distributions.")
            scale_factor = st.slider("Scale Factor", 0.1, 5.0, 1.5, 0.1)
            attack_config = {"scale_factor": scale_factor}
            attacker = FeatureScalingAttack(scale_factor=scale_factor)
            
        elif attack_type == "FGSM":
            st.info("Description: Fast Gradient Sign Method. Uses gradients of the loss w.r.t input to create targeted adversarial examples.")
            epsilon = st.slider("FGSM Epsilon (Perturbation Step)", 0.0, 1.0, 0.1, 0.01)
            attack_config = {"epsilon": epsilon}
            import torch.nn as nn
            criterion = nn.CrossEntropyLoss()
            attacker = FGSMAttack(epsilon=epsilon, model=st.session_state['clean_model'], criterion=criterion)
            
        elif attack_type == "PGD":
            st.info("Description: Projected Gradient Descent. Iteratively applies FGSM with a small step size, projecting back into the epsilon ball.")
            from attacks.evasion import PGDAttack
            epsilon = st.slider("PGD Epsilon (Max Perturbation)", 0.0, 1.0, 0.1, 0.01)
            alpha = st.slider("Alpha (Step Size)", 0.001, 0.2, 0.01, 0.005)
            iterations = st.number_input("Iterations", min_value=2, max_value=100, value=10)
            attack_config = {"epsilon": epsilon, "alpha": alpha, "iterations": iterations}
            import torch.nn as nn
            criterion = nn.CrossEntropyLoss()
            attacker = PGDAttack(epsilon=epsilon, alpha=alpha, iterations=iterations, model=st.session_state['clean_model'], criterion=criterion)
            
    with col2:
        n_samples = len(st.session_state['X_test'])
        st.info(f"Targeting {n_samples} test samples")
        
    if st.button("Run Attack") and attacker is not None:
        st.subheader("2. Attack Results")
        with st.spinner("Generating adversarial examples..."):
            
            try:
                X_adv, y_pred_adv, attack_metrics = evaluate_attack(
                    st.session_state['clean_model'],
                    st.session_state['X_test'],
                    st.session_state['y_test'],
                    attacker,
                    model_task
                )
                
                exp.attack_name = attack_type
                exp.attack_config = attack_config
                exp.attack_metrics = attack_metrics
                
                clean_acc = exp.clean_metrics['accuracy']
                adv_acc = attack_metrics['accuracy']
                acc_drop = clean_acc - adv_acc
                
                mcol1, mcol2, mcol3 = st.columns(3)
                mcol1.metric("Clean Accuracy", f"{clean_acc:.4f}")
                mcol2.metric("Attacked Accuracy", f"{adv_acc:.4f}", delta=f"{-acc_drop:.4f}", delta_color="inverse")
                mcol3.metric("Accuracy Drop", f"{acc_drop:.4f}")
                
                st.write("**Adversarial Confusion Matrix:**")
                st.dataframe(np.array(attack_metrics['confusion_matrix']))
                
                st.subheader("3. Perturbation Analysis")
                
                noise = X_adv - st.session_state['X_test']
                l2_norm = float(np.mean(np.linalg.norm(noise, axis=1)))
                l_inf_norm = float(np.mean(np.max(np.abs(noise), axis=1)))
                
                pcol1, pcol2 = st.columns(2)
                pcol1.metric("Avg L2 Perturbation", f"{l2_norm:.4f}")
                pcol2.metric("Avg L_inf Perturbation", f"{l_inf_norm:.4f}")
                
                st.markdown("#### Sample Inspection")
                sample_idx = st.number_input("Select Sample Index", min_value=0, max_value=n_samples-1, value=0)
                
                orig_sample = st.session_state['X_test'][sample_idx]
                adv_sample = X_adv[sample_idx]
                
                preprocessor = st.session_state['preprocessor']
                feature_names = preprocessor.feature_names if hasattr(preprocessor, 'feature_names') else [f"Feature {i}" for i in range(len(orig_sample))]
                
                df_compare = pd.DataFrame({
                    "Feature": feature_names[:len(orig_sample)],
                    "Original": orig_sample,
                    "Adversarial": adv_sample,
                    "Difference": adv_sample - orig_sample
                })
                
                st.dataframe(df_compare, use_container_width=True)
            except Exception as e:
                st.error(f"Attack failed: {str(e)}")
