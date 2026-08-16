import streamlit as st
import numpy as np
import pandas as pd
from attacks.poisoning import LabelFlippingPoisoner, FeaturePoisoner, DuplicatePoisoner, OutlierInjectionPoisoner
from models.classifiers import get_classifier, train_and_evaluate_classifier
from models.deep_learning import train_and_evaluate_mlp

def render_poisoning_page():
    st.header("Poisoning Lab")
    
    if 'experiment' not in st.session_state or 'clean_model' not in st.session_state:
        st.warning("Please complete the Model Lab (train a baseline model) first.")
        return
        
    exp = st.session_state['experiment']
    model_task = st.session_state.get('model_task')
    
    if model_task not in ["Classification", "Deep Learning"]:
        st.error("Phase 10 poisoning attacks currently only support Classification and Deep Learning models.")
        return
        
    st.subheader("1. Configure Poisoning")
    
    attack_options = [
        "Label Flipping",
        "Feature Poisoning",
        "Duplicate Poisoning",
        "Outlier Injection"
    ]
    
    attack_type = st.selectbox("Poisoning Attack", attack_options)
    
    unique_classes = np.unique(st.session_state['y_train'])
    
    col1, col2, col3 = st.columns(3)
    
    poison_config = {}
    poisoner = None
    
    with col1:
        poison_rate = st.slider("Poison Ratio (%)", 0.0, 100.0, 5.0, 1.0) / 100.0
        
    with col2:
        if attack_type == "Label Flipping":
            st.info("Description: Flips labels of a specific class to degrade targeted performance.")
            source_class = st.selectbox("Source Class", unique_classes, index=0)
            with col3:
                target_class = st.selectbox("Target Class", unique_classes, index=1 if len(unique_classes)>1 else 0)
            poison_config = {"poison_rate": poison_rate, "source_class": source_class, "target_class": target_class}
            poisoner = LabelFlippingPoisoner(poison_rate=poison_rate, source_class=source_class, target_class=target_class)
            
        elif attack_type == "Feature Poisoning":
            st.info("Description: Adds large Gaussian noise to the features of random training samples, preserving labels.")
            noise_mult = st.slider("Noise Multiplier", 0.5, 10.0, 2.0, 0.5)
            poison_config = {"poison_rate": poison_rate, "noise_multiplier": noise_mult}
            poisoner = FeaturePoisoner(poison_rate=poison_rate, noise_multiplier=noise_mult)
            
        elif attack_type == "Duplicate Poisoning":
            st.info("Description: Injects duplicates of a specific class to severely alter class balance and bias the model.")
            target_class = st.selectbox("Target Class to Duplicate", unique_classes, index=0)
            poison_config = {"poison_rate": poison_rate, "target_class": target_class}
            poisoner = DuplicatePoisoner(poison_rate=poison_rate, target_class=target_class)
            
        elif attack_type == "Outlier Injection":
            st.info("Description: Injects extreme, unnatural out-of-distribution values labeled as a specific class.")
            target_class = st.selectbox("Assign Outliers to Class", unique_classes, index=0)
            with col3:
                extreme_val = st.number_input("Extreme Feature Value", min_value=-1000.0, max_value=1000.0, value=10.0)
            poison_config = {"poison_rate": poison_rate, "target_class": target_class, "extreme_value": extreme_val}
            poisoner = OutlierInjectionPoisoner(poison_rate=poison_rate, target_class=target_class, extreme_value=extreme_val)

    if st.button("Poison & Retrain") and poisoner is not None:
        st.subheader("2. Poisoning Results")
        with st.spinner("Poisoning data and retraining model..."):
            
            X_train_p, y_train_p, num_poisoned = poisoner.poison(
                st.session_state['X_train'], 
                st.session_state['y_train']
            )
            
            st.info(f"Affected/Injected {num_poisoned} samples in the training dataset.")
            
            st.session_state['X_train_p'] = X_train_p
            st.session_state['y_train_p'] = y_train_p
            
            # Retrain Model
            model_name = exp.model_name
            params = exp.model_config
            X_test = st.session_state['X_test']
            y_test = st.session_state['y_test']
            
            clean_model = st.session_state['clean_model']
            
            if model_task == "Deep Learning":
                import torch
                clean_model.eval()
                with torch.no_grad():
                    outputs = clean_model(torch.FloatTensor(st.session_state['X_train']))
                    _, y_pred_train_clean = torch.max(outputs, 1)
                y_pred_train_clean = y_pred_train_clean.numpy()
            elif model_task == "Classification":
                y_pred_train_clean = clean_model.predict(st.session_state['X_train'])
                
            from sklearn.metrics import accuracy_score
            clean_train_acc = accuracy_score(st.session_state['y_train'], y_pred_train_clean)
            
            # Train NEW model
            if model_task == "Classification":
                p_model = get_classifier(model_name, params)
                trained_p_model, p_test_metrics = train_and_evaluate_classifier(p_model, X_train_p, X_test, y_train_p, y_test)
                y_pred_train_p = trained_p_model.predict(X_train_p)
                
            elif model_task == "Deep Learning":
                trained_p_model, p_test_metrics = train_and_evaluate_mlp(params, X_train_p, X_test, y_train_p, y_test)
                import torch
                trained_p_model.eval()
                with torch.no_grad():
                    outputs = trained_p_model(torch.FloatTensor(X_train_p))
                    _, y_pred_train_p = torch.max(outputs, 1)
                y_pred_train_p = y_pred_train_p.numpy()
                
            poisoned_train_acc = accuracy_score(y_train_p, y_pred_train_p)
            clean_test_acc = exp.clean_metrics['accuracy']
            poisoned_test_acc = p_test_metrics['accuracy']
            
            # Update Experiment State
            exp.attack_name = f"Poisoning: {attack_type}"
            exp.attack_config = poison_config
            exp.attack_metrics = p_test_metrics
            
            st.markdown("### Performance Comparison")
            
            col4, col5, col6 = st.columns(3)
            col4.metric("Clean Train Acc", f"{clean_train_acc:.4f}")
            col5.metric("Poisoned Train Acc", f"{poisoned_train_acc:.4f}", delta=f"{poisoned_train_acc - clean_train_acc:.4f}", delta_color="inverse")
            
            st.divider()
            
            col7, col8, col9 = st.columns(3)
            col7.metric("Clean Test Acc (Baseline)", f"{clean_test_acc:.4f}")
            col8.metric("Poisoned Test Acc", f"{poisoned_test_acc:.4f}", delta=f"{poisoned_test_acc - clean_test_acc:.4f}", delta_color="inverse")
            
            st.write("**Clean-Test Confusion Matrix (After Poisoning):**")
            st.dataframe(np.array(p_test_metrics['confusion_matrix']))
