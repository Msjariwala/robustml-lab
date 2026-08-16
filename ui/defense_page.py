import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from defenses.preprocessing import (
    InputSanitizationDefense, RobustScalingDefense, IsolationForestDefense, 
    DuplicateDetectionDefense, KMeansSanitizationDefense, DBSCANSanitizationDefense,
    evaluate_defense, evaluate_poisoning_defense
)

def render_defense_page():
    st.header("Defense Lab")
    
    if 'experiment' not in st.session_state or st.session_state['experiment'].attack_metrics is None:
        st.warning("Please complete the Model Lab and an Attack Lab (Evasion or Poisoning) first.")
        return
        
    exp = st.session_state['experiment']
    is_poisoning = str(exp.attack_name).startswith("Poisoning")
    
    if is_poisoning and 'X_train_p' not in st.session_state:
        st.error("Poisoned training data not found. Please re-run the poisoning attack.")
        return
    
    st.subheader("1. Configure Defense")
    
    # We alter defense options based on whether we are defending against Poisoning or Evasion
    if is_poisoning:
        defense_options = [
            "Clustering: K-Means Training Data Sanitization",
            "Clustering: DBSCAN Training Data Sanitization",
            "Isolation Forest Anomaly Detection",
            "Duplicate Detection"
        ]
        st.info("You are currently defending against a **Poisoning Attack**. Defenses will filter the corrupted training data and retrain the model.")
    else:
        defense_options = [
            "Input Sanitization",
            "Robust Scaling",
            "Isolation Forest Anomaly Detection",
            "Duplicate Detection",
            "Noise Augmentation (Retraining)",
            "Adversarial Training (Retraining)"
        ]
        st.info("You are currently defending against an **Evasion Attack**. Defenses will act as pre-processors on the test data or retrain the model.")
    
    defense_type = st.selectbox("Defense Type", defense_options)
    
    col1, col2 = st.columns(2)
    defense_config = {}
    defense = None
    
    with col1:
        if defense_type == "Input Sanitization":
            threshold = st.slider("Clipping Threshold (±)", 0.1, 5.0, 3.0, 0.1)
            defense_config = {"clip_threshold": threshold}
            defense = InputSanitizationDefense(clip_min=-threshold, clip_max=threshold)
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Extreme Outlier Injection, Feature Scaling.")
                st.write("**Assumptions:** Clean data lies within bounded parameters.")
                st.write("**Compatible Attacks:** Outlier Injection, Feature Perturbation.")
                st.write("**Compatible Models:** All models.")
                st.write("**Computational Cost:** Very Low ($O(N)$).")
                st.write("**Limitations:** Destroys natural extreme values; easily bypassed by small noise.")
                
        elif defense_type == "Robust Scaling":
            st.info("Uses Interquartile Range (IQR) scaling which is naturally robust to outliers.")
            defense = RobustScalingDefense()
            defense.fit(st.session_state['X_train'])
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Feature Poisoning, Scaling Attacks.")
                st.write("**Assumptions:** The majority of the data is clean.")
                st.write("**Compatible Attacks:** Feature Scaling, Outlier Injection.")
                st.write("**Compatible Models:** Distance-based models (SVM, NN).")
                st.write("**Computational Cost:** Low ($O(N \\log N)$).")
                st.write("**Limitations:** Doesn't remove bad data, just scales it down.")
                
        elif defense_type == "Isolation Forest Anomaly Detection":
            contamination = st.slider("Expected Anomaly Rate (Contamination)", 0.01, 0.5, 0.05, 0.01)
            defense_config = {"contamination": contamination}
            defense = IsolationForestDefense(contamination=contamination)
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Evasion, Outlier Poisoning.")
                st.write("**Assumptions:** Malicious samples are distinct from the clean distribution.")
                st.write("**Compatible Attacks:** Outlier Injection, Feature Poisoning.")
                st.write("**Compatible Models:** All models (acts as a pre-filter).")
                st.write("**Computational Cost:** Moderate (Tree building).")
                st.write("**Limitations:** May drop legitimate but rare clean samples.")
                
        elif defense_type == "Duplicate Detection":
            st.info("Drops exact duplicate rows from the dataset before inference/training.")
            defense = DuplicateDetectionDefense()
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Duplicate Poisoning (Data Duplication).")
                st.write("**Assumptions:** Exact identical rows are malicious or redundant.")
                st.write("**Compatible Attacks:** Duplicate Poisoning.")
                st.write("**Compatible Models:** All models.")
                st.write("**Computational Cost:** Low (hash table lookup).")
                st.write("**Limitations:** Completely ineffective against noisy evasion/poisoning.")
                
        elif defense_type == "Noise Augmentation (Retraining)":
            from defenses.preprocessing import NoiseAugmentationDefense
            st.info("Injects Gaussian noise into training copies to smooth the decision boundary. Retrains model.")
            noise_std = st.slider("Augmentation Noise Std Dev", 0.01, 1.0, 0.1, 0.01)
            aug_ratio = st.slider("Augmentation Ratio", 0.1, 2.0, 1.0, 0.1)
            defense_config = {"noise_std": noise_std, "augmentation_ratio": aug_ratio}
            defense = NoiseAugmentationDefense(noise_std=noise_std, augmentation_ratio=aug_ratio)
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Evasion Attacks, Overfitting.")
                st.write("**Assumptions:** Adding noise creates a robust manifold around valid data points.")
                st.write("**Compatible Attacks:** Feature Perturbation, Gaussian Noise.")
                st.write("**Compatible Models:** Deep Learning, Classifiers.")
                st.write("**Computational Cost:** High (requires full model retraining).")
                st.write("**Limitations:** Reduces clean accuracy if noise is too high.")
                
        elif defense_type == "Adversarial Training (Retraining)":
            from defenses.preprocessing import AdversarialTrainingDefense
            st.info("Generates adversarial examples on the training set and explicitly trains the model to classify them correctly.")
            st.write(f"Will generate training adversaries using your active attack: **{exp.attack_name}**")
            defense_config = {"attack_name": exp.attack_name}
            
            import torch.nn as nn
            criterion = nn.CrossEntropyLoss()
            try:
                defense = AdversarialTrainingDefense(
                    attack_name=exp.attack_name, 
                    attack_config=exp.attack_config, 
                    model=st.session_state['clean_model'], 
                    criterion=criterion
                )
            except ValueError as e:
                st.error(str(e))
                defense = None
            
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Gradient-based Evasion Attacks (FGSM, PGD).")
                st.write("**Assumptions:** The model has sufficient capacity to learn adversarial boundaries.")
                st.write("**Compatible Attacks:** FGSM, PGD, Feature Perturbation.")
                st.write("**Compatible Models:** PyTorch MLP (Deep Learning).")
                st.write("**Computational Cost:** Very High (generates adversarial data during training phase).")
                st.write("**Limitations:** Vulnerable to black-box transfer attacks or different threat models.")
                
        elif defense_type == "Clustering: K-Means Training Data Sanitization":
            n_clusters = st.slider("Number of Clusters (K)", 2, 20, 5, 1)
            threshold_pct = st.slider("Distance Threshold Percentile (Drop above)", 80.0, 99.9, 95.0, 0.1)
            defense_config = {"n_clusters": n_clusters, "threshold_pct": threshold_pct}
            defense = KMeansSanitizationDefense(n_clusters=n_clusters, distance_threshold_percentile=threshold_pct)
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Feature Poisoning, Outlier Poisoning.")
                st.write("**Assumptions:** Clean data forms dense clusters; poisoned data lies far from cluster centers.")
                st.write("**Compatible Attacks:** Outlier Injection, Feature Poisoning.")
                st.write("**Compatible Models:** All models (filters training data).")
                st.write("**Computational Cost:** Moderate (K-Means convergence).")
                st.write("**Limitations:** Can fail if poison forms its own dense, highly structured cluster.")
                
        elif defense_type == "Clustering: DBSCAN Training Data Sanitization":
            eps = st.slider("DBSCAN Epsilon (Distance radius)", 0.1, 10.0, 2.0, 0.1)
            min_samples = st.slider("Min Samples (Cluster density)", 2, 50, 5, 1)
            defense_config = {"eps": eps, "min_samples": min_samples}
            defense = DBSCANSanitizationDefense(eps=eps, min_samples=min_samples)
            with st.expander("Defense Documentation"):
                st.write("**Threat Addressed:** Outlier Poisoning, Random Noise Poisoning.")
                st.write("**Assumptions:** Clean data is dense; poisoned data is sparse/noisy.")
                st.write("**Compatible Attacks:** Outlier Injection, Feature Poisoning.")
                st.write("**Compatible Models:** All models (filters training data).")
                st.write("**Computational Cost:** High for large datasets ($O(N^2)$ distance matrix).")
                st.write("**Limitations:** Very sensitive to hyperparameter tuning (eps).")
                
    if st.button("Apply Defense") and defense is not None:
        st.subheader("2. Defense Results")
        
        with st.spinner("Applying defense..."):
            
            if is_poisoning:
                try:
                    X_train_def, y_pred_def, defense_metrics, mask = evaluate_poisoning_defense(
                        st.session_state['X_train_p'],
                        st.session_state['y_train_p'],
                        st.session_state['X_test'],
                        st.session_state['y_test'],
                        defense,
                        st.session_state['model_task'],
                        exp.model_name,
                        exp.model_config
                    )
                    
                    if "Clustering" in defense_type and mask is not None:
                        st.write("#### 2D PCA Projection of Filtered Training Data")
                        st.write("Points marked as **'Potentially anomalous / suspicious sample'** were removed before retraining.")
                        
                        pca = PCA(n_components=2)
                        X_pca = pca.fit_transform(st.session_state['X_train_p'])
                        
                        df_pca = pd.DataFrame({
                            'PCA1': X_pca[:, 0],
                            'PCA2': X_pca[:, 1],
                            'Status': ['Clean/Accepted' if m else 'Potentially anomalous / suspicious sample' for m in mask]
                        })
                        
                        fig = px.scatter(df_pca, x='PCA1', y='PCA2', color='Status', 
                                         color_discrete_map={'Clean/Accepted': 'blue', 'Potentially anomalous / suspicious sample': 'red'},
                                         title="Clustering Defense Output")
                        st.plotly_chart(fig, use_container_width=True)
                        
                except Exception as e:
                    st.error(f"Poisoning Defense failed: {e}")
                    return
            else:
                try:
                    from attacks.evasion import FeaturePerturbationAttack, GaussianNoiseAttack, FeatureScalingAttack, FGSMAttack, PGDAttack
                    if exp.attack_name == "Feature Perturbation":
                        attacker = FeaturePerturbationAttack(epsilon=exp.attack_config['epsilon'])
                        X_adv = attacker.generate(st.session_state['X_test'])
                    elif exp.attack_name == "Gaussian Noise":
                        attacker = GaussianNoiseAttack(std_dev=exp.attack_config['std_dev'])
                        X_adv = attacker.generate(st.session_state['X_test'])
                    elif exp.attack_name == "Feature Scaling Manipulation":
                        attacker = FeatureScalingAttack(scale_factor=exp.attack_config['scale_factor'])
                        X_adv = attacker.generate(st.session_state['X_test'])
                    elif exp.attack_name == "FGSM":
                        import torch.nn as nn
                        criterion = nn.CrossEntropyLoss()
                        attacker = FGSMAttack(epsilon=exp.attack_config['epsilon'], model=st.session_state['clean_model'], criterion=criterion)
                        X_adv = attacker.generate(st.session_state['X_test'], st.session_state['y_test'])
                    elif exp.attack_name == "PGD":
                        import torch.nn as nn
                        criterion = nn.CrossEntropyLoss()
                        attacker = PGDAttack(
                            epsilon=exp.attack_config['epsilon'], 
                            alpha=exp.attack_config['alpha'],
                            iterations=exp.attack_config['iterations'],
                            model=st.session_state['clean_model'], 
                            criterion=criterion
                        )
                        X_adv = attacker.generate(st.session_state['X_test'], st.session_state['y_test'])
                    else:
                        X_adv = st.session_state['X_test']
                except Exception as e:
                    st.error(f"Failed to regenerate evasion attack context: {e}")
                    return
                    
                try:
                    if "(Retraining)" in defense_type:
                        from defenses.preprocessing import evaluate_retraining_defense
                        X_def, y_pred_def, defense_metrics = evaluate_retraining_defense(
                            st.session_state['X_train'],
                            st.session_state['y_train'],
                            X_adv,
                            st.session_state['y_test'],
                            defense,
                            st.session_state['model_task'],
                            exp.model_name,
                            exp.model_config
                        )
                    else:
                        if isinstance(defense, IsolationForestDefense):
                            defense.fit(st.session_state['X_train'])
                        
                        X_def, y_pred_def, defense_metrics = evaluate_defense(
                            st.session_state['clean_model'],
                            X_adv,
                            st.session_state['y_test'],
                            defense,
                            st.session_state['model_task']
                        )
                except Exception as e:
                    st.error(f"Evasion Defense failed: {e}")
                    return
            
            exp.defense_name = defense_type
            exp.defense_config = defense_config
            exp.defense_metrics = defense_metrics
            
            clean_acc = exp.clean_metrics['accuracy']
            adv_acc = exp.attack_metrics['accuracy']
            def_acc = defense_metrics['accuracy']
            
            acc_drop = clean_acc - adv_acc
            recovery = def_acc - adv_acc
            
            if 'samples_dropped' in defense_metrics and defense_metrics['samples_dropped'] > 0:
                st.warning(f"Defense flagged and dropped {defense_metrics['samples_dropped']} anomalous/duplicate samples.")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Clean Acc", f"{clean_acc:.4f}")
            col2.metric("Attacked Acc", f"{adv_acc:.4f}")
            col3.metric("Defended Acc", f"{def_acc:.4f}")
            col4.metric("Accuracy Drop", f"{acc_drop:.4f}")
            col5.metric("Recovery", f"{recovery:.4f}", delta=f"{recovery:.4f}")
            
            st.write("**Defended Confusion Matrix (On Test Data):**")
            st.dataframe(np.array(defense_metrics['confusion_matrix']))
