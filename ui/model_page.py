import streamlit as st
import numpy as np

from models.classifiers import get_classifier, train_and_evaluate_classifier
from models.clustering import get_clustering_model, train_and_evaluate_clustering
from models.deep_learning import train_and_evaluate_mlp

def render_model_page():
    st.header("Model Lab")
    
    if 'preprocessing_done' not in st.session_state or not st.session_state['preprocessing_done']:
        st.warning("Please complete the Dataset validation and Preprocessing steps first in the 'Dataset Lab' page.")
        return
        
    X_train = st.session_state['X_train']
    X_test = st.session_state['X_test']
    y_train = st.session_state['y_train']
    y_test = st.session_state['y_test']
    
    st.subheader("1. Select Task and Model")
    
    task = st.selectbox("Task", ["Classification", "Clustering", "Deep Learning"])
    
    if task == "Classification":
        model_name = st.selectbox("Model", ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"])
        params = render_classification_hyperparameters(model_name)
    elif task == "Clustering":
        model_name = st.selectbox("Model", ["K-Means", "DBSCAN"])
        params = render_clustering_hyperparameters(model_name)
    elif task == "Deep Learning":
        model_name = "PyTorch MLP"
        params = render_dl_hyperparameters()
        
    if st.button("Train Model"):
        st.subheader("2. Baseline Results")
        with st.spinner("Training model..."):
            try:
                if task == "Classification":
                    model = get_classifier(model_name, params)
                    trained_model, metrics = train_and_evaluate_classifier(model, X_train, X_test, y_train, y_test)
                    
                elif task == "Clustering":
                    model = get_clustering_model(model_name, params)
                    trained_model, metrics = train_and_evaluate_clustering(model, X_train, X_test, y_train, y_test)
                    
                elif task == "Deep Learning":
                    trained_model, metrics = train_and_evaluate_mlp(params, X_train, X_test, y_train, y_test)
                
                # Store the model and metrics in session state
                st.session_state['clean_model'] = trained_model
                st.session_state['clean_metrics'] = metrics
                st.session_state['model_name'] = model_name
                st.session_state['model_task'] = task
                
                from evaluation.experiment import Experiment
                preprocessor = st.session_state['preprocessor']
                st.session_state['experiment'] = Experiment(
                    dataset_name=st.session_state.get('dataset_name', 'Loaded Dataset'),
                    preprocessing_config={
                        'test_size': preprocessor.test_size,
                        'random_state': preprocessor.random_state,
                        'scaling_method': preprocessor.scaling_method,
                        'imputation_method': preprocessor.imputation_method
                    },
                    model_name=model_name,
                    model_config=params,
                    clean_metrics=metrics,
                    random_seed=preprocessor.random_state
                )
                
                # Display metrics
                if task in ["Classification", "Deep Learning"]:
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                    col2.metric("Precision", f"{metrics['precision']:.4f}")
                    col3.metric("Recall", f"{metrics['recall']:.4f}")
                    col4.metric("F1 Score", f"{metrics['f1']:.4f}")
                    
                    st.write(f"**Training Time:** {metrics['training_time']:.4f} seconds")
                    
                    st.write("**Confusion Matrix:**")
                    st.dataframe(np.array(metrics['confusion_matrix']))
                    
                elif task == "Clustering":
                    col1, col2 = st.columns(2)
                    col1.metric("Silhouette Score", f"{metrics['silhouette_score']:.4f}")
                    col2.metric("Adjusted Rand Index", f"{metrics['adjusted_rand_index']:.4f}")
                    
                    st.write(f"**Training Time:** {metrics['training_time']:.4f} seconds")
                    
            except Exception as e:
                st.error(f"Error training model: {e}")

def render_classification_hyperparameters(model_name):
    params = {}
    st.markdown("### Hyperparameters")
    col1, col2 = st.columns(2)
    
    if model_name == "Logistic Regression":
        with col1:
            params['C'] = st.number_input("C (Inverse of regularization strength)", min_value=0.001, max_value=100.0, value=1.0)
        with col2:
            params['max_iter'] = st.number_input("Max Iterations", min_value=10, max_value=5000, value=100)
            
    elif model_name == "Decision Tree":
        with col1:
            max_d = st.number_input("Max Depth (0 for None)", min_value=0, max_value=100, value=0)
            params['max_depth'] = max_d if max_d > 0 else None
        with col2:
            params['min_samples_split'] = st.number_input("Min Samples Split", min_value=2, max_value=20, value=2)
            
    elif model_name == "Random Forest":
        with col1:
            params['n_estimators'] = st.number_input("Number of Estimators", min_value=10, max_value=1000, value=100)
            max_d = st.number_input("Max Depth (0 for None)", min_value=0, max_value=100, value=0)
            params['max_depth'] = max_d if max_d > 0 else None
        with col2:
            params['min_samples_split'] = st.number_input("Min Samples Split", min_value=2, max_value=20, value=2)
            
    elif model_name == "SVM":
        with col1:
            params['C'] = st.number_input("C (Regularization parameter)", min_value=0.001, max_value=100.0, value=1.0)
            params['kernel'] = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
        with col2:
            params['gamma'] = st.selectbox("Gamma", ["scale", "auto"])
            
    return params

def render_clustering_hyperparameters(model_name):
    params = {}
    st.markdown("### Hyperparameters")
    col1, col2 = st.columns(2)
    
    if model_name == "K-Means":
        with col1:
            params['n_clusters'] = st.number_input("Number of Clusters", min_value=2, max_value=50, value=8)
        with col2:
            params['max_iter'] = st.number_input("Max Iterations", min_value=10, max_value=1000, value=300)
            
    elif model_name == "DBSCAN":
        with col1:
            params['eps'] = st.number_input("Eps (maximum distance)", min_value=0.01, max_value=10.0, value=0.5)
        with col2:
            params['min_samples'] = st.number_input("Min Samples", min_value=1, max_value=50, value=5)
            
    return params

def render_dl_hyperparameters():
    params = {}
    st.markdown("### Hyperparameters")
    col1, col2 = st.columns(2)
    
    with col1:
        params['hidden_layers'] = st.number_input("Hidden Layers", min_value=1, max_value=10, value=2)
        params['hidden_units'] = st.number_input("Hidden Units per Layer", min_value=4, max_value=512, value=64)
        params['learning_rate'] = st.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=0.001, format="%.4f")
        
    with col2:
        params['epochs'] = st.number_input("Epochs", min_value=1, max_value=500, value=50)
        params['batch_size'] = st.selectbox("Batch Size", [16, 32, 64, 128, 256], index=1)
        
    return params
