import streamlit as st
import pandas as pd
from data.built_in import BUILTIN_DATASETS, load_builtin_dataset
from data.validation import DatasetValidator
from data.preprocessing import DataPreprocessor

def render_dataset_page():
    st.header("Dataset Lab")
    
    st.subheader("1. Select or Upload Dataset")
    
    data_source = st.radio("Data Source", ["Built-in Dataset", "Upload CSV"])
    
    df = None
    file_name = None
    
    if data_source == "Built-in Dataset":
        dataset_name = st.selectbox("Choose built-in dataset", BUILTIN_DATASETS)
        if dataset_name:
            df = load_builtin_dataset(dataset_name)
            file_name = dataset_name
            
    else:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                file_name = uploaded_file.name
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
                
    if df is not None:
        st.write(f"**Loaded Dataset:** {file_name}")
        st.dataframe(df.head(10))
        
        st.subheader("2. Configure Target")
        target_col = st.selectbox("Select Target Column", df.columns.tolist(), index=len(df.columns)-1)
        
        if st.button("Validate Dataset"):
            st.session_state['df'] = df
            st.session_state['target_col'] = target_col
            st.session_state['dataset_name'] = file_name
            
            validator = DatasetValidator(df, target_col)
            is_valid = validator.validate()
            st.session_state['is_valid'] = is_valid
            
            st.session_state['validator_errors'] = validator.errors
            st.session_state['validator_warnings'] = validator.warnings
            st.session_state['health_report'] = validator.health_report

        if 'is_valid' in st.session_state:
            st.subheader("3. Validation & Health Report")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Validation Status")
                if st.session_state['is_valid']:
                    st.success("✅ Dataset is valid and ready for experiments.")
                else:
                    st.error("❌ Dataset failed validation.")
                    
                if st.session_state['validator_errors']:
                    st.markdown("**Errors:**")
                    for err in st.session_state['validator_errors']:
                        st.markdown(f"- {err}")
                        
                if st.session_state['validator_warnings']:
                    st.markdown("**Warnings:**")
                    for warn in st.session_state['validator_warnings']:
                        st.markdown(f"- {warn}")
            
            with col2:
                st.markdown("### Dataset Health")
                for key, value in st.session_state['health_report'].items():
                    if key == "Class Distribution":
                        st.write("**Class Distribution:**")
                        st.json(value)
                    elif key == "Non-Numerical/Ignored Features":
                        if value:
                            st.write(f"**Non-Numerical Features:** {', '.join(value)}")
                        else:
                            st.write("**Non-Numerical Features:** None")
                    else:
                        st.write(f"**{key}:** {value}")
                        
            # Phase 2: Preprocessing UI
            if st.session_state['is_valid']:
                st.divider()
                st.subheader("4. Preprocessing")
                
                col_p1, col_p2 = st.columns(2)
                
                with col_p1:
                    test_size_pct = st.slider("Train/Test Split (% Test)", min_value=10, max_value=50, value=20, step=5)
                    random_seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42)
                    
                with col_p2:
                    scaling_method = st.selectbox("Scaling", ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"])
                    imputation_method = st.selectbox("Missing Values", ["Median Imputation", "Mean Imputation", "Constant (0)"])
                    
                if st.button("Apply Preprocessing"):
                    preprocessor = DataPreprocessor(
                        test_size=test_size_pct / 100.0,
                        random_state=random_seed,
                        scaling_method=scaling_method,
                        imputation_method=imputation_method
                    )
                    
                    try:
                        X_train, X_test, y_train, y_test = preprocessor.fit_transform(
                            st.session_state['df'], 
                            st.session_state['target_col']
                        )
                        
                        st.session_state['X_train'] = X_train
                        st.session_state['X_test'] = X_test
                        st.session_state['y_train'] = y_train
                        st.session_state['y_test'] = y_test
                        st.session_state['preprocessor'] = preprocessor
                        st.session_state['preprocessing_done'] = True
                        
                        st.success("✅ Preprocessing applied successfully!")
                        
                        st.markdown("### Processed Data Shapes")
                        st.write(f"- **X_train:** {X_train.shape}")
                        st.write(f"- **X_test:** {X_test.shape}")
                        st.write(f"- **y_train:** {y_train.shape}")
                        st.write(f"- **y_test:** {y_test.shape}")
                        
                    except Exception as e:
                        st.error(f"Preprocessing failed: {e}")
