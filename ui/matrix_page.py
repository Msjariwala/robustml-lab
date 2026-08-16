import streamlit as st
import pandas as pd

def render_matrix_page():
    st.header("20x20 Experiment Matrix")
    
    st.markdown("""
    This registry acts as the final assignment tracker. 
    It logs all saved experimental configurations, ensuring you can demonstrate the required 
    20 attack experiments and 20 defense strategies in a reproducible manner.
    """)
    
    if 'registry' not in st.session_state or len(st.session_state['registry']) == 0:
        st.info("No experiments have been saved to the registry yet. Run attacks and defenses, then click 'Save Experiment to Registry' in the Results Engine.")
        return
        
    registry = st.session_state['registry']
    df = pd.DataFrame([exp.to_dict() for exp in registry])
    
    st.subheader("Filter Experiments")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        f_attack = st.multiselect("Attack Type", df["Attack Name"].unique())
    with col2:
        f_model = st.multiselect("Model", df["Model"].unique())
    with col3:
        f_defense = st.multiselect("Defense", df["Defense"].unique())
    with col4:
        f_dataset = st.multiselect("Dataset", df["Dataset"].unique())
    with col5:
        f_status = st.multiselect("Status", df["Status"].unique())
        
    filtered_df = df.copy()
    if f_attack:
        filtered_df = filtered_df[filtered_df["Attack Name"].isin(f_attack)]
    if f_model:
        filtered_df = filtered_df[filtered_df["Model"].isin(f_model)]
    if f_defense:
        filtered_df = filtered_df[filtered_df["Defense"].isin(f_defense)]
    if f_dataset:
        filtered_df = filtered_df[filtered_df["Dataset"].isin(f_dataset)]
    if f_status:
        filtered_df = filtered_df[filtered_df["Status"].isin(f_status)]
        
    st.dataframe(filtered_df, use_container_width=True)
    
    st.metric("Total Displayed Experiments", len(filtered_df))
    
    st.divider()
    
    st.markdown("### Assignment Requirement Tracker")
    total_attacks = len(df[df["Attack Category"] != ""])
    total_defenses = len(df[df["Defense"] != ""])
    
    c1, c2 = st.columns(2)
    c1.metric("Logged Attack Experiments (Goal: 20+)", total_attacks)
    c2.metric("Logged Defended Experiments (Goal: 20+)", total_defenses)
    
    if st.button("Clear Registry"):
        st.session_state['registry'] = []
        st.rerun()
        
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Matrix as CSV",
        data=csv,
        file_name='robustml_experiment_matrix.csv',
        mime='text/csv',
    )
