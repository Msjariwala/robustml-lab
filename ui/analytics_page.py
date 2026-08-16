import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def render_analytics_page():
    st.header("Final Analytics Dashboard")
    
    st.markdown("""
    This dashboard aggregates all experiments saved in the **Experiment Matrix** to provide high-level metrics 
    evaluating the robustness of different models, the severity of various attacks, and the efficacy of defensive strategies.
    """)
    
    if 'registry' not in st.session_state or len(st.session_state['registry']) == 0:
        st.warning("No experiments available for analytics. Please save experiments to the registry first.")
        return
        
    registry = st.session_state['registry']
    df = pd.DataFrame([exp.to_dict() for exp in registry])
    
    # --- 1. Model Robustness Comparison ---
    st.subheader("1. Model Robustness Comparison")
    
    # Compute averages across all tracked models
    model_stats = df.groupby("Model")[["Clean Acc", "Attack Acc", "Defense Acc"]].mean().reset_index()
    
    display_model_stats = model_stats.copy()
    for col in ["Clean Acc", "Attack Acc", "Defense Acc"]:
        display_model_stats[col] = display_model_stats[col].apply(lambda x: f"{x*100:.1f}%" if pd.notnull(x) else "N/A")
    st.dataframe(display_model_stats, use_container_width=True)
    
    if not model_stats.empty:
        fig_model = go.Figure()
        fig_model.add_trace(go.Bar(name='Clean Acc', x=model_stats['Model'], y=model_stats['Clean Acc']))
        fig_model.add_trace(go.Bar(name='Attacked Acc', x=model_stats['Model'], y=model_stats['Attack Acc']))
        fig_model.add_trace(go.Bar(name='Defended Acc', x=model_stats['Model'], y=model_stats['Defense Acc']))
        fig_model.update_layout(barmode='group', title="Average Model Robustness Across All Experiments", yaxis_title="Accuracy")
        st.plotly_chart(fig_model, use_container_width=True)
        
    st.divider()
    
    # --- 2. Attack Comparison ---
    st.subheader("2. Attack Severity Comparison")
    
    attack_stats = df[df["Attack Name"] != ""].groupby("Attack Name")[["Acc Drop", "F1 Drop"]].mean().reset_index()
    
    if not attack_stats.empty:
        st.dataframe(attack_stats.style.format({
            "Acc Drop": "{:.3f}",
            "F1 Drop": "{:.3f}"
        }), use_container_width=True)
        
        fig_attack = px.bar(attack_stats, x='Attack Name', y='Acc Drop', 
                            title="Average Accuracy Drop by Attack Type (Higher Drop = More Severe)", 
                            color='Attack Name', color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig_attack, use_container_width=True)
    else:
        st.info("No attacked experiments logged yet.")
        
    st.divider()
    
    # --- 3. Defense Comparison ---
    st.subheader("3. Defense Efficacy Comparison")
    
    defense_stats = df[df["Defense"] != ""].groupby("Defense")[["Recovery", "Defense Time"]].mean().reset_index()
    
    if not defense_stats.empty:
        st.dataframe(defense_stats.style.format({
            "Recovery": "{:.3f}",
            "Defense Time": "{:.4f}s"
        }), use_container_width=True)
        
        fig_defense = px.bar(defense_stats, x='Defense', y='Recovery', 
                             title="Average Accuracy Recovery by Defense Strategy (Higher = More Effective)", 
                             color='Defense', color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig_defense, use_container_width=True)
    else:
        st.info("No defended experiments logged yet.")
        
    st.divider()
    
    # --- 4. Attack vs Defense Heatmap ---
    st.subheader("4. Attack vs Defense Effectiveness Heatmap")
    
    df_heatmap = df[(df["Attack Name"] != "") & (df["Defense"] != "")].copy()
    if not df_heatmap.empty:
        heatmap_data = df_heatmap.pivot_table(index="Attack Name", columns="Defense", values="Recovery", aggfunc="mean")
        
        fig_heat = px.imshow(heatmap_data, 
                             labels=dict(x="Defense Strategy", y="Attack Type", color="Avg Recovery"),
                             x=heatmap_data.columns,
                             y=heatmap_data.index,
                             text_auto=".2f",
                             aspect="auto",
                             color_continuous_scale="RdYlGn",
                             title="Recovery Rates Matrix (Green = Good Recovery)")
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Run and save experiments with BOTH Attacks and Defenses to generate the effectiveness heatmap.")
