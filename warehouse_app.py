import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt # Import matplotlib for plotting
import seaborn as sns # Import seaborn for enhanced plots
from sklearn.decomposition import PCA # Import PCA for visualization

# --- Streamlit App Layout ---
# IMPORTANT: st.set_page_config() MUST be the first Streamlit command.
st.set_page_config(page_title="Warehouse Product Cluster Predictor", layout="centered")
st.title("📦 Warehouse Product Cluster Predictor")
st.markdown("Enter product dimensions and average daily demand to get storage recommendations.")

# --- Load Trained Models ---
# Ensure 'scaler.pkl' and 'kmeans_model.pkl' are in the same directory as this Streamlit app.
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('kmeans_model.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    st.success("Models loaded successfully!")
except FileNotFoundError:
    st.error("Error: Model files (scaler.pkl, kmeans_model.pkl) not found. "
             "Please run the main clustering script first to generate them.")
    st.stop() # Stop the app if models are not found.
except Exception as e:
    st.error(f"An error occurred while loading models: {e}")
    st.stop()

# --- Function to preprocess data (replicate training script's preprocessing) ---
@st.cache_data # Cache the data loading and preprocessing for performance
def load_and_preprocess_data(file_path):
    df_full = pd.read_csv(file_path)

    numerical_cols_for_imputation = ['Height (cm)', 'Width (cm)', 'Depth (cm)', 'Avg Daily Demand']
    for col in numerical_cols_for_imputation:
        median_val = df_full[col].median()
        df_full[col].fillna(median_val, inplace=True)

    for col in ['Height (cm)', 'Width (cm)', 'Depth (cm)']:
        df_full.loc[df_full[col] < 0, col] = df_full[col].median()

    for col in ['Height (cm)', 'Width (cm)', 'Depth (cm)', 'Avg Daily Demand']:
        Q1 = df_full[col].quantile(0.25)
        Q3 = df_full[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_full[col] = np.where(df_full[col] < lower_bound, lower_bound, df_full[col])
        df_full[col] = np.where(df_full[col] > upper_bound, upper_bound, df_full[col])

    # --- Replicate Feature Engineering from training ---
    # Add a small epsilon to avoid division by zero
    df_full['Volume'] = df_full['Height (cm)'] * df_full['Width (cm)'] * df_full['Depth (cm)']
    df_full['Demand_Density'] = df_full['Avg Daily Demand'] / (df_full['Volume'] + 1e-6)
    return df_full

@st.cache_data
def generate_cluster_profiles(_df_clustered):
    """Generate business insights for each cluster based on the data."""
    profiles = {}
    df = _df_clustered.copy()
    
    # Add Volume if not present
    if 'Volume' not in df.columns:
        df['Volume'] = df['Height (cm)'] * df['Width (cm)'] * df['Depth (cm)']

    for cluster in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster]
        
        # Calculate key metrics
        avg_volume = cluster_data['Volume'].mean()
        avg_demand = cluster_data['Avg Daily Demand'].mean()
        
        # Categorize size and demand based on overall data distribution
        size_category = "Small" if avg_volume < df['Volume'].quantile(0.33) else \
                       "Medium" if avg_volume < df['Volume'].quantile(0.67) else "Large"
        
        demand_category = "Low" if avg_demand < df['Avg Daily Demand'].quantile(0.33) else \
                         "Medium" if avg_demand < df['Avg Daily Demand'].quantile(0.67) else "High"
        
        # Business recommendations based on dynamic profiling
        if demand_category == "High" and size_category == "Small":
            zone = "Zone A (Fast-Moving, Small Items)"
            desc = "High-demand, small-volume items. Ideal for placement near packing stations for quick picking."
        elif demand_category == "High":
            zone = "Zone B (Fast-Moving, Bulky Items)"
            desc = "High-demand, large-volume items. Should be easily accessible with handling equipment."
        elif demand_category == "Medium":
            zone = "Zone C (Standard Items)"
            desc = "Medium-demand, standard-sized items. General purpose racking is suitable."
        else: # Low demand
            zone = "Zone D (Slow-Moving / Bulk Storage)"
            desc = "Low-demand items. Can be stored in less accessible or bulk storage areas."
            
        profiles[cluster] = {
            'Profile': f"{size_category}, {demand_category} Demand",
            'Avg Volume (cm³)': f"{avg_volume:,.0f}",
            'Avg Demand': f"{avg_demand:,.1f}",
            'Description': desc,
            'Recommended Zone': zone,
            'Product Count': len(cluster_data),
        }
    
    return pd.DataFrame(profiles).T.reset_index().rename(columns={'index': 'Cluster'})

def plot_warehouse_layout(profiles_df):
    """Creates a simple visual representation of a warehouse layout."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    zones = {
        "Zone A": (0.1, 0.6, 'lightgreen', "Fast-Moving, Small"),
        "Zone B": (0.1, 0.1, 'lightcoral', "Fast-Moving, Bulky"),
        "Zone C": (0.55, 0.6, 'lightblue', "Standard Items"),
        "Zone D": (0.55, 0.1, 'lightgrey', "Slow-Moving / Bulk"),
    }
    
    for zone, (x, y, color, title) in zones.items():
        ax.add_patch(plt.Rectangle((x, y), 0.35, 0.3, facecolor=color, edgecolor='black', linewidth=1))
        ax.text(x + 0.175, y + 0.2, zone, ha='center', va='center', fontsize=12, weight='bold')
        ax.text(x + 0.175, y + 0.1, title, ha='center', va='center', fontsize=9, wrap=True)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Conceptual Warehouse Layout by Zone", fontsize=14, weight='bold')
    plt.box(False)
    return fig

# --- Load and preprocess the full dataset for visualization ---
try:
    # Assuming 'warehouse_products.csv' is available in the same directory
    full_df_processed = load_and_preprocess_data('warehouse_products.csv')

    # Use the feature names from the scaler to ensure consistency
    features_in = scaler.feature_names_in_
    st.sidebar.info(f"**Model Features:** `{'`, `'.join(features_in)}`")

    X_full = full_df_processed[features_in]

    # Scale the full dataset using the loaded scaler
    X_full_scaled = scaler.transform(X_full)

    # Predict clusters for the full dataset using the loaded KMeans model
    full_df_processed['Cluster'] = kmeans.predict(X_full_scaled)

    # Apply PCA for visualization
    pca_full = PCA(n_components=2)
    X_pca_full = pca_full.fit_transform(X_full_scaled)

    # Create a DataFrame for PCA results
    pca_df_full = pd.DataFrame(data=X_pca_full, columns=['PCA1', 'PCA2'])
    pca_df_full['Cluster'] = full_df_processed['Cluster']
    pca_df_full['Product Category'] = full_df_processed['Product Category']

    # Visualize the clusters
    cluster_profiles = generate_cluster_profiles(full_df_processed)

except FileNotFoundError:
    st.warning("Could not find 'warehouse_products.csv' to display overall clustering. "
               "Please ensure the dataset is in the same directory as the app.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred during overall clustering visualization: {e}")
    st.stop()

tab1, tab2 = st.tabs(["📊 Dashboard", "🔍 Product-level Prediction"])

with tab1:
    st.header("Warehouse Optimization Dashboard")
    st.markdown("This dashboard provides an overview of the product clusters and their recommended storage zones.")
    
    st.subheader("Cluster Profiles")
    st.dataframe(cluster_profiles, use_container_width=True, hide_index=True)

    st.subheader("Conceptual Warehouse Layout")
    st.pyplot(plot_warehouse_layout(cluster_profiles))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Cluster Distribution")
        fig_bar = px.bar(cluster_profiles, x='Cluster', y='Product Count', color='Profile',
                         title="Number of Products per Cluster")
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col2:
        st.subheader("Volume vs. Demand by Cluster")
        fig_scatter = px.scatter(
            full_df_processed, x="Volume", y="Avg Daily Demand", color="Cluster",
            hover_data=['Product ID', 'Product Category'],
            title="Product Clusters by Volume and Demand"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.header("Predict Cluster for a New Product")
    
    with st.form("product_input_form"):
        col1, col2 = st.columns(2)
        with col1:
            height = st.number_input("Height (cm)", min_value=0.1, value=30.0, step=0.1)
            width = st.number_input("Width (cm)", min_value=0.1, value=20.0, step=0.1)
        with col2:
            depth = st.number_input("Depth (cm)", min_value=0.1, value=25.0, step=0.1)
            avg_daily_demand = st.number_input("Avg Daily Demand", min_value=0.1, value=50.0, step=0.1)
        
        submitted = st.form_submit_button("Predict Optimal Storage Cluster")

    if submitted:
        # Calculate derived features for the input
        volume = height * width * depth
        demand_density = avg_daily_demand / (volume + 1e-6) # Add epsilon for safety

        # Create a dictionary with all required features
        input_dict = {
            'Height (cm)': height, 'Width (cm)': width, 'Depth (cm)': depth,
            'Avg Daily Demand': avg_daily_demand, 'Demand_Density': demand_density
        }
        # Create a DataFrame using the feature names from the scaler
        input_data = pd.DataFrame([input_dict])[scaler.feature_names_in_]

        # Scale the input data using the loaded scaler
        scaled_input_data = scaler.transform(input_data)

        # Predict the cluster
        predicted_cluster = kmeans.predict(scaled_input_data)[0]

        # Get the recommendation for the predicted cluster
        profile = cluster_profiles[cluster_profiles['Cluster'] == predicted_cluster].iloc[0]

        st.subheader("Prediction Result")
        col1, col2 = st.columns(2)
        col1.metric("Predicted Cluster", f"Cluster {predicted_cluster}", profile['Profile'])
        col2.metric("Recommended Zone", profile['Recommended Zone'])
        st.info(f"**Cluster Description:** {profile['Description']}")

        # Visualize where the new product fits
        st.subheader("Visualizing the New Product")
        
        # Add new product to the PCA data for plotting
        new_point_pca = pca_full.transform(scaled_input_data)
        
        fig = px.scatter(
            pca_df_full, x='PCA1', y='PCA2', color='Cluster',
            title="New Product on PCA Plot"
        )
        fig.add_trace(go.Scatter(
            x=new_point_pca[:, 0], y=new_point_pca[:, 1],
            mode='markers',
            marker=dict(color='red', size=15, symbol='star'),
            name='New Product'
        ))
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("Developed for Warehouse Space Optimization using Smart Clustering.")
