import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
import json
import requests
from datetime import datetime, timedelta
from streamlit_extras.metric_cards import style_metric_cards
from streamlit_extras.stylable_container import stylable_container
from streamlit_extras.dataframe_explorer import dataframe_explorer
from streamlit_extras.add_vertical_space import add_vertical_space
import pickle 
import os
import re
from typing import List, Dict, Any, Tuple, Optional


# Updated API configuration
GEMINI_API_KEY = "AIzaSyA3wp7o2duqLBuSb1QXktBc5TUiFlw-0bY"  
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"


st.set_page_config(
    page_title="Predictive Maintenance Pro",
    page_icon="⚙",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');
    
    html {
        font-family: 'Roboto', sans-serif;
    }
    
    .stApp {
        background-color: #f5f7fa;
    }
    
    .main-header {
        color: #2c3e50;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.1);
    }
    
    .card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    
    .urgent {
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(255,0,0,0.4); }
        70% { box-shadow: 0 0 0 10px rgba(255,0,0,0); }
        100% { box-shadow: 0 0 0 0 rgba(255,0,0,0); }
    }
    
    .stProgress > div > div > div > div {
        background-color: #2c3e50;
    }
    
    .stButton>button {
        background-color: #3498db;
        color: white;
        border-radius: 8px;
        padding: 8px 16px;
        border: none;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        background-color: #2980b9;
        transform: translateY(-2px);
    }
    
    .error-box {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)


def initialize_gemini_api() -> bool:
    """Initialize the Gemini API and verify it's working"""
    try:
        # Make a simple test request to verify the API key is working
        test_prompt = {
            "contents": [{
                "parts": [{
                    "text": "Hello, this is a test request. Please respond with 'OK' if you're working."
                }]
            }]
        }
        
        response = requests.post(
            GEMINI_API_URL,
            json=test_prompt,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        
        if response.status_code == 200:
            st.session_state.gemini_initialized = True
            return True
        else:
            st.error(f"Failed to connect to Gemini API: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        st.error(f"Error connecting to Gemini API: {str(e)}")
        return False


def clean_json_response(response_text: str) -> str:
    """Clean and extract JSON from Gemini API response with more robust handling"""
    try:
        # First try direct parsing if it's already valid JSON
        json.loads(response_text)
        return response_text
    except json.JSONDecodeError:
        # If not, try more aggressive cleaning
        # Remove all control characters except newlines and tabs
        cleaned_text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', response_text)
        
        # Try to find the first valid JSON object in the response
        json_match = re.search(r'\{[\s\S]*\}', cleaned_text)
        if json_match:
            try:
                # Validate the extracted JSON
                json.loads(json_match.group(0))
                return json_match.group(0)
            except json.JSONDecodeError:
                pass
        
        # If we still can't parse it, try to reconstruct a valid JSON
        # Look for specific patterns we expect in the response
        days_match = re.search(r'"days_remaining"\s*:\s*\[[^\]]*\]', cleaned_text)
        analysis_match = re.search(r'"analysis"\s*:\s*"[^"]*"', cleaned_text)
        
        if days_match and analysis_match:
            return f'{{{days_match.group(0)},{analysis_match.group(0)}}}'
        
        # Final fallback - return empty valid JSON
        return '{"days_remaining": [], "analysis": ""}'


def hybrid_model_loading():
    """Simulate loading the hybrid ML model with a progress bar"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(100):
        progress_bar.progress(i + 1)
        status_text.text(f"Initializing Predictive Engine... {i+1}%")
        time.sleep(0.02)
    
    progress_bar.empty()
    status_text.empty()
    
    try:
        st.success("✅ Predictive engine ready!")
        return True
    except Exception as e:
        st.error(f"❌ Failed to load model: {str(e)}")
        return None


def generate_realistic_equipment_data(num_samples: int = 5) -> pd.DataFrame:
    """Generate realistic equipment data with patterns that would indicate potential failures"""
    np.random.seed(int(time.time()))
    
    # Base data with realistic ranges
    data = {
        'Equipment ID': [f"EQP-{1000+i}" for i in range(num_samples)],
        'Vibration (mm/s)': np.clip(np.random.normal(2.5, 1.5, num_samples), 0.1, 10).round(2),
        'Temperature (°C)': np.clip(np.random.normal(75, 20, num_samples), 20, 120).round(1),
        'Current (A)': np.clip(np.random.normal(8, 4, num_samples), 0.5, 15).round(2),
        'Pressure (psi)': np.clip(np.random.normal(120, 40, num_samples), 50, 200).round(1),
        'RPM': np.random.randint(800, 3000, num_samples),
        'Wear Level': np.clip(np.random.beta(2, 5, num_samples) + np.random.uniform(0, 0.3, num_samples), 0.1, 0.95).round(2),
        'Oil Quality': np.clip(np.random.beta(5, 2, num_samples) - np.random.uniform(0, 0.2, num_samples), 0.2, 1).round(2),
        'Last Service': [(datetime.now() - timedelta(days=np.random.randint(30, 365))).strftime("%Y-%m-%d") for _ in range(num_samples)]
    }
    
    # Create realistic failure patterns
    for i in range(num_samples):
        if data['Wear Level'][i] > 0.8:
            data['Vibration (mm/s)'][i] *= 1.8
            data['Temperature (°C)'][i] += 15
        if data['Oil Quality'][i] < 0.4:
            data['Current (A)'][i] *= 1.5
    
    return pd.DataFrame(data)


@st.cache_data(show_spinner=False)
def get_gemini_predictions(data_json: str) -> Tuple[List[int], str]:
    """Get predictions from Gemini API with improved error handling"""
    try:
        prompt = {
            "contents": [{
                "parts": [{
                    "text": f"""
                    You are an AI expert in predictive maintenance using Gemini 2.0 Flash. I need:
                    1. Days remaining until replacement (list of integers)
                    2. Maintenance recommendations (markdown text)

                    Equipment data:
                    {data_json}

                    Analysis rules:
                    - Vibration >5mm/s → bearing issues
                    - Temperature >90°C → overheating
                    - Wear >0.8 → end-of-life
                    - Oil quality <0.5 → lubrication problems
                    - Current >12A → electrical issues

                    Response format (STRICT JSON ONLY):
                    {{
                        "days_remaining": [list of integers],
                        "analysis": "markdown text"
                    }}
                    """
                }]
            }]
        }

        response = requests.post(
            GEMINI_API_URL,
            json=prompt,
            headers={"Content-Type": "application/json"},
            timeout=20
        )

        if response.status_code != 200:
            raise ValueError(f"API error {response.status_code}: {response.text}")

        result = response.json()
        response_text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
        
        if not response_text:
            raise ValueError("Empty response from API")

        # Clean and parse the response
        json_str = clean_json_response(response_text)
        parsed = json.loads(json_str)
        
        # Validate the response structure
        if not isinstance(parsed.get('days_remaining', None), list):
            raise ValueError("Invalid days_remaining format")
        if not isinstance(parsed.get('analysis', None), str):
            raise ValueError("Invalid analysis format")

        return parsed['days_remaining'], parsed['analysis']

    except Exception as e:
        st.warning(f"AI analysis failed: {str(e)}. Using fallback predictions.")
        return get_demo_predictions(pd.read_json(data_json))


def get_demo_predictions(data: pd.DataFrame) -> Tuple[List[int], str]:
    """Generate demo predictions when Gemini API is not available"""
    days_remaining = []
    for _, row in data.iterrows():
        # Simple heuristic based on sensor values
        base_days = 365 * (1 - row['Wear Level'])
        vibration_factor = max(0, (row['Vibration (mm/s)'] - 4) * 10)
        temp_factor = max(0, (row['Temperature (°C)'] - 90) * 2)
        oil_factor = max(0, (0.5 - row['Oil Quality']) * 100)
        days = base_days - vibration_factor - temp_factor - oil_factor
        days_remaining.append(max(7, int(days)))
    
    analysis = """
    ## Maintenance Recommendations (Demo Data)
    
    ### Critical Equipment
    Equipment with the following conditions require immediate attention:
    - Vibration > 5mm/s
    - Temperature > 100°C
    - Wear Level > 0.8
    
    ### Preventive Maintenance
    The following conditions suggest preventive maintenance is needed:
    - Oil Quality < 0.5
    - Last Service > 6 months ago
    - Current > 12A
    
    ### Recommended Parts
    Based on the analysis, the following parts should be ordered:
    - Bearings (PN: BRG-2024-XL)
    - Lubrication Oil (PN: OIL-PREM-5W30)
    - Seals Kit (PN: SL-KIT-004)
    
    ### Action Plan
    1. Schedule critical replacements within 48 hours
    2. Plan preventive maintenance within 2 weeks
    3. Order replacement parts immediately
    4. Update maintenance logs
    5. Conduct post-maintenance tests
    """
    
    return days_remaining, analysis


def display_analysis_results(data: pd.DataFrame, pred_days: List[int], analysis: str):
    """Display the analysis results in the UI"""
    today = datetime.now()
    results = []
    
    for i, days in enumerate(pred_days):
        if i >= len(data):
            break
            
        eqp_id = data.iloc[i]['Equipment ID']
        replace_date = today + timedelta(days=days)
        urgency = "Critical" if days < 30 else "High" if days < 90 else "Medium" if days < 180 else "Low"
        
        results.append({
            "Equipment": eqp_id,
            "Days Remaining": days,
            "Replace By": replace_date.strftime("%b %d, %Y"),
            "Urgency": urgency,
            "Vibration": data.iloc[i]['Vibration (mm/s)'],
            "Temperature": data.iloc[i]['Temperature (°C)'],
            "Wear": data.iloc[i]['Wear Level']
        })
    
    results_df = pd.DataFrame(results)
    
    # Metrics Overview
    st.subheader("📈 Quick Stats")
    col1, col2, col3 = st.columns(3)
    critical = sum(1 for d in results_df['Days Remaining'] if d < 30)
    high = sum(1 for d in results_df['Days Remaining'] if 30 <= d < 90)
    
    col1.metric("🔴 Critical Replacements", critical)
    col2.metric("🟠 High Priority", high)
    col3.metric("🟢 Healthy Equipment", len(results_df) - critical - high)
    style_metric_cards()
    
    # Interactive Visualization
    st.subheader("📅 Replacement Timeline")
    color_discrete_map = {
        "Critical": "red",
        "High": "orange",
        "Medium": "gold",
        "Low": "green"
    }
    
    fig = px.bar(
        results_df,
        x="Equipment",
        y="Days Remaining",
        color="Urgency",
        hover_data=["Replace By", "Vibration", "Temperature", "Wear"],
        color_discrete_map=color_discrete_map,
        text="Days Remaining",
        height=400
    )
    
    fig.update_layout(
        hovermode="closest",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Equipment ID",
        yaxis_title="Days Until Replacement",
        legend_title="Urgency Level"
    )
    
    fig.update_traces(
        texttemplate='%{text} days',
        textposition='outside',
        marker_line_color='rgb(8,48,107)',
        marker_line_width=1.5
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Analysis
    st.subheader("🧠 AI Recommendations")
    with st.expander("📝 View Detailed Analysis", expanded=True):
        st.markdown(analysis)
    
    # Action Items
    st.subheader("✅ Action Items")
    if critical > 0:
        with stylable_container(
            key="critical_container",
            css_styles="""
            {
                border-left: 5px solid #ff4b4b;
                padding: 10px;
                background-color: #fff5f5;
                border-radius: 5px;
            }
            """
        ):
            st.markdown("### 🔴 Immediate Actions Required")
            critical_eq = results_df[results_df['Urgency'] == "Critical"]
            for _, row in critical_eq.iterrows():
                st.markdown(f"""
                - {row['Equipment']}: Replace within **{row['Days Remaining']} days (by {row['Replace By']})
                  - Current vibration: {row['Vibration']} mm/s
                  - Current temperature: {row['Temperature']}°C
                  - Wear level: {row['Wear']*100:.0f}%
                """)
    
    # Download Report
    st.download_button(
        label="📥 Download Full Report",
        data=results_df.to_csv(index=False),
        file_name="equipment_replacement_report.csv",
        mime="text/csv"
    )


def main():
    # Initialize session states
    if 'gemini_initialized' not in st.session_state:
        st.session_state.gemini_initialized = False
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'predictions' not in st.session_state:
        st.session_state.predictions = None
    
    # Header
    with st.container():
        col1, col2 = st.columns([3,1])
        with col1:
            st.markdown("<h1 class='main-header'>🏭 Predictive Maintenance Pro</h1>", unsafe_allow_html=True)
            st.caption("AI-powered equipment health monitoring and replacement forecasting")
        with col2:
            st.image("https://cdn-icons-png.flaticon.com/512/3050/3050545.png", width=80)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Data Input")
        data_source = st.radio(
            "Select Data Source",
            ["Generate Demo Data", "Upload Your Data"],
            index=0,
            key="data_source"
        )
        
        if not st.session_state.gemini_initialized:
            with st.spinner("Connecting to Gemini API..."):
                if initialize_gemini_api():
                    st.success("✅ Gemini API connected!")
                else:
                    st.warning("Using local predictive model (Gemini API not connected)")
        
        if data_source == "Generate Demo Data":
            num_equipment = st.slider("Number of Equipment", 1, 20, 5)
            if st.button("✨ Generate Data", use_container_width=True):
                with st.spinner("Generating realistic equipment data..."):
                    st.session_state.data = generate_realistic_equipment_data(num_equipment)
                    st.session_state.predictions = None
                    st.success(f"Generated {num_equipment} equipment records")
        
        else:  # Upload Data
            uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
            if uploaded_file:
                try:
                    st.session_state.data = pd.read_csv(uploaded_file)
                    st.session_state.predictions = None
                    st.success("Data uploaded successfully!")
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")
        
        add_vertical_space(2)
        st.header("🔍 Navigation")
        if st.session_state.data is not None:
            if st.button("📊 View Raw Data", use_container_width=True):
                st.session_state.show_raw_data = True
            if st.button("🔮 Run Analysis", use_container_width=True):
                st.session_state.run_analysis = True
    
    if st.session_state.data is not None:
        if hasattr(st.session_state, 'show_raw_data') and st.session_state.show_raw_data:
            st.header("📋 Equipment Sensor Data")
            filtered_df = dataframe_explorer(st.session_state.data)
            st.dataframe(filtered_df, use_container_width=True)
            
            if st.button("← Back to Main"):
                del st.session_state.show_raw_data
        
        elif hasattr(st.session_state, 'run_analysis') and st.session_state.run_analysis:
            st.header("🔍 Equipment Health Analysis")
            
            with st.container():
                hybrid_model_loading()
            
            with st.spinner("Analyzing equipment health patterns with AI..."):
                pred_days, analysis = get_gemini_predictions(st.session_state.data.to_json())
                st.session_state.predictions = {
                    'days_remaining': pred_days,
                    'analysis': analysis
                }
                time.sleep(1)  # For dramatic effect
            
            # Display Results
            if st.session_state.predictions:
                display_analysis_results(
                    st.session_state.data,
                    st.session_state.predictions['days_remaining'],
                    st.session_state.predictions['analysis']
                )
                
                if st.button("← Back to Data"):
                    del st.session_state.run_analysis
        
        else:
            # Data Preview Section
            st.header("📋 Equipment Data Preview")
            st.dataframe(st.session_state.data.head(), use_container_width=True)
            
            with stylable_container(
                key="analysis_cta",
                css_styles="""
                {
                    background-color: #f0f7ff;
                    border-radius: 10px;
                    padding: 20px;
                    text-align: center;
                    margin-top: 30px;
                }
                """
            ):
                st.markdown("### Ready to analyze your equipment health?")
                st.markdown("Click below to run predictive maintenance analysis")
                if st.button("🚀 Run Predictive Analysis", type="primary", use_container_width=True):
                    st.session_state.run_analysis = True
                    st.rerun()
    
    else:
        # Empty State
        with stylable_container(
            key="welcome_container",
            css_styles="""
            {
                background-color: #f8f9fa;
                border-radius: 10px;
                padding: 30px;
                text-align: center;
                margin-top: 50px;
            }
            """
        ):
            st.image("https://cdn-icons-png.flaticon.com/512/3050/3050545.png", width=150)
            st.markdown("## Welcome to Predictive Maintenance Pro")
            st.markdown("Get started by generating demo data or uploading your equipment sensor data")
            
            cols = st.columns(2)
            with cols[0]:
                if st.button("🔄 Generate Demo Data", use_container_width=True):
                    st.session_state.data = generate_realistic_equipment_data(5)
                    st.rerun()
            
            with cols[1]:
                st.button("📤 Upload Your Data", use_container_width=True)


if __name__ == "__main__":
    main()