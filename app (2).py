import os
import sys
import subprocess

# Dynamic fallback installation to prevent ModuleNotFoundError in the Streamlit runtime environment
try:
    import gdown
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
    import gdown

import streamlit as st
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

st.set_page_config(page_title="Multi-File AI Data Assistant (OpenRouter)", layout="wide", page_icon="💬")
st.title("💬 Multi-File AI Data Assistant")
st.write("Ask questions across SaaS Docs, Credit Card Terms, Hospital Policy, and Ecommerce FAQs using OpenRouter.")

# --- 1. SIDEBAR FOR API KEY ---
with st.sidebar:
    st.header("Configuration")
    openrouter_api_key = st.text_input("OpenRouter API Key", type="password", placeholder="sk-or-...")
    st.markdown("[Get an OpenRouter API key](https://openrouter.ai/keys)")

# --- 2. CACHED DATA LOADING ---
@st.cache_resource
def load_data():
    files_to_download = {
        "saas_docs.csv":         "https://drive.google.com/file/d/1RElOhN7bYsDAJUNQhYyqM7IzX-Xo6myq/view?usp=sharing",
        "credit_card_terms.csv": "https://drive.google.com/file/d/1_giivc_B0urOKpct0XY2yVZuxW3Eenuf/view?usp=sharing",
        "hospital_policy.csv":   "https://drive.google.com/file/d/1pL7OnDhnmz9pteIpBJ12gu2_ixrc2hPm/view?usp=sharing",
        "ecommerce_faqs.csv":    "https://drive.google.com/file/d/1O4fTjsLFbz55oOiwJUwLwZryO5OSSF6p/view?usp=sharing"
    }

    dfs = []
    for filename, url in files_to_download.items():
        if not os.path.exists(filename):
            gdown.download(url, filename, quiet=True, fuzzy=True)
        dfs.append(pd.read_csv(filename))
    return dfs

# Load datasets
try:
    dataframes = load_data()
    st.sidebar.success("✅ Datasets Loaded Successfully!")
except Exception as e:
    st.sidebar.error(f"Error loading datasets: {e}")
    dataframes = []

# --- 3. SYSTEM RULES ---
system_prompt = """
You are a smart data assistant capable of reading multiple CSV files.
- You have access to 4 different datasets: SaaS Docs, Credit Card Terms, Hospital Policy, and Ecommerce FAQs.
- When asked a question, determine which DataFrame is most relevant.
- Do NOT answer from general knowledge.
- Answer in plain English.
"""

# --- 4. CHAT HISTORY INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 5. CHAT ENGINE ---
if user_query := st.chat_input("What would you like to know about your datasets?"):
    # Display user question
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Check for API Key
    if not openrouter_api_key:
        with st.chat_message("assistant"):
            st.warning("☀️ Please enter your OpenRouter API Key in the sidebar to start asking questions.")
    else:
        with st.chat_message("assistant"):
            try:
                with st.spinner("Analyzing files via OpenRouter..."):
                    # Initialize OpenRouter LLM via LangChain ChatOpenAI
                    llm = ChatOpenAI(
                        model="openai/gpt-4o-mini",
                        temperature=0.0,
                        api_key=openrouter_api_key,
                        base_url="https://openrouter.ai/api/v1"
                    )

                    # Create conversational Pandas Agent with modern tool calling
                    agent = create_pandas_dataframe_agent(
                        llm,
                        dataframes,
                        verbose=False,
                        agent_type="openai-tools",
                        allow_dangerous_code=True
                    )

                    # Execute response
                    full_query = f"{system_prompt}\n\nQuestion: {user_query}"
                    response = agent.invoke(full_query)
                    response_text = response["output"]

                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
            except Exception as e:
                st.error(f"An error occurred: {e}")
