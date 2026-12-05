import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel
from huggingface_hub import hf_hub_download
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import base64
import subprocess
import sys

# --- 0. AUTO-INSTALL MISSING PACKAGES ---
try:
    import openpyxl
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl"])

# --- 1. MODEL ARCHITECTURE ---
class BERTSentimentClassifier(nn.Module):
    def __init__(self, n_classes=2, dropout=0.3):
        super(BERTSentimentClassifier, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.bert.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        output = self.fc(output)
        return output

# --- 2. HELPERS ---
def get_base64(bin_file):
    try:
        with open(bin_file, 'rb') as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except: return None

# --- 3. LOAD MODEL FROM HUGGING FACE ---
@st.cache_resource
def load_essentials():
    device = torch.device("cpu")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BERTSentimentClassifier(n_classes=2)

    model_path = hf_hub_download(
        repo_id="AytanAbdulhuseynova/IMDb-Sentiment-Analysis",
        filename="bert_sentiment_complete.pth"
    )

    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return tokenizer, model, device

# --- 4. APP SETUP ---
st.set_page_config(page_title="Movie Sentiment AI", layout="wide")
tokenizer, model, device = load_essentials()

st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #f8f9fa !important; }
    [data-testid="stSidebar"] .stRadio label p {
        color: #001f3f !important; font-size: 22px !important; font-weight: 900 !important;
    }
    .main-title {
        text-align: center; font-size: 45px !important; font-weight: bold;
        color: white !important; text-shadow: 2px 2px 8px rgba(0,0,0,0.8);
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Movie Analysis AI")
page = st.sidebar.radio("NAVIGATION", ["Home", "Analysis Window", "Batch Analysis", "Model Comparison"])

# --- PAGE 1: HOME (Optimized for visibility) ---
if page == "Home":
    st.markdown("<style>.block-container { padding-top: 8rem !important; }</style>", unsafe_allow_html=True)
    bin_str = get_base64('cinema_photo.jpg')
    if bin_str:
        st.markdown(f"<style>.stApp {{ background-image: linear-gradient(rgba(0,0,0,0.7), rgba(0,0,0,0.7)), url('data:image/png;base64,{bin_str}'); background-size: cover; background-attachment: fixed; }}</style>", unsafe_allow_html=True)
    st.markdown("<h1 class='main-title'>🎬 Movie Review Sentiment AI</h1>", unsafe_allow_html=True)
    st.write("---")
    st.markdown("""
    <div style="background: rgba(255, 255, 255, 0.1); backdrop-filter: blur(15px); padding: 25px; border-radius: 15px; border: 1px solid rgba(255, 255, 255, 0.2); max-width: 800px; margin: auto;">
        <h2 style="color: #00d4ff !important; margin-top: 0; font-size: 24px;">🚀 Project Overview</h2>
        <p style="color: white; font-size: 18px; line-height: 1.5;">
            This project uses a BERT-based deep learning model to analyze movie reviews and classify them as positive or negative with high accuracy.
        </p>
        <p style="color: #00d4ff; font-size: 20px; font-weight: bold; margin-bottom: 0;">
            📊 Model Performance: 92.50% Accuracy ⭐
        </p>
    </div>
    """, unsafe_allow_html=True)

# --- PAGE 2: ANALYSIS WINDOW ---
elif page == "Analysis Window":
    st.markdown("<h2 style='text-align: center; color: white;'>🔍 AI Sentiment Scanner</h2>", unsafe_allow_html=True)
    if "reset_key" not in st.session_state: st.session_state.reset_key = 0
    user_text = st.text_area("Enter your movie review:", height=130, key=f"user_input_{st.session_state.reset_key}")
    col1, col2 = st.columns([1, 5])
    with col1: run_btn = st.button("Run AI Analysis 🚀")
    with col2:
        if st.button("Clear History 🗑️"):
            st.session_state.reset_key += 1
            st.rerun()
    if run_btn and user_text.strip():
        inputs = tokenizer.encode_plus(user_text, return_tensors='pt', max_length=256, padding='max_length', truncation=True)
        with torch.no_grad():
            outputs = model(inputs['input_ids'].to(device), inputs['attention_mask'].to(device))
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, dim=1)
            res = "Positive" if pred.item() == 1 else "Negative"
            box_color = "#28a745" if res == "Positive" else "#dc3545"
            st.markdown(f'<div style="background-color: {box_color}; padding: 30px; border-radius: 15px; border: 2px solid white; text-align: center; margin-top: 20px;"><h1 style="color: white; font-size: 50px; margin: 0; font-weight: bold;">{res}</h1><h2 style="color: white; font-size: 30px; opacity: 0.9;">Confidence Score: {conf.item()*100:.1f}%</h2></div>', unsafe_allow_html=True)
            if res == "Positive": st.balloons()

# --- PAGE 3: BATCH ANALYSIS ---
elif page == "Batch Analysis":
    st.markdown("<h2 style='text-align: center; color: white;'>📦 Bulk & File Prediction</h2>", unsafe_allow_html=True)
    if "batch_reset_key" not in st.session_state: st.session_state.batch_reset_key = 0
    bulk_input = st.text_area("Paste multiple reviews (one per line):", height=150, key=f"bulk_area_{st.session_state.batch_reset_key}")
    uploaded_file = st.file_uploader("OR Upload CSV/Excel (column must be 'review')", type=['csv', 'xlsx'], key=f"file_up_{st.session_state.batch_reset_key}")
    col_a, col_b = st.columns([1, 5])
    with col_a: analyze_btn = st.button("Analyze All Reviews 📊")
    with col_b:
        if st.button("Clear History 🗑️"):
            st.session_state.batch_reset_key += 1
            st.rerun()
    if analyze_btn:
        reviews = []
        if bulk_input.strip(): reviews.extend([r.strip() for r in bulk_input.split('\n') if r.strip()])
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
                if 'review' in df.columns: reviews.extend(df['review'].astype(str).tolist())
                else: st.error("Error: 'review' column not found in file!")
            except Exception as e: st.error(f"Error reading file: {e}")
        if reviews:
            with st.spinner('Calculating Overall Sentiment...'):
                results = []
                for r in reviews:
                    inputs = tokenizer.encode_plus(r, return_tensors='pt', max_length=256, padding='max_length', truncation=True)
                    with torch.no_grad():
                        outputs = model(inputs['input_ids'].to(device), inputs['attention_mask'].to(device))
                        results.append("Positive" if torch.argmax(outputs).item() == 1 else "Negative")
                pos_count, neg_count = results.count("Positive"), results.count("Negative")
                total = len(results)
                fig, ax = plt.subplots(figsize=(4, 4))
                fig.patch.set_alpha(0)
                ax.pie([pos_count, neg_count], labels=['Pos', 'Neg'], colors=['#28a745', '#dc3545'], autopct='%1.1f%%', startangle=140, textprops={'color':"w", 'weight':'bold'})
                ax.set_title(f"Total: {total}", color='white', fontweight='bold')
                col_left, col_mid, col_right = st.columns([1, 2, 1])
                with col_mid: st.pyplot(fig)
                st.success(f"Analysis Complete: {pos_count} Positive / {neg_count} Negative")
        else: st.warning("Please enter text or upload a file first!")

# --- PAGE 4: MODEL COMPARISON ---
elif page == "Model Comparison":
    st.markdown("<h2 style='text-align: center; color: white;'>📊 Performance Comparison</h2>", unsafe_allow_html=True)
    gru_val_acc = [0.4969, 0.5287, 0.8863, 0.8784, 0.8791, 0.8745]
    gru_val_loss = [0.6935, 0.6870, 0.2761, 0.3270, 0.3953, 0.4794]
    lstm_val_acc = [0.5196, 0.5343, 0.8176, 0.8387, 0.8663, 0.8674, 0.8763, 0.8711, 0.8759]
    lstm_val_loss = [0.6916, 0.6855, 0.4278, 0.3691, 0.3264, 0.3190, 0.3209, 0.3475, 0.3373]
    bert_val_acc, bert_val_loss = [0.9250], [0.2180]
    gru_best_idx, lstm_best_idx = np.argmax(gru_val_acc), np.argmax(lstm_val_acc)
    sns.set_style("darkgrid")
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(range(1,7), gru_val_acc, 'o-', label='GRU Validation', color='#2ecc71', lw=3)
    ax1.plot(range(1,10), lstm_val_acc, 's-', label='LSTM Validation', color='#3498db', lw=3)
    ax1.plot([1], bert_val_acc, 'd', label='BERT Validation', color='#9b59b6', markersize=15)
    ax1.set_xlabel('Epochs', fontsize=12, fontweight='bold'); ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Validation Accuracy Comparison', fontsize=16, fontweight='bold'); ax1.legend()
    ax2 = fig.add_subplot(gs[0, 2]); x = np.arange(2); w = 0.25
    ax2.bar(x - w, [gru_val_acc[gru_best_idx], gru_val_loss[gru_best_idx]], w, label='GRU', color='#2ecc71')
    ax2.bar(x, [lstm_val_acc[lstm_best_idx], lstm_val_loss[lstm_best_idx]], w, label='LSTM', color='#3498db')
    ax2.bar(x + w, [0.9250, 0.2180], w, label='BERT', color='#9b59b6')
    ax2.set_xticks(x); ax2.set_xticklabels(['Accuracy', 'Loss'], fontweight='bold'); ax2.legend()
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.plot(range(1,7), gru_val_loss, 'o-', color='#e74c3c', label='GRU Loss')
    ax3.plot(range(1,10), lstm_val_loss, 's-', color='#e67e22', label='LSTM Loss')
    ax3.plot([1], bert_val_loss, 'd', color='#8e44ad', markersize=15, label='BERT Loss')
    ax3.set_xlabel('Epochs', fontweight='bold'); ax3.set_ylabel('Loss', fontweight='bold'); ax3.legend()
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.bar(['GRU', 'LSTM', 'BERT'], [2.0, 2.5, 33.0], color=['#2ecc71', '#3498db', '#9b59b6'])
    ax4.set_ylabel('Time (min)', fontweight='bold'); ax4.set_title('Training Time')
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.bar(['GRU', 'LSTM', 'BERT'], [2.5, 3.0, 110.0], color=['#2ecc71', '#3498db', '#9b59b6'])
    ax5.set_ylabel('Parameters (M)', fontweight='bold'); ax5.set_title('Model Size')
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.bar(['GRU', 'LSTM', 'BERT'], [3, 7, 1], color=['#2ecc71', '#3498db', '#9b59b6'])
    ax6.set_ylabel('Epochs', fontweight='bold'); ax6.set_title('Epochs to 85% Accuracy')
    ax7 = fig.add_subplot(gs[2, 2]); ax7.axis('off')
    ax7.text(0.1, 0.8, "🏆 WINNER: BERT\n⚡ FASTEST: GRU\n💾 SMALLEST: GRU", fontsize=14, fontweight='bold', bbox=dict(boxstyle='round', facecolor='#f1c40f', alpha=0.2))
    st.pyplot(fig)
    st.write("### 📊 Performance Table")
    st.table(pd.DataFrame({'Metric': ['Accuracy', 'Loss', 'Time', 'Parameters'], 'GRU': ['88.63%', '0.2761', '2.0 min', '2.5M'], 'LSTM': ['87.63%', '0.3190', '2.5 min', '3.0M'], 'BERT': ['92.50%', '0.2180', '33.0 min', '110M']}))
