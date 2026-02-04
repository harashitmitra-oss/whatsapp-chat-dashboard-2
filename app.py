
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
import os
import json
import datetime
from collections import Counter
from textblob import TextBlob
from sklearn.feature_extraction.text import CountVectorizer
from docx import Document
from fpdf import FPDF
import emoji

# ================= CONFIG =================
DATA_DIR = "data"
HISTORY_DIR = os.path.join(DATA_DIR, "history")
GROUP_FILE = os.path.join(DATA_DIR, "group_sizes.json")
NAME_FILE = os.path.join(DATA_DIR, "name_mapping.xlsx")

os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

st.set_page_config(page_title="WhatsApp Intelligence Dashboard", layout="wide")
st.title("📊 WhatsApp Intelligence & Engagement Dashboard")

# ================= UTILITIES =================

def load_group_sizes():
    if os.path.exists(GROUP_FILE):
        with open(GROUP_FILE, "r") as f:
            return json.load(f)
    return {}

def save_group_sizes(data):
    with open(GROUP_FILE, "w") as f:
        json.dump(data, f, indent=4)

def load_name_mapping():
    if os.path.exists(NAME_FILE):
        df = pd.read_excel(NAME_FILE)
        df.columns = df.columns.str.lower()
        if "phone" in df.columns and "name" in df.columns:
            return dict(zip(df["phone"].astype(str), df["name"]))
    return {}

name_map = load_name_mapping()

# ================= PARSER =================

def parse_whatsapp_chat(file):
    content = file.read()
    try:
        content = content.decode("utf-8")
    except:
        content = content.decode("latin-1")
    lines = content.split("\n")

    data = []
    pattern = r"(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2}) - (.*?): (.*)"

    for line in lines:
        match = re.match(pattern, line)
        if match:
            date, time, sender, message = match.groups()
            data.append([date, time, sender.strip(), message.strip()])

    df = pd.DataFrame(data, columns=["Date", "Time", "Sender", "Message"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df

# ================= ANALYTICS =================

def extract_topics(messages, n=10):
    vectorizer = CountVectorizer(stop_words="english")
    X = vectorizer.fit_transform(messages.astype(str))
    words = vectorizer.get_feature_names_out()
    counts = X.sum(axis=0).A1
    freq = dict(zip(words, counts))
    return Counter(freq).most_common(n)

def extract_emojis(messages):
    all_emojis = []
    for msg in messages:
        all_emojis += [c for c in msg if c in emoji.EMOJI_DATA]
    return Counter(all_emojis).most_common(10)

def calculate_metrics(df, total_members=None):
    active_users = df.groupby("Sender").size().reset_index(name="count")
    active_count = active_users.shape[0]

    silent_count = None
    activation_rate = None

    if total_members and total_members >= active_count:
        silent_count = total_members - active_count
        activation_rate = (active_count / total_members) * 100

    active_users["Engagement Level"] = pd.cut(
        active_users["count"],
        bins=[0, 5, 20, float("inf")],
        labels=["Low", "Medium", "High"]
    )

    df["Sentiment"] = df["Message"].astype(str).apply(lambda x: TextBlob(x).sentiment.polarity)
    df["Sentiment Category"] = pd.cut(
        df["Sentiment"],
        bins=[-1, -0.1, 0.1, 1],
        labels=["Negative", "Neutral", "Positive"]
    )

    topics = extract_topics(df["Message"])
    emojis = extract_emojis(df["Message"])

    return activation_rate, active_users, silent_count, topics, emojis

# ================= HISTORY =================

def save_daily_report(group_name, df, metrics):
    today = datetime.date.today().isoformat()
    group_folder = os.path.join(HISTORY_DIR, group_name.replace(" ", "_"))
    os.makedirs(group_folder, exist_ok=True)
    df.to_csv(os.path.join(group_folder, f"{today}_raw.csv"), index=False)
    with open(os.path.join(group_folder, f"{today}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

# ================= REPORT GENERATION =================

def generate_pdf_report(group_name, metrics, topics, emojis):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(0, 10, f"WhatsApp Daily Report - {group_name}", ln=True)
    pdf.cell(0, 10, f"Date: {datetime.date.today()}", ln=True)
    pdf.ln(5)

    for key, value in metrics.items():
        pdf.cell(0, 10, f"{key}: {value}", ln=True)

    pdf.ln(5)
    pdf.cell(0, 10, "Top Topics:", ln=True)
    for word, freq in topics:
        pdf.cell(0, 10, f"{word}: {freq}", ln=True)

    pdf.ln(5)
    pdf.cell(0, 10, "Top Emojis:", ln=True)
    for emo, freq in emojis:
        pdf.cell(0, 10, f"{emo}: {freq}", ln=True)

    file_path = f"WhatsApp_Report_{group_name}_{datetime.date.today()}.pdf"
    pdf.output(file_path)
    return file_path

# ================= UI =================

st.sidebar.title("⚙️ Settings")
ai_enabled = st.sidebar.toggle("Enable AI Summaries (optional)", value=False)

st.sidebar.markdown("---")
group_name = st.sidebar.text_input("🏷️ Group Name")

group_sizes = load_group_sizes()

if group_name:
    if group_name in group_sizes:
        total_members = st.sidebar.number_input(
            "Total Group Members",
            value=int(group_sizes[group_name]),
            step=1
        )
    else:
        total_members = st.sidebar.number_input("Total Group Members", min_value=1, step=1)

    if st.sidebar.button("💾 Save Group Size"):
        group_sizes[group_name] = int(total_members)
        save_group_sizes(group_sizes)
        st.sidebar.success("Group size saved!")
else:
    total_members = None

uploaded_file = st.file_uploader("📁 Upload WhatsApp chat export (.txt)", type="txt")

if uploaded_file:
    df = parse_whatsapp_chat(uploaded_file)
    st.success("File uploaded and processed successfully!")

    # Map phone numbers to names
    df["Display Name"] = df["Sender"].astype(str).apply(lambda x: name_map.get(x, x))

    activation_rate, active_users, silent_count, topics, emojis = calculate_metrics(df, total_members)

    # Save history
    metrics_dict = {
        "Activation Rate": activation_rate,
        "Active Members": active_users.shape[0],
        "Silent Members": silent_count,
        "Total Messages": len(df)
    }
    if group_name:
        save_daily_report(group_name, df, metrics_dict)

    # ================= METRICS =================
    st.subheader("📌 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Activation Rate (%)", f"{activation_rate:.2f}%" if activation_rate else "N/A")
    col2.metric("Total Messages", len(df))
    col3.metric("Active Members", active_users.shape[0])
    col4.metric("Silent Members", silent_count if silent_count is not None else "N/A")

    # ================= VISUALS =================
    st.subheader("📊 Visual Analytics")

    colA, colB = st.columns(2)

    with colA:
        st.markdown("🟢 Activation vs Silent")
        if silent_count is not None:
            fig1, ax1 = plt.subplots()
            ax1.pie([active_users.shape[0], silent_count],
                    labels=["Active", "Silent"],
                    autopct="%1.1f%%")
            st.pyplot(fig1)
        else:
            st.info("Enter a valid total group size to see activation breakdown.")

    with colB:
        st.markdown("😊 Sentiment Distribution")
        fig2, ax2 = plt.subplots()
        df["Sentiment Category"].value_counts().plot.pie(autopct="%1.1f%%", ax=ax2)
        ax2.set_ylabel("")
        st.pyplot(fig2)

    st.subheader("💬 Top Discussion Topics")
    st.dataframe(pd.DataFrame(topics, columns=["Keyword", "Frequency"]))

    st.subheader("😄 Emoji Usage")
    st.dataframe(pd.DataFrame(emojis, columns=["Emoji", "Frequency"]))

    st.subheader("👥 Participant Engagement")
    selected_user = st.selectbox("Select a participant", df["Display Name"].unique())
    user_df = df[df["Display Name"] == selected_user]
    st.write(f"Total messages by {selected_user}: {len(user_df)}")

    st.subheader("📈 Engagement Timeline (Daily)")
    daily_counts = df.groupby("Date").size()
    fig3, ax3 = plt.subplots()
    daily_counts.plot(ax=ax3)
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Messages")
    st.pyplot(fig3)

    # ================= REPORT DOWNLOAD =================
    if st.button("📄 Download PDF Report"):
        file_path = generate_pdf_report(group_name or "Group", metrics_dict, topics, emojis)
        with open(file_path, "rb") as f:
            st.download_button("Download PDF", f, file_name=os.path.basename(file_path))

else:
    st.info("⬆️ Please upload a WhatsApp chat file to begin.")
