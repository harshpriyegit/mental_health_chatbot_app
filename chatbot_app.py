import streamlit as st
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import matplotlib.pyplot as plt

# Load model and tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=4)
labels = ["Normal", "Anxious", "Depressed", "Stressed"]
tips = {
    "Normal": "Keep up your healthy habits! 😊",
    "Anxious": "Try deep breathing or short walks to relax.",
    "Depressed": "Talk to someone you trust. You're not alone.",
    "Stressed": "Take a break, breathe deeply, and focus on small wins."
}

# Session state to store chat and mood history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "mood_log" not in st.session_state:
    st.session_state.mood_log = []

def predict_mental_state(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    prediction = torch.argmax(outputs.logits)
    return labels[prediction.item()]

# UI
st.set_page_config(page_title="Mental Health Chatbot+", page_icon="💬")
st.title("💬 Mental Health Chatbot Assistant")
st.markdown("🧠 _Share how you're feeling and receive emotional insights._")

user_input = st.text_input("You:", key="user_input", placeholder="I'm overwhelmed with tasks...")

if st.button("Send"):
    if user_input.strip():
        user_msg = user_input.strip()
        bot_emotion = predict_mental_state(user_msg)
        suggestion = tips[bot_emotion]

        st.session_state.chat_history.append(("You", user_msg))
        st.session_state.chat_history.append(("Bot", f"Detected emotional state: **{bot_emotion}**"))
        st.session_state.chat_history.append(("Bot", f"📝 Tip: {suggestion}"))
        st.session_state.mood_log.append(bot_emotion)

# Chat history
st.markdown("---")
for speaker, message in st.session_state.chat_history:
    st.markdown(f"**{'🧑‍💬 You' if speaker == 'You' else '🤖 Bot'}:** {message}")

# Mood history chart
if st.session_state.mood_log:
    st.markdown("---")
    st.subheader("📊 Mood History This Session")
    mood_counts = {mood: st.session_state.mood_log.count(mood) for mood in labels}
    fig, ax = plt.subplots()
    ax.bar(mood_counts.keys(), mood_counts.values(), color=["green", "orange", "blue", "red"])
    ax.set_ylabel("Count")
    ax.set_title("Detected Emotional States")
    st.pyplot(fig)
