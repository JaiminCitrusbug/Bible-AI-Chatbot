# app_chat.py
import streamlit as st
from bible_rag import generate_bible_answer

st.set_page_config(
    page_title="Bible AI Study Assistant",
    layout="centered"
)

st.title("📖 Bible AI Study Assistant")
st.markdown("Chat with your AI-powered Bible study assistant (RAG-based).")

# -----------------------------
# Initialize chat history
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Render chat history
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# -----------------------------
# Chat input
# -----------------------------
if prompt := st.chat_input("Ask a Bible-related question..."):
    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Show user message immediately
    with st.chat_message("user"):
        st.write(prompt)

    # Assistant response
    with st.chat_message("assistant"):
        placeholder = st.empty()  # no ghost text

        with st.spinner("Searching Scripture and references..."):
            response = generate_bible_answer(
                question=prompt,
                chat_history=st.session_state.messages
            )

        placeholder.write(response)

    # Store assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
