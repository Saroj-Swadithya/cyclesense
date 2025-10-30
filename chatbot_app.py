#!/usr/bin/env python3
"""
Streamlit chatbot for CycleSense
Run: streamlit run chatbot_app.py
"""

import streamlit as st
from utils import EmotionModel, ConversationState, get_remedy, infer_phase_from_day
from empathetic_responses import generate_empathetic_reply
import os
import re
import random

# ----------------------------- #
# PAGE CONFIGURATION
# ----------------------------- #
st.set_page_config(page_title="CycleSense Chatbot", layout="centered")

# ----------------------------- #
# LOAD EMOTION MODEL
# ----------------------------- #
MODEL_DIR = "models/emotion_model"
try:
    emotion_model = EmotionModel(MODEL_DIR)
except Exception as e:
    st.error(f"Emotion model not found or failed to load: {e}")
    st.stop()

# ----------------------------- #
# INITIALIZE SESSION STATE
# ----------------------------- #
if 'conv' not in st.session_state:
    st.session_state['conv'] = ConversationState()
if 'history' not in st.session_state:
    st.session_state['history'] = []
if 'expect_day' not in st.session_state:
    st.session_state['expect_day'] = False
if 'last_bot_message' not in st.session_state:
    st.session_state['last_bot_message'] = ""

# ----------------------------- #
# HELPER FUNCTIONS
# ----------------------------- #
def extract_day_from_text(text):
    """Finds the day number from text like 'day 3' or 'period day 2'."""
    text_low = text.lower()
    m = re.search(r'(?:day\s*[:\-]?\s*|period day\s*[:\-]?\s*)(\d{1,2})', text_low)
    if m:
        return int(m.group(1))
    m2 = re.search(r'\b(\d{1,2})\b', text_low)
    if m2:
        return int(m2.group(1))
    return None


# Emotion label mapping for readability
LABEL_MAP = {
    "LABEL_0": "happiness",
    "LABEL_1": "sadness",
    "LABEL_2": "anger",
    "LABEL_3": "neutral",
    "LABEL_4": "fear",
    "LABEL_5": "love",
    "LABEL_6": "surprise",
    "LABEL_7": "confusion",
    "LABEL_8": "disgust",
    "LABEL_9": "desire",
    "LABEL_10": "shame",
    "LABEL_11": "sarcasm",
    "LABEL_12": "guilt"
}


def bot_respond(user_input):
    """Main chatbot logic"""
    conv = st.session_state['conv']
    reply_lines = []

    # Handle greetings first
    greetings = ["hi", "hello", "hey", "good morning", "good evening"]
    if any(word in user_input.lower() for word in greetings):
        reply_lines.append(random.choice([
            "Hey there! 🌸 How are you feeling today?",
            "Hi lovely! 💕 What’s on your mind?",
            "Hello 🌼 I’m glad to see you here — how are you doing?"
        ]))
        st.session_state["last_bot_message"] = "\n".join(reply_lines)
        return "\n\n".join(reply_lines)

    # Handle breathing exercise continuation
    # Handle breathing exercise continuation
    if "yes" in user_input.lower() and "breath" in st.session_state.get("last_bot_message", "").lower():
        reply_lines.append("Alright 🌬️ Let’s do this together:\n\n"
                        "Inhale slowly... 1, 2, 3 🌸\n"
                        "Hold... 1, 2 💫\n"
                        "Exhale gently... 1, 2, 3, 4 💕\n\n"
                        "Better?")
        # Set a flag to indicate the exercise is now done
        st.session_state["last_bot_message"] = "breathing_exercise_in_progress" # <-- RENAME THIS FLAG
        return "\n\n".join(reply_lines)
    # NEW: Check if the user is responding to the "Better?" prompt
    elif st.session_state.get("last_bot_message", "") == "breathing_exercise_in_progress":
        if "yes" in user_input.lower():
            reply_lines.append(random.choice([
                "I'm so glad to hear that 😌 Remember, you can always take a moment to breathe.",
                "That's wonderful! Just a few seconds can make a big difference. What else is on your mind?",
            ]))
        else: # Handles "no", "not really", etc.
            reply_lines.append(random.choice([
                "I understand. Sometimes it takes more than one try. Maybe a few affirmations would help instead?",
                "That's okay. Let's try something different. How about some soothing music or a change of environment, if you can manage it?",
            ]))
        # Clear the breathing state so the chatbot returns to normal conversation
        st.session_state["last_bot_message"] = ""
        return "\n\n".join(reply_lines)

        # Predict emotion
        label, score, _ = emotion_model.predict(user_input)
        emotion_label = LABEL_MAP.get(label, "neutral")
        conv.add_user_message(user_input, emotion_label)

        #reply_lines.append(f"💖 Detected emotion: **{emotion_label}** (confidence {score:.2f})")
        if score > 0.6:
            reply_lines.append(f"I hear a lot of **{emotion_label}** in your voice.")   

        # Generate empathetic human response
        empathy_reply = generate_empathetic_reply(emotion_label)
        reply_lines.append(empathy_reply)

        # Extract cycle day info
        day_found = extract_day_from_text(user_input)
        #empathy_reply = generate_empathetic_reply(emotion_label)

        if day_found:
            conv.set_last_period(day_found, conv.cycle_length)
            phase, conf = infer_phase_from_day(day_found, conv.cycle_length)
            conv.phase = phase

            # Combine empathetic response and phase detection naturally
            reply_lines.append(empathy_reply) # e.g., "It's okay to be afraid sometimes 🌷 You're doing your best."
            reply_lines.append(f"And since you mentioned Day {day_found}, it looks like you're in your **{phase}** phase.")

            # 3. Suggest gentle remedy
            remedy = get_remedy(phase, emotion_label)
            reply_lines.append(f"Based on how you’re feeling and your phase, here’s a gentle tip:\n\n> {remedy}")
            reply_lines.append("Would you like a short breathing exercise or some affirmations? (yes/no)")
        else:
            # If no day found, just provide the empathetic reply, and THEN ask for the day.
            reply_lines.append(empathy_reply)
            if conv.last_period_day is None:
                st.session_state['expect_day'] = True
                reply_lines.append("\n💭 By the way, could you tell me what day of your cycle it is today? (e.g., 'Day 3')")

                st.session_state["last_bot_message"] = "\n".join(reply_lines)
                return "\n\n".join(reply_lines)


# ----------------------------- #
# CHAT DISPLAY
# ----------------------------- #
def show_history():
    """Display chat messages nicely"""
    for speaker, text in st.session_state['history']:
        if speaker == "user":
            st.markdown(
                f"<div style='background-color:#E3F2FD;padding:8px;border-radius:10px;margin:4px;'>"
                f"<b>You:</b> {text}</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                f"<div style='background-color:#FCE4EC;padding:8px;border-radius:10px;margin:4px;'>"
                f"<b>CycleSense:</b> {text}</div>", unsafe_allow_html=True)


# ----------------------------- #
# MAIN CHAT UI
# ----------------------------- #
st.title("🌸 CycleSense — Women’s Emotional Cycle Chatbot")
st.markdown("Talk naturally — I’ll analyze your emotions and menstrual phase, then offer gentle, personalized care suggestions. 💬")

show_history()

user_input = st.text_input("Say something (e.g., 'I'm sad', 'Day 3 of my period')", key="user_input")

if st.button("Send"):
    if not user_input.strip():
        st.warning("Please type something so I can help.")
    else:
        st.session_state['history'].append(("user", user_input))

        if st.session_state.get('expect_day', False):
            try:
                # ... logic ...
                bot_reply = bot_respond(user_input)
            except Exception:
                bot_reply = "I couldn’t find a valid day number. Please reply with something like 'Day 3'."
        else:
            bot_reply = bot_respond(user_input)

        st.session_state['history'].append(("bot", bot_reply))
        # Line removed to avoid StreamlitAPIException
        st.rerun()
# ----------------------------- #
# QUICK TEST BUTTONS
# ----------------------------- #
st.markdown("---")
st.markdown("**💬 Quick test phrases:**")

col1, col2, col3 = st.columns(3)
if col1.button("😞 I'm feeling sad & bloated"):
    st.session_state['history'].append(("user", "I'm feeling sad and bloated"))
    bot_reply = bot_respond("I'm feeling sad and bloated")
    st.session_state['history'].append(("bot", bot_reply))
    st.rerun()

if col2.button("🩸 Day 2 of my period"):
    st.session_state['history'].append(("user", "Day 2 of my period"))
    bot_reply = bot_respond("Day 2 of my period")
    st.session_state['history'].append(("bot", bot_reply))
    st.rerun()

if col3.button("😟 I feel anxious and tired"):
    st.session_state['history'].append(("user", "I feel anxious and tired"))
    bot_reply = bot_respond("I feel anxious and tired")
    st.session_state['history'].append(("bot", bot_reply))
    st.rerun()

# ----------------------------- #
# FEEDBACK SECTION
# ----------------------------- #
st.markdown("---")
st.subheader("💌 Feedback")
st.write("If the recommendation was helpful, please let me know — feedback is stored locally to improve the model.")

fb_col1, fb_col2 = st.columns(2)
if fb_col1.button("👍 Helpful"):    
    with open("local_feedback.txt", "a") as f:
        f.write("helpful\n")
    st.success("Thanks! Your feedback was saved locally.")

if fb_col2.button("👎 Not helpful"):
    with open("local_feedback.txt", "a") as f:
        f.write("not_helpful\n")
    st.info("Thanks! Your feedback was recorded.")

# ----------------------------- #
# PRIVACY NOTE
# ----------------------------- #
st.markdown("---")
st.info("🔒 Privacy: All processing is local — your chat and feedback are never sent online. To clear data, delete `local_feedback.txt`.")
