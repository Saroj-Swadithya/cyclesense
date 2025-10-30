import random

EMPATHETIC_REPLIES = {
    "happiness": [
        "That’s beautiful! 🌸 I love hearing that you’re feeling happy.",
        "Yay! Your joy is contagious 💕 Keep that energy alive!",
        "I’m smiling with you 😄 What made you so happy today?"
    ],
    "sadness": [
        "Oh, I’m really sorry you’re feeling this way 💔 Want to tell me what’s been making you sad?",
        "It’s okay to cry, really 💧 Sometimes letting it out helps.",
        "I’m here for you — you don’t have to carry this alone 🤍"
    ],
    "anger": [
        "I get that — anger means something matters deeply to you 🔥",
        "That sounds really frustrating 😔 Want to talk about what happened?",
        "It’s okay to feel angry — you’re safe here 💫"
    ],
    "fear": [
        "That sounds scary 😔 You’re safe here — want to take a deep breath together?",
        "Fear can be overwhelming, but you’re not alone 💕",
        "It’s okay to be afraid sometimes 🌷 You’re doing your best."
    ],
    "love": [
        "That’s so heartwarming 💖 Love makes life lighter, doesn’t it?",
        "Aww, that’s beautiful — love really changes our world 🌸",
        "Cherish that warmth — it’s what keeps us alive 💕"
    ],
    "neutral": [
        "Got it 🌸 How are you feeling about your day overall?",
        "Alright 💬 Want to talk about your mood or your cycle today?",
        "Thanks for sharing 💕 What’s been on your mind lately?"
    ],
}

def generate_empathetic_reply(emotion_label):
    emotion_label = emotion_label.lower()
    if emotion_label in EMPATHETIC_REPLIES:
        return random.choice(EMPATHETIC_REPLIES[emotion_label])
    else:
        return "I hear you 💜 Tell me more — I’m listening."