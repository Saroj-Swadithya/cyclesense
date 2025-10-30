"""
Utilities:
- load emotion model locally
- predict emotion from text
- infer cycle phase from last period day and cycle length
- remedy mapping
- simple conversation state tracker class for followups
"""

import os
import json
import math
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

class EmotionModel:
    def __init__(self, model_dir="models/emotion_model"):
        # load tokenizer and model saved by train_emotion.py
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"{model_dir} not found. Train the model first.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        # load label mapping
        with open(os.path.join(model_dir, "label2id.json"), "r") as f:
            self.label2id = json.load(f)
        # invert mapping
        self.id2label = {v:k for k,v in self.label2id.items()}
        # create pipeline for convenience
        self.pipe = pipeline("text-classification", model=self.model, tokenizer=self.tokenizer, return_all_scores=True)

    def predict(self, text):
        # returns (label, score, scores_dict)
        outputs = self.pipe(text[:512])[0]  # list of dicts with label & score
        # outputs: [{'label': '0', 'score': 0.9}, ...] or labels may be strings if saved
        # We normalize labels: if numeric, map using id2label
        best = max(outputs, key=lambda x: x['score'])
        label_raw = best['label']
        # If model saved with string labels, keep directly; else map from id
        try:
            # label may be numeric string
            lid = int(label_raw)
            label = self.id2label.get(lid, str(lid))
        except:
            label = label_raw
        score = best['score']
        scores_dict = {}
        for d in outputs:
            try:
                lid = int(d['label'])
                lname = self.id2label.get(lid, str(lid))
            except:
                lname = d['label']
            scores_dict[lname] = d['score']
        return label, float(score), scores_dict

# --- cycle / phase logic ---
def infer_phase_from_day(day_of_cycle, cycle_length=28):
    """
    day_of_cycle: integer starting at 1
    cycle_length: typical cycle length
    phases:
    - Menstrual: day 1-5 (approx)
    - Follicular: day 6-13
    - Ovulation: day 14-16
    - Luteal: day 17-cycle_length
    This is approximate; we return the phase and a confidence score.
    """
    if day_of_cycle <= 0:
        return "unknown", 0.0
    d = int(day_of_cycle)
    if d <= 5:
        return "menstrual", 0.9
    elif 6 <= d <= 13:
        return "follicular", 0.8
    elif 14 <= d <= 16:
        return "ovulation", 0.85
    elif 17 <= d <= cycle_length:
        return "luteal", 0.9
    else:
        # out of typical range
        return "unknown", 0.4

# --- remedy mapping (simple, extensible) ---
REMEDY_MAP = {
    # (phase, emotion) -> recommendation text
    ("menstrual", "sad"): "Try light rest, a warm water bottle, and gentle stretching. Stay hydrated and consider magnesium-rich snacks.",
    ("menstrual", "angry"): "Take short breathing breaks. Warmth and rest can help. If pain is severe, consult a healthcare provider.",
    ("menstrual", "joy"): "Great! Maintain hydration and light activity if comfortable.",
    ("menstrual", "tired"): "Prioritize rest and iron-rich meals. Short naps can help.",
    ("luteal", "sad"): "This may be premenstrual mood. Try relaxing activities, gentle yoga, and talk to a close friend.",
    ("luteal", "anxious"): "Practice breathing exercises, reduce caffeine, and consider mindfulness. If persistent, seek professional support.",
    ("follicular", "happy"): "Energy may return in follicular phase. Light exercise and balanced nutrition are good.",
    ("ovulation", "happy"): "High energy — great for social or physical activities.",
    # default fallback
    ("any", "any"): "Try basic self-care: hydrate, rest, and gentle movement. If severe or persistent, consult a healthcare professional.",
}

def get_remedy(phase, emotion):
    # normalize keys
    p = phase if phase in ["menstrual","follicular","ovulation","luteal"] else "any"
    e = emotion.lower()[:10]  # coarse mapping; better to map exact labels
    # try exact match (emotion labels may vary)
    if (p, emotion) in REMEDY_MAP:
        return REMEDY_MAP[(p, emotion)]
    # map some common emotion synonyms
    if "sad" in e or "depress" in e:
        key = (p, "sad")
    elif "ang" in e or "anger" in e:
        key = (p, "angry")
    elif "tire" in e or "fatig" in e:
        key = (p, "tired")
    elif "anx" in e or "fear" in e:
        key = (p, "anxious")
    elif "joy" in e or "hap" in e or "love" in e:
        key = (p, "happy")
    else:
        key = ("any", "any")
    return REMEDY_MAP.get(key, REMEDY_MAP[("any","any")])

# --- conversation state (for simple follow-ups) ---
class ConversationState:
    def __init__(self):
        self.user_texts = []   # raw user messages in the session
        self.emotions = []     # predicted emotions per message
        self.last_period_day = None
        self.cycle_length = 28
        self.phase = None
        self.completed = False

    def add_user_message(self, text, emotion_pred):
        self.user_texts.append(text)
        self.emotions.append(emotion_pred)

    def set_last_period(self, last_period_day, cycle_length=28):
        try:
            d = int(last_period_day)
            self.last_period_day = d
            self.cycle_length = int(cycle_length)
            ph, conf = infer_phase_from_day(d, self.cycle_length)
            self.phase = ph
        except:
            self.last_period_day = None
            self.phase = None

    def summary(self):
        most_recent_emotion = self.emotions[-1] if self.emotions else None
        return {
            "messages": self.user_texts,
            "most_recent_emotion": most_recent_emotion,
            "phase": self.phase,
            "last_period_day": self.last_period_day
        }
print("Utils.py loaded successfully ✅")
