from transformers import AutoModelForSequenceClassification, AutoTokenizer
import os
import shutil

checkpoint_path = "results/checkpoint-1000"
save_path = "models/emotion_model"

# 🧽 Clean up old folder if it exists (sometimes causes the lock)
if os.path.exists(save_path):
    shutil.rmtree(save_path)

os.makedirs(save_path, exist_ok=True)

model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

# ✅ Use legacy saving method to avoid Windows "file lock"
model.save_pretrained(save_path, safe_serialization=False)
tokenizer.save_pretrained(save_path)

print("✅ Model exported successfully to:", save_path)
