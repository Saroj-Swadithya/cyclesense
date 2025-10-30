# train_emotion.py
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

# 1️⃣ Load your local emotion dataset
df = pd.read_csv("C:\\Users\\saroj\\OneDrive\\Documents\\Sem7 IA3\\Nlp\\cyclesense\\data\\emotions_dataset.csv")  # update the file name/path
df = df.sample(2000, random_state=42)  # Train on a smaller random subset for faster demo
print(df.head())


# 3️⃣ Encode labels
unique_labels = df['Label'].unique()
label2id = {Label: i for i, Label in enumerate(unique_labels)}
id2label = {i: label for label, i in label2id.items()}
df['Label'] = df['Label'].map(label2id)

# 4️⃣ Split dataset
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['Sentence'].tolist(), df['Label'].tolist(), test_size=0.2, random_state=42
)

# 5️⃣ Tokenize
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")

train_encodings = tokenize(train_texts)
val_encodings = tokenize(val_texts)

# 6️⃣ Build datasets manually
class EmotionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

train_dataset = EmotionDataset(train_encodings, train_labels)
val_dataset = EmotionDataset(val_encodings, val_labels)

# 7️⃣ Load model
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=len(unique_labels)
)

# 8️⃣ Training setup
training_args = TrainingArguments(
    output_dir='./results',
    do_eval=True,
    eval_steps=500,
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    max_steps=1000,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    save_total_limit=2,
)

training_args = TrainingArguments(
    output_dir='./results',
    do_eval=True,
    eval_steps=500,
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    max_steps=1000,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
)

# 9️⃣ Train model
trainer.train()

# 🔟 Save model
model.save_pretrained("./emotion_model")
tokenizer.save_pretrained("./emotion_model")
print("✅ Emotion model trained and saved successfully!")