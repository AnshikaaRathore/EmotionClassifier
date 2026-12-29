import os
import json
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, Embedding, LSTM, GlobalMaxPool1D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.losses import SparseCategoricalCrossentropy

# 1. Load dataset
df = pd.read_csv("dataset/Emotion_classify_Data.csv")

# 2. Encode emotion labels
categories = df["Emotion"].astype("category").cat.categories
df["Object"] = df["Emotion"].astype("category").cat.codes

print("Emotion mapping:")
for i, emotion in enumerate(categories):
    print(i, "=", emotion)

# 3. Split dataset (same as original notebook)
random_seed = 42
df_train, df_test = train_test_split(
    df, test_size=0.3, random_state=random_seed
)

# 4. Tokenization
MAX_VOCAB_SIZE = 2000

tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE)
tokenizer.fit_on_texts(df_train["Comment"])

sequences_train = tokenizer.texts_to_sequences(df_train["Comment"])
sequences_test = tokenizer.texts_to_sequences(df_test["Comment"])

total_words = len(tokenizer.word_index)

# 5. Padding
data_train = pad_sequences(sequences_train)
length = data_train.shape[1]

data_test = pad_sequences(sequences_test, maxlen=length)

# 6. Build original LSTM architecture
D = 50

i = Input(shape=(length,))
x = Embedding(total_words + 1, D)(i)
x = LSTM(32, return_sequences=True)(x)
x = GlobalMaxPool1D()(x)
x = Dense(len(categories))(x)

model = Model(i, x)

model.compile(
    loss=SparseCategoricalCrossentropy(from_logits=True),
    optimizer="adam",
    metrics=["accuracy"]
)

# 7. Train
history = model.fit(
    data_train,
    df_train["Object"],
    epochs=30,
    validation_data=(data_test, df_test["Object"])
)

# 8. Evaluate
predictions = model.predict(data_test)
y_pred = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(classification_report(
    df_test["Object"], y_pred,
    target_names=list(categories)
))

# 9. Save deployment files
os.makedirs("model", exist_ok=True)

model.save("model/emotion_lstm.keras")

with open("model/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

metadata = {
    "max_length": int(length),
    "max_vocab_size": MAX_VOCAB_SIZE,
    "total_words": int(total_words),
    "classes": list(categories)
}

with open("model/metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nModel and deployment files saved successfully!")
