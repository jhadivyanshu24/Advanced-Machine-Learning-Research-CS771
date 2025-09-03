import pandas as pd
import numpy as np
import tensorflow as tf
from numpy import load
from keras import preprocessing
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Embedding, Dense
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

#####################################################################################
# Dataset 1

df = pd.read_csv('datasets/train/train_emoticon.csv')
sequences = df['input_emoticon'].values
labels = df['label'].values

tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(sequences)
tokenized_sequences = tokenizer.texts_to_sequences(sequences)
max_length = max([len(seq) for seq in tokenized_sequences])
padded_sequences = pad_sequences(tokenized_sequences, maxlen=max_length, padding='post')
X_train, X_test, y_train, y_test = train_test_split(padded_sequences, df['label'], test_size=0.2, random_state=42)
vocab_size = len(tokenizer.word_index) + 1 
embedding_dim = 64 
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length))
model.add(LSTM(128, return_sequences=False))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
X_train, X_val, y_train, y_val = train_test_split(padded_sequences, labels, test_size=1, random_state=42)
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_val, y_val), verbose=2)

# Evaluate on the validation set
loss, accuracy = model.evaluate(X_val, y_val)

# Define the RNN model function
def create_rnn_model():
    model = Sequential()
    vocab_size = len(tokenizer.word_index) + 1 
    embedding_dim = 8  
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length))
    model.add(LSTM(64))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

valid_df = pd.read_csv('datasets/valid/valid_emoticon.csv')
valid_sequences = valid_df['input_emoticon'].values
validation_labels = valid_df['label'].values

validation_sequences = tokenizer.texts_to_sequences(valid_sequences)
padded_validation_sequences = pad_sequences(validation_sequences, maxlen=max_length, padding='post')
validation_labels = np.array(validation_labels)

# Step 2: Create and train the model on the training dataset
model = create_rnn_model()
model.fit(padded_sequences, labels, epochs=10, batch_size=2, verbose=2)

# Step 3: Evaluate the model on the validation dataset
val_loss, emoticons_val_accuracy = model.evaluate(padded_validation_sequences, validation_labels)

test_df = pd.read_csv('datasets/test/test_emoticon.csv')
test_seq = test_df['input_emoticon'].values
maxlen = 100  
test_sequences = tokenizer.texts_to_sequences(test_seq)
test_padded = pad_sequences(test_sequences, maxlen=maxlen, padding='post')
predictions = model.predict(test_padded)
predicted_labels = (predictions > 0.5).astype(int)
with open('pred_emoticon.txt', 'w') as f:
    for label in predicted_labels:
        f.write(f"{label[0]}\n") 
#############################################################################################################

# Dataset 2

data = load('datasets/train/train_feature.npz')
features = data['features']
labels = data['label']   
features_list = features.tolist()
labels_list = labels.tolist()
X = np.array(features_list) 
y = np.array(labels_list) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the LSTM model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dense(1, activation='sigmoid'))  # Use 'softmax' for multi-class
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))

# Evaluate the model
loss, deepfeat_accuracy = model.evaluate(X_test, y_test)
data = load('datasets/valid/valid_feature.npz')
features = data['features']
labels = data['label']  
y_predict = model.predict(features)

data = load('datasets/test/test_feature.npz')
features = data['features'] 
y_predict = model.predict(features)
y_val_pred_classes = (y_predict > 0.5).astype(int).flatten()
with open('pred_deepfeat.txt', 'w') as f:
    for pred in y_val_pred_classes:
        f.write(f"{pred}\n")

####################################################################################################

# Dataset 3

train_df = pd.read_csv('datasets/train/train_text_seq.csv')
valid_df = pd.read_csv('datasets/valid/valid_text_seq.csv')

# Preprocess the input strings into sequences of integers
def preprocess_data(df):
    sequences = []
    for seq in df['input_str']:
        sequences.append([int(char) for char in seq])
    return np.array(sequences), df['label'].values

X_train, y_train = preprocess_data(train_df)
X_valid, y_valid = preprocess_data(valid_df)

# Pad the sequences to ensure they all have the same length
max_seq_length = max(X_train.shape[1], X_valid.shape[1])
X_train = pad_sequences(X_train, maxlen=max_seq_length, padding='post')
X_valid = pad_sequences(X_valid, maxlen=max_seq_length, padding='post')

# Encode the labels
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_valid = label_encoder.transform(y_valid)

# Define model creation function with fixed parameters
def create_lstm_model(input_length):
    model = Sequential()
    model.add(Embedding(input_dim=10, output_dim=64, input_length=input_length))
    model.add(LSTM(16, return_sequences=False))
    model.add(Dense(1, activation='sigmoid'))  # Use sigmoid activation
    return model

final_model = create_lstm_model(input_length=max_seq_length)
final_model.compile(optimizer=Adam(), loss=BinaryCrossentropy(), metrics=['accuracy'])

# Define EarlyStopping to prevent overfitting
early_stopping = EarlyStopping(
    monitor='val_accuracy',     # Metric to monitor
    patience=50,                # Number of epochs with no improvement after which training will be stopped
    mode='max',                 # We're interested in maximizing accuracy
    verbose=1                   # Print messages when stopping training
)
final_model.fit(X_train, y_train, epochs=200, batch_size=32, validation_data=(X_valid, y_valid), callbacks=[early_stopping])
loss, accuracy = final_model.evaluate(X_valid, y_valid)

# Function to train the model on a given portion of the data
def train_on_portion(percentage, X_train, y_train, X_valid, y_valid, max_seq_length):
    num_samples = int(percentage * len(X_train))
    X_train_subset = X_train[:num_samples]
    y_train_subset = y_train[:num_samples]
    model = create_lstm_model(input_length=max_seq_length)
    model.compile(optimizer=Adam(), loss=BinaryCrossentropy(), metrics=['accuracy'])
    
    history = model.fit(
        X_train_subset, y_train_subset, 
        epochs=200, batch_size=32, 
        validation_data=(X_valid, y_valid), 
        callbacks=[early_stopping], 
        verbose=0 
    )
    loss, accuracy = model.evaluate(X_valid, y_valid, verbose=0)
    return accuracy

text_seq_accuracy = train_on_portion(100, X_train, y_train, X_valid, y_valid, max_seq_length)

test_df = pd.read_csv('datasets/test/test_text_seq.csv')
test_seq = test_df['input_str']
def preprocess_data_test(df):
    sequences = []
    for seq in df['input_str']:
        sequences.append([int(char) for char in seq])
    return np.array(sequences)

X_test = preprocess_data_test(test_df)
X_test = pad_sequences(X_test, maxlen=max_seq_length, padding='post')
predictions = final_model.predict(X_test)
predicted_labels = (predictions > 0.5).astype(int)

with open('pred_textseq.txt', 'w') as f:
    for label in predicted_labels:
        f.write(f"{label[0]}\n")

#############################################################################################################

# Task 2

### 1. Preprocess Training Data

# Dataset 1: Emoticons preprocessing (for training)
df_train = pd.read_csv('datasets/train/train_emoticon.csv')
encoder = OneHotEncoder(handle_unknown='ignore')
encoded_emoticons_train = encoder.fit_transform(df_train['input_emoticon'].apply(lambda x: list(x)).tolist()).toarray()
df_train_features = pd.DataFrame(encoded_emoticons_train)

# Dataset 2: .npz file preprocessing (for training)
npz_file_train = np.load('datasets/train/train_feature.npz')
features_npz_train = npz_file_train['features']
labels_npz_train = npz_file_train['label']    
flattened_features_npz_train = features_npz_train.reshape(features_npz_train.shape[0], -1)
df_train2_features = pd.DataFrame(flattened_features_npz_train)

# Dataset 3: text seq file preprocessing (for training)
df_train_numeric = pd.read_csv('datasets/train/train_text_seq.csv')
df_train_numeric['input_str'] = df_train_numeric['input_str'].apply(lambda x: list(map(int, list(x))))
df_train3_features = pd.DataFrame(df_train_numeric['input_str'].tolist())
df_train_combined = pd.concat([df_train_features, df_train2_features, df_train3_features], axis=1)
train_labels = df_train['label']

### 2. Preprocess Validation Data (Ensure Consistency with Training)

# Dataset 1: Emoticons preprocessing (for validation)
df_val1 = pd.read_csv('datasets/valid/valid_emoticon.csv')
encoded_emoticons_val = encoder.transform(df_val1['input_emoticon'].apply(lambda x: list(x)).tolist()).toarray()
df_val1_features = pd.DataFrame(encoded_emoticons_val)

# Dataset 2: .npz file preprocessing (for validation)
npz_file_val = np.load('datasets/valid/valid_feature.npz')
features_npz_val = npz_file_val['features'] 
labels_npz_val = npz_file_val['label']
flattened_features_npz_val = features_npz_val.reshape(features_npz_val.shape[0], -1)
df_val2_features = pd.DataFrame(flattened_features_npz_val)

# Dataset 3: Numeric string preprocessing (for validation)
df_val3 = pd.read_csv('datasets/valid/valid_text_seq.csv')
df_val3['input_str'] = df_val3['input_str'].apply(lambda x: list(map(int, list(x))))
df_val3_features = pd.DataFrame(df_val3['input_str'].tolist())

df_val_combined = pd.concat([df_val1_features, df_val2_features, df_val3_features], axis=1)
val_labels = df_val1['label']

### 3. Train the Model on Varying Training Set Sizes

num_samples = int(1.0 * len(df_train_combined))
X_train_subset = df_train_combined[:num_samples]
y_train_subset = train_labels[:num_samples]
# Train a Random Forest model on the subset
model = RandomForestClassifier()
model.fit(X_train_subset, y_train_subset)
# Predict on the validation set
X_val = df_val_combined
y_val = val_labels
y_val_pred = model.predict(X_val)
combined_val_accuracy = accuracy_score(y_val, y_val_pred)

### 1. Preprocess Test Data
# Dataset 1: Emoticons preprocessing (for training)
df_test = pd.read_csv('datasets/test/test_emoticon.csv')
encoder = OneHotEncoder(handle_unknown='ignore')
encoded_emoticons_test = encoder.fit_transform(df_test['input_emoticon'].apply(lambda x: list(x)).tolist()).toarray()
df_test_features = pd.DataFrame(encoded_emoticons_train)

# Dataset 2: .npz file preprocessing (for training)
npz_file_test = np.load('datasets/test/test_feature.npz')
features_npz_test = npz_file_test['features']
flattened_features_npz_test = features_npz_test.reshape(features_npz_test.shape[0], -1)
df_test2_features = pd.DataFrame(flattened_features_npz_test)

# Dataset 3: text seq file preprocessing (for training)
df_test_numeric = pd.read_csv('datasets/test/test_text_seq.csv')
df_test_numeric['input_str'] = df_test_numeric['input_str'].apply(lambda x: list(map(int, list(x))))
df_test3_features = pd.DataFrame(df_test_numeric['input_str'].tolist())
df_test_combined = pd.concat([df_test_features, df_test2_features, df_test3_features], axis=1)
test_predictions = model.predict(df_test_combined)

with open('pred_combined.txt', 'w') as f:
    for pred in test_predictions:
        f.write(f"{pred}\n")

print(f'Emoticons Validation Accuracy: {emoticons_val_accuracy}')
print(f'Deepfeat Validation Accuracy: {deepfeat_accuracy:.2f}')
print(f"Text Seq Validation Accuracy: {text_seq_accuracy:.4f}")
print(f"Combined Validation Accuracy: {combined_val_accuracy:.4f}")