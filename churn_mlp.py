print(" Script started")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load Data
print("Loading data...")
data = pd.read_csv("churn_data.csv")
print(" Data loaded. Shape:", data.shape)
print(data.head())  # show first few rows

# 2. Features and Target
X = data[["Age", "Balance", "NumOfProducts", "IsActiveMember", "EstimatedSalary"]]
y = data["Exited"]

# 3. Train-Test Split
print("Splitting data into train and test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(" Split done. Train size:", X_train.shape, "Test size:", X_test.shape)

# 4. Feature Scaling
print("Scaling features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print(" Scaling complete.")

# 5. Build MLP Model
print("Building model...")
model = Sequential()
model.add(Dense(16, input_dim=X_train.shape[1], activation="relu"))
model.add(Dense(8, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

# 6. Compile Model
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
print(" Model compiled.")

# 7. Train Model
print("⚡ Training starting...")
history = model.fit(
    X_train,
    y_train,
    epochs=25,       # keep it small for testing
    batch_size=10,
    verbose=1,       #  ensures logs are shown
    validation_data=(X_test, y_test)
)

# 8. Evaluate Model
print(" Evaluating model...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=1)
print(f" Final Test Accuracy: {accuracy*100:.2f}%")
