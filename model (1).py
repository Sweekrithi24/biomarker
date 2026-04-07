import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data_set_ALL_AML_train.csv")

# Remove non-numeric columns (Gene Description + Accession Number)
df = df.iloc[:, 2:]

# Convert categorical values to numeric
df = df.replace({'A': 0, 'P': 1, 'M': 2})

# Convert all values to numeric safely
df = df.apply(pd.to_numeric, errors='coerce')

# Fill missing values (if any)
df = df.fillna(0)

# Transpose (rows = samples, columns = genes)
df = df.T

# Load labels
labels = pd.read_csv("actual.csv")

# Extract target values
y = labels.iloc[:, 1].values

# Match X and y size
X = df.iloc[:len(y)]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create improved model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Print accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))