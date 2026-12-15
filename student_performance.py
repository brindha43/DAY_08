import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# 1. Dataset Create pannu (Sample data)
data = {
    'Study_Hours': [2, 4, 6, 8, 3, 5, 7, 9, 1, 10, 4, 6],
    'Attendance': [60, 75, 80, 90, 65, 78, 85, 95, 50, 98, 70, 88],
    'Department': ['CSE', 'ECE', 'CSE', 'MECH', 'ECE', 'CSE', 'MECH', 'CSE', 'ECE', 'MECH', 'CSE', 'ECE'],
    'Marks': [45, 60, 72, 85, 50, 68, 80, 92, 35, 95, 62, 78]
}
df = pd.DataFrame(data)

print("--- Dataset ---")
print(df)

# 2. Missing values check pannu
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 3. Department Encode pannu (Categorical -> Numeric)
# OneHotEncoder use panrom, yenna Department la order illa
df = pd.get_dummies(df, columns=['Department'], drop_first=True)
print("\n--- After Encoding Department ---")
print(df)

# 4. X and y select pannu
X = df.drop('Marks', axis=1)  # Features
y = df['Marks']               # Target
print("\n--- X (Features) ---")
print(X)
print("\n--- y (Target) ---")
print(y)

# 5. Train / Test Split pannu
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n--- Split Result ---")
print(f"X_train: {X_train.shape}")
print(f"X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}")
print(f"y_test: {y_test.shape}")

print("\nDone! Data ready for prediction model.")