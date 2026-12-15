import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Sample Dataset Create pannu
data = {
    'StudentID': [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
    'Department': ['CSE','CSE','ECE','MECH','CSE','ECE','MECH','CSE','ECE','MECH','CSE','ECE','MECH','CSE','ECE'],
    'StudyHours': [2,5,6,3,8,4,7,9,2,6,10,5,8,3,7],
    'Attendance': [55,75,80,60,90,70,85,95,50,82,98,72,88,58,84],
    'AssignmentScore': [40,65,70,45,85,60,78,92,35,75,95,62,80,42,76],
    'Marks': [42,62,71,48,86,61,79,93,36,76,96,64,81,44,77]
}
df = pd.DataFrame(data)

# 2. Basic Explore pannu
print("--- Shape ---")
print(df.shape)
print("\n--- First 5 Rows ---")
print(df.head())
print("\n--- Missing Values ---")
print(df.isnull().sum())
print("\n--- Describe ---")
print(df.describe())
print("\n--- Department Count ---")
print(df['Department'].value_counts())

# 3. Correlation - Edhu Marks kooda strong ah irukku?
print("\n--- Correlation with Marks ---")
print(df.corr(numeric_only=True)['Marks'].sort_values(ascending=False))

# 4. Department wise Average Marks
print("\n--- Department wise Average Marks ---")
print(df.groupby('Department')['Marks'].mean())

# 5. Graphs - EDA ku mukkiyam
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
sns.scatterplot(data=df, x='StudyHours', y='Marks', hue='Department')
plt.title('StudyHours vs Marks')

plt.subplot(1,2,2)
sns.scatterplot(data=df, x='Attendance', y='Marks')
plt.title('Attendance vs Marks')
plt.tight_layout()
plt.show()

# AssignmentScore vs Marks
plt.figure(figsize=(6,4))
sns.scatterplot(data=df, x='AssignmentScore', y='Marks', color='green')
plt.title('AssignmentScore vs Marks')
plt.show()

# Department wise Marks
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x='Department', y='Marks')
plt.title('Department wise Marks')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()