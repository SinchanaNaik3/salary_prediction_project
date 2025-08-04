import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv('employee_salary_data.csv')

# Save a copy for ID-based lookup
full_data = data.copy()

# Drop ID and Name columns for training
data = data.drop(columns=['ID', 'Name'])

# Separate features and target
X = data.drop('Salary (INR)', axis=1)
y = data['Salary (INR)']

# Define categorical and numerical columns
categorical_cols = ['Education Level', 'Department', 'Gender']
numeric_cols = ['Experience (Years)', 'Age']

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first'), categorical_cols)
    ],
    remainder='passthrough'
)

# Create ML pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
print("Model Evaluation:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# === Predict salary by ID ===
emp_id = int(input("\nEnter Employee ID to predict salary: "))

if emp_id in full_data['ID'].values:
    emp_row = full_data[full_data['ID'] == emp_id].iloc[0]
    
    print("\nEmployee Details:")
    print(emp_row[['Name', 'Experience (Years)', 'Education Level', 'Department', 'Age', 'Gender']])
    
    # Create input for prediction
    input_features = pd.DataFrame([{
        'Experience (Years)': emp_row['Experience (Years)'],
        'Education Level': emp_row['Education Level'],
        'Department': emp_row['Department'],
        'Age': emp_row['Age'],
        'Gender': emp_row['Gender']
    }])
    
    # Predict salary
    predicted_salary = model.predict(input_features)
    print(f"\nPredicted Salary for {emp_row['Name']}: ₹{predicted_salary[0]:,.2f}")
else:
    print("❌ Employee ID not found in the dataset.")