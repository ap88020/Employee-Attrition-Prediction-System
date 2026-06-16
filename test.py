import pickle
import pandas as pd

# Load model
with open("model/attrition_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load columns
with open("model/columns.pkl", "rb") as f:
    columns = pickle.load(f)

employee = {
    "Age": 22,
    "MonthlyIncome": 2000,
    "DistanceFromHome": 30,
    "TotalWorkingYears": 1,
    "YearsAtCompany": 0
}

df = pd.DataFrame([employee])

# Ensure same columns as training
df = df.reindex(columns=columns, fill_value=0)

prediction = model.predict(df)[0]
probability = model.predict_proba(df)[0][1]

print("Prediction:", prediction)
print(f"Attrition Probability: {probability:.2%}")

prediction = model.predict(df)[0]
probability = model.predict_proba(df)[0][1]


if prediction == 1:
    print("⚠ High Risk: Employee likely to leave")
else:
    print("✅ Low Risk: Employee likely to stay")