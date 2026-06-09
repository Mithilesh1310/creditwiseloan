import joblib

model = joblib.load("loan_model.pkl")
print(type(model))