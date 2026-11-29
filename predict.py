
import joblib
import pandas as pd

# Load the saved model pipeline
model = joblib.load("models/house_price_model.pkl")

print("========== HOUSE PRICE PREDICTOR ==========")

# Get user input
longitude = float(input("Enter Longitude: "))
latitude = float(input("Enter Latitude: "))
housing_median_age = float(input("Enter Housing Median Age: "))
total_rooms = float(input("Enter Total Rooms: "))
total_bedrooms = float(input("Enter Total Bedrooms: "))
population = float(input("Enter Population: "))
households = float(input("Enter Households: "))
median_income = float(input("Enter Median Income: "))

ocean_proximity = input(
    "Enter Ocean Proximity (INLAND, NEAR OCEAN, NEAR BAY, ISLAND, <1H OCEAN): "
).strip().upper()

# Create input DataFrame
input_data = pd.DataFrame([{
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity": ocean_proximity
}])

# Predict house price
prediction = model.predict(input_data)

print("\n========== PREDICTION RESULT ==========")
print(f"Predicted House Value: ${prediction[0]:,.2f}")
