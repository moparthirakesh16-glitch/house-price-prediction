import pandas as pd
import numpy as np
import re
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Suppress all warnings
warnings.filterwarnings("ignore")

# Load dataset
file_path = "real_estate_dataset.json"
with open(file_path, "r", encoding="utf-8") as f:
    data = pd.read_json(f)

if list(data.columns) == ["real_estate_listings"]:
    df = pd.DataFrame(data.iloc[0]["real_estate_listings"])
else:
    df = data

print("File loaded successfully!")
print("DataFrame columns:", df.columns.tolist())

# Check for required columns
expected_columns = {"price", "size", "city", "type", "beds", "baths"}
if not expected_columns.issubset(set(df.columns)):
    raise KeyError(f"Expected columns {expected_columns} not found in DataFrame columns: {df.columns.tolist()}")

# Drop rows with missing values in 'price' or 'size'
df = df.dropna(subset=["price", "size"])

# Convert size values (handles cases like '800-1200 sqft')
def convert_size(size):
    numbers = re.findall(r'\d+', str(size))
    numbers = list(map(int, numbers))
    return np.mean(numbers) if numbers else np.nan

df["size"] = df["size"].apply(convert_size)
df = df.dropna(subset=["size"])

# Fill missing values for 'beds' and 'baths'
df["beds"] = df["beds"].fillna(0)
df["baths"] = df["baths"].fillna(0)

# Ensure bathrooms are less than bedrooms
df = df[df["baths"] < df["beds"]]

# Create new features
df = df.assign(
    price_per_sqft=lambda x: x["price"] / x["size"],
    age_of_property=lambda x: 2025 - x.get("year_built", 2025),
    beds_baths_ratio=lambda x: x["beds"] / x["baths"]
)

# Handle infinite and NaN values in new features
df["beds_baths_ratio"] = df["beds_baths_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0)

# Ensure all values are finite
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# Create price category bins
df["price_category"] = pd.qcut(df["price"], q=3, labels=["low", "medium", "high"])

# Encode categorical features
label_encoders = {}
categorical_columns = ["city", "type"]
for col in categorical_columns:
    df[col] = df[col].astype(str).str.lower()
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Define features and target
X = df[["beds", "baths", "size", "city", "type", "price_per_sqft", "age_of_property", "beds_baths_ratio"]]
y = df["price"]

# Ensure X contains only finite values
if not np.isfinite(X).all().all():
    raise ValueError("Feature matrix X contains NaN, Inf, or very large values!")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate model
y_pred = rf_model.predict(X_test)
print("Model Performance:")
print(f"MAE: {mean_absolute_error(y_test, y_pred):,.2f}")
print(f"MSE: {mean_squared_error(y_test, y_pred):,.2f}")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")

# Helper function for safe input
def safe_input(prompt, cast_func, error_message):
    while True:
        try:
            return cast_func(input(prompt))
        except ValueError:
            print(error_message)

print("\nEnter details to predict house price:")
user_beds = safe_input("Number of bedrooms: ", int, "Invalid integer.")
user_baths = safe_input("Number of bathrooms: ", int, "Invalid integer.")
while user_baths >= user_beds:
    print("Bathrooms must be less than bedrooms. Please re-enter.")
    user_baths = safe_input("Number of bathrooms: ", int, "Invalid integer.")

user_size = safe_input("Size in sqft: ", float, "Invalid number.")

user_city = input("City: ").lower()

# Updated Property type selection
valid_property_types = ["Residential land / Plot", "Villa", "Penthouse"]
print("Select Property Type from the following options:")
for i, pt in enumerate(valid_property_types, start=1):
    print(f"{i}. {pt}")

user_choice = safe_input("Enter the number corresponding to property type: ", int, "Invalid input, please enter a valid number")
while user_choice < 1 or user_choice > len(valid_property_types):
    print("Invalid choice. Please try again.")
    user_choice = safe_input("Enter the number corresponding to property type: ", int, "Invalid input, please enter a valid number")
user_type = valid_property_types[user_choice - 1].lower()

# Fallback encoding for new city/type
def encode_with_fallback(value, encoder, column_name):
    return encoder.transform([value])[0] if value in encoder.classes_ else -1

user_city_encoded = encode_with_fallback(user_city, label_encoders["city"], "city")
user_type_encoded = encode_with_fallback(user_type, label_encoders["type"], "type")

# Calculate average square feet per bedroom and bathroom
avg_bedroom_size = user_size / user_beds
avg_bathroom_size = user_size / user_baths

print(f"\nAverage size per bathroom: {avg_bedroom_size:.2f} sqft")
print(f"Average size per bedroom: {avg_bathroom_size:.2f} sqft")

# Predict house price
predicted_price = rf_model.predict([[user_beds, user_baths, user_size, user_city_encoded, user_type_encoded, user_size, 2, avg_bedroom_size / avg_bathroom_size]])[0]
print(f"\nPredicted House Price: ₹{predicted_price:,.2f}")
