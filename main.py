import pandas as pd

data = {
    "Accident_ID": [1, 2, 3, 4, 5],
    "Location": ["City", "Highway", "Village", "City", "Highway"],
    "Weather": ["Rainy", "Sunny", "Cloudy", "Rainy", "Sunny"],
    "Accidents": [10, 5, 3, 8, 6]
}

df = pd.DataFrame(data)

print("ROAD ACCIDENT DATASET")
print(df)
print("\nTOTAL ACCIDENTS:")
print(df["Accidents"].sum())

print("\nAVERAGE ACCIDENTS:")
print(df["Accidents"].mean())
print("\nLOCATION-WISE ACCIDENT ANALYSIS:")

location_data = df.groupby("Location")["Accidents"].sum()

print(location_data)
import matplotlib.pyplot as plt

location_data.plot(kind="bar")

plt.title("Location Wise Road Accidents")
plt.xlabel("Location")
plt.ylabel("Number of Accidents")

plt.show()
print("\nWEATHER-WISE ACCIDENT ANALYSIS:")

weather_data = df.groupby("Weather")["Accidents"].sum()

print(weather_data)
weather_data.plot(kind="bar")

plt.title("Weather Wise Road Accidents")
plt.xlabel("Weather Condition")
plt.ylabel("Number of Accidents")

plt.show()
highest_location = location_data.idxmax()
highest_accidents = location_data.max()

print("\nHIGHEST ACCIDENT LOCATION:")
print("Location:", highest_location)
print("Accidents:", highest_accidents)
print("\nDATA CLEANING")

print("Missing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nCleaned Dataset:")
print(df)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df[["Accident_ID"]]
y = df["Accidents"]

model = LinearRegression()

model.fit(X, y)

print("\nMACHINE LEARNING MODEL TRAINED SUCCESSFULLY")
new_data = pd.DataFrame({"Accident_ID": [6]})

prediction = model.predict(new_data)

print("\nACCIDENT PREDICTION:")
print("Predicted Accidents:", prediction[0])
print("\n" + "=" * 40)
print("ROAD ACCIDENT ANALYSIS AND PREDICTION")
print("=" * 40)

print("Total Accidents:", df["Accidents"].sum())
print("Highest Accident Location:", location_data.idxmax())
print("Highest Accident Count:", location_data.max())

print("\nProject Completed Successfully!")
print("=" * 40)
