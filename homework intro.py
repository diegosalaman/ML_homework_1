# Working with Pandas and NumPy
import pandas as pd
import numpy as np 
print(pd.__version__)
# Load the dataset
url = "https://raw.githubusercontent.com/alexeygrigorev/datasets/master/car_fuel_efficiency.csv"
df = pd.read_csv(url)

# Display the first rows of the dataset
print(df.head())

# Q1. How many records are in the dataset?
print("Number of records:", len(df))

# Q2. Which columns are available in the dataset?
print("Dataset columns:", df.columns)

# Q3. How many fuel types are present in the dataset?
print("Fuel types:", df["fuel_type"].unique())

# Q4. How many columns in the dataset contain missing values?
print("Number of columns with missing values:", df.isnull().any().sum())

# Q5. What is the maximum fuel efficiency of the cars from Asia?
print("Maximum fuel efficiency of cars from Asia:", 
      df[df["origin"] == "Asia"]["fuel_efficiency_mpg"].max())

# Q6. Median horsepower before filling missing values
print("Median horsepower before fillna:", df["horsepower"].median())

# Find the most frequent (mode) horsepower value
most_frequent_horsepower = df["horsepower"].mode()[0]

# Fill missing values in horsepower with the most frequent value
df["horsepower"] = df["horsepower"].fillna(most_frequent_horsepower)

# Recalculate the median horsepower
median_horsepower = df["horsepower"].median()
print("Median horsepower after fillna:", median_horsepower)

# Q7. Sum of weights of all cars from Asia using linear algebra
# Step 1: Select cars from Asia
cars_from_asia = df[df["origin"] == "Asia"]

# Step 2: Select 'vehicle_weight' and 'model_year' columns and take the first 7 rows
cars_from_asia = cars_from_asia[["vehicle_weight", "model_year"]]
seven_cars = cars_from_asia.head(7)

# Step 3: Convert to a NumPy array
x = seven_cars.values

# Step 4: Compute X^T * X
XTX = x.T.dot(x)

# Step 5: Compute the inverse of XTX
xtx_inv = np.linalg.inv(XTX)

# Step 6: Define a target vector Y
Y = np.array([1100, 1300, 800, 900, 1000, 1100, 1200])

# Step 7: Compute w = (X^T * X)^(-1) * X^T * Y
w = xtx_inv.dot(x.T).dot(Y)

# Step 8: Sum all elements of w
print("Sum of all elements of w:", w.sum())
