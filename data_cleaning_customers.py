
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Load dataset
df = pd.read_csv("customers-100.csv")

# Preview
print("First 5 rows:")
print(df.head())

print("\nInfo:")
print(df.info())

# Check duplicates
print("\nDuplicate rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Display unique values for object columns
print("\nUnique values:")
for col in df.select_dtypes(include="object").columns:
    print(f"{col}:")
    print(df[col].unique())
    print("-" * 40)

# Rename columns (example)
df = df.rename(columns=lambda x: x.strip().replace(" ", "_").lower())

# Strip whitespace from string columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Replace sample values (modify as needed)
df = df.replace({"N/A": np.nan, "": np.nan})

# Drop a column if present
if "subscription_date" in df.columns:
    df = df.drop(columns=["subscription_date"])

# Drop rows with all missing values
df = df.dropna(how="all")

# Fill missing values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna("Unknown")

# SimpleImputer for numeric columns
num_cols = df.select_dtypes(include=np.number).columns
if len(num_cols) > 0:
    imputer = SimpleImputer(strategy="mean")
    df[num_cols] = imputer.fit_transform(df[num_cols])

# Convert numeric-looking columns
for col in df.columns:
    if df[col].dtype == "object":
        converted = pd.to_numeric(df[col], errors="ignore")
        df[col] = converted

# astype() example
for col in df.select_dtypes(include="float").columns:
    if (df[col].dropna() % 1 == 0).all():
        df[col] = df[col].astype("Int64")

# str.replace() example
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.replace("-", " ", regex=False)

# np.where() example
if "country" in df.columns:
    df["is_usa"] = np.where(df["country"].str.upper() == "UNITED STATES", "Yes", "No")

print("\nCleaned Data:")
print(df.head())

# Save cleaned dataset
df.to_csv("customers_cleaned.csv", index=False)
print("\nSaved as customers_cleaned.csv")
