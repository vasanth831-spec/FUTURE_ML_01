# Cell 1 - Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')
print("✅ Step 1: Libraries imported successfully!")

# Cell 2 - Load Dataset
df = pd.read_csv('sales_data.csv', encoding='latin-1')
print("✅ Step 2: Dataset loaded!")
print("Shape:", df.shape)
print(df.head())

# Cell 3 - Explore the Data
print("\n✅ Step 3: Exploring Data...")
print("Columns:", df.columns.tolist())
print("\nMissing Values:")
print(df.isnull().sum())

# Cell 4 - Clean the Data
print("\n✅ Step 4: Cleaning Data...")
df = df[['Order Date', 'Sales', 'Category', 'Region']]
df['Order Date'] = pd.to_datetime(df['Order Date'], format='mixed', dayfirst=True)
df['Year'] = df['Order Date'].dt.year
df['Order Date'] = pd.to_datetime(df['Order Date'], format='mixed', dayfirst=True)
df['Quarter'] = df['Order Date'].dt.quarter
df['Day of Week'] = df['Order Date'].dt.dayofweek
df = df.dropna()
print("Data cleaned successfully!")
print(df.head())

# Cell 5 - Monthly Sales Trend Chart
print("\n✅ Step 5: Creating Charts...")
monthly_sales = df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
monthly_sales['Date'] = pd.to_datetime(monthly_sales[['Year', 'Month']].assign(Day=1))
plt.figure(figsize=(14, 5))
plt.plot(monthly_sales['Date'], monthly_sales['Sales'], marker='o', color='steelblue', linewidth=2)
plt.title('Monthly Sales Trend', fontsize=16)
plt.xlabel('Date')
plt.ylabel('Total Sales ($)')
plt.grid(True)
plt.tight_layout()
plt.savefig('monthly_sales_trend.png')
plt.show()
print("Chart 1 saved!")

# Cell 6 - Sales by Category Chart
category_sales = df.groupby('Category')['Sales'].sum().reset_index()
plt.figure(figsize=(8, 5))
sns.barplot(x='Category', y='Sales', data=category_sales, palette='viridis')
plt.title('Total Sales by Category', fontsize=16)
plt.xlabel('Category')
plt.ylabel('Total Sales ($)')
plt.tight_layout()
plt.savefig('sales_by_category.png')
plt.show()
print("Chart 2 saved!")

# Cell 7 - Prepare Data for ML Model
print("\n✅ Step 6: Preparing ML Model...")
df_model = pd.get_dummies(df[['Month', 'Quarter', 'Day of Week', 'Year', 'Category', 'Sales']],
                           columns=['Category'])
X = df_model.drop('Sales', axis=1)
y = df_model['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Cell 8 - Train the Model
print("\n✅ Step 7: Training Model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model trained successfully!")

# Cell 9 - Evaluate the Model
print("\n✅ Step 8: Evaluating Model...")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Mean Absolute Error (MAE): ${mae:.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"On average, predictions are off by ${mae:.2f}")

# Cell 10 - Actual vs Predicted Chart
plt.figure(figsize=(10, 5))
plt.plot(range(100), y_test[:100].values, label='Actual Sales', color='blue', linewidth=2)
plt.plot(range(100), y_pred[:100], label='Predicted Sales', color='red', linestyle='--', linewidth=2)
plt.title('Actual vs Predicted Sales', fontsize=16)
plt.xlabel('Sample Index')
plt.ylabel('Sales ($)')
plt.legend()
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.show()
print("Chart 3 saved!")

# Cell 11 - Business Insights
print("\n" + "="*50)
print("       BUSINESS INSIGHTS SUMMARY")
print("="*50)
print(f"✅ Total records analyzed: {len(df)}")
print(f"✅ Best performing category: {category_sales.loc[category_sales['Sales'].idxmax(), 'Category']}")
print(f"✅ Model MAE: ${mae:.2f}")
print(f"✅ Model RMSE: ${rmse:.2f}")
print(f"\n📌 Recommendation:")
print("   Focus marketing efforts on high-sales months")
print("   and top-performing categories to maximize revenue.")
print("="*50)