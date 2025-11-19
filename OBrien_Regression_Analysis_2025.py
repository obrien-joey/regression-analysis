# 0. SETUP & DATA LOADING
import numpy as np                                      # used for math operations with arrays
import pandas as pd                                     # used for data manipulation and dataframes
import matplotlib.pyplot as plt                         # used for plotting graphs
from sklearn.linear_model import LinearRegression       # used for linear regression modeling
from sklearn.preprocessing import StandardScaler, PolynomialFeatures    # used for feature scaling and polynomial features
from sklearn.model_selection import train_test_split    # used for splitting data into training and testing sets
from sklearn.metrics import mean_squared_error          # used for calculating mean squared error
import math

# reproducibility - set random seed so results are reproducible
np.random.seed(42)

# Load Auto MPG dataset from UCI
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"

# Define column names in the dataset
colnames = ["mpg", "cylinders", "displacement", "horsepower", "weight",
            "acceleration", "model_year", "origin", "car_name"]

# Read dataset into pandas DataFrame
# delim_whitespace=True handles space-separated values (not commas)
# na_values='?' tells pandas to treat '?' as a missing value (NaN)
df = pd.read_csv(url, delim_whitespace=True, names=colnames, na_values='?')

# Show first five rows and data types of each column
print("First 5 rows:\n", df.head())
print("\nDtypes:\n", df.dtypes)

# --- Clean NaN horsepower values and drop non-essential columns ---
# horsepower contains '?' entries which became NaN. We'll impute these with the median horsepower.
print("\nNumber of NaN horsewpower entries before cleanup:", df['horsepower'].isna().sum())

# Impute median horsepower
hp_median = df['horsepower'].median()
df['horsepower'] = df['horsepower'].fillna(hp_median)

print("Number of NaN horsepower entries after imputation:", df['horsepower'].isna().sum())

# Drop non-essential column 'car_name' (string)
if 'car_name' in df.columns:
    df = df.drop(columns=['car_name'])

# Verify numerica columns and shapes
print("\nColumns used for regression:", df.columns.tolist())
print("Dataset shape after cleanup:", df.shape)

# Define X and y
X = df.drop(columns=['mpg']).copy()
y = df['mpg'].copy()

#List numeric features available
print("\nNumeric features available:", X.columns.tolist())

##################################################################
# 1. FEATURE INFLUENCE (COEFFICIENTS)
##################################################################
print('\n' + '='*50)
print("STEP 1: FINDING WHICH FEATURE AFFECT MPG MOST")
print('='*50)

# Determine raw coefficients to see which features matter most
lr_raw = LinearRegression()     # Create linear regression model
lr_raw.fit(X, y)                # Train model on all features

# Scale (normalize) features so we can compare coefficients fairly
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)      # Transform features to have mean-0, std=1
lr_scaled = LinearRegression()
lr_scaled.fit(X_scaled, y)          # Train another model on scaled features

# Combine results into a DataFrame
summary = pd.DataFrame({
    'Feature': X.columns,                   # Feature names
    'Raw Coefficient': lr_raw.coef_,        # original coefficients
    'Standardized_Coefficient': lr_scaled.coef_,    # coefficients on scaled features
    'Absolute Std Coef': np.abs(lr_scaled.coef_),   # absolute value of standardized coefficients
}).sort_values('Absolute Std Coef', ascending=False)    # sort by absolute standardized coef descending

# print summary
print("\nFeature influence analysis:")
print(summary)

# Pick the top 2 most important features (highest coefficients by abs value)
top_2_features = summary.head(2)['Feature'].tolist()
print(f"\nTop 2 features selected: {top_2_features}")

""" OBSERVATION : 
Weight and model_year are most important features.
Weight has a strong negative effect, as the weight increases, mpg decreases.
Model_year has a positive effect, as the model year increases (newer cars), mpg increases.
"""
##############################################################
# 2. SIMPLE 2-FEATURE LINEAR REGRESSION (TRAIN/TEST)
###############################################################

print('\n' + '='*50)
print("STEP 2: BUILDING 2-FEATURE PREDICTION MODEL")
print('=' * 50)

# Use only the top 2 features for this model
X_top2 = X[top_2_features]

# Split data into training/testing set (90/10)
X_train, X_test, y_train, y_test = train_test_split(X_top2, y, test_size=0.1, random_state=42)

# print how many cars are in train and test sets
print(f"\nTraining cars: {X_train.shape[0]}")
print(f"Test cars: {X_test.shape[0]}")

# Create and train the linear regression model on training data
lr_2feat = LinearRegression()
lr_2feat.fit(X_train, y_train)

# Make predictions for MPG for both train and test sets
y_pred_train = lr_2feat.predict(X_train)
y_pred_test = lr_2feat.predict(X_test)

# Calculate model error using RMSE (Root Mean Squared Error) - lower is better
rmse_train = math.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = math.sqrt(mean_squared_error(y_test, y_pred_test))

# Print results: intercept, coefficients, and RMSE
print(f"\n2-Feature Model Results:")
print(f"Intercept: {lr_2feat.intercept_:.4f}")
for feature, coef in zip(top_2_features, lr_2feat.coef_):
    print(f"    Coef ({feature}): {coef:.4f}")
print(f"Training RMSE: {rmse_train:.4f} MPG")
print(f"Test RMSE: {rmse_test:.4f} MPG")


# Calculate residuals for train and test sets(errors = actual - predicted)
residuals_train = y_train - y_pred_train
residuals_test = y_test - y_pred_test

print("\nResiduals Analysis:")
print(f"Training residuals - Mean: {residuals_train.mean():.4f}")
print(f"Test residuals - Mean: {residuals_test.mean():.4f}")

'''
# OBSERVATION:
From the 2-feature model results:
- We see that weight negatively affects MPG, while model year
    positively affects MPG.
- The test and training RMSE values are close, indicating 
    good generalization and no overfitting.
'''

##############################################################
# 3. VISUAL DIAGNOSTICS (Actual vs Predicted & Residuals)
##############################################################

print('\n' + '='*50)
print("STEP 3: VISUAL RESULTS")
print('='*50)

# Create a large plotting area for 6 subplots
plt.figure(figsize=(15, 10))

# Plot 1: Training - Actual vs Predicted
plt.subplot(2, 3, 1)    # 2 rows, 3 columns, plot 1
plt.scatter(y_train, y_pred_train, alpha=0.6, color='blue')     # plot predictions, alpha is opacity level between [0,1]
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', linewidth=2)    # 'r--' is red dashed line
plt.xlabel('Actual MPG')
plt.ylabel('Predicted MPG')
plt.title('Training: Actual vs Predicted')
plt.grid(True, alpha=0.3)

# Plot 2: Test - Actual vs Predicted
plt.subplot(2, 3, 2)
plt.scatter(y_test, y_pred_test, alpha=0.6, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel('Actual MPG')
plt.ylabel('Predicted MPG')
plt.title('Test: Actual vs Predicted')
plt.grid(True, alpha=0.3)

# Plot 3: Training - Residuals vs Predicted
plt.subplot(2, 3, 3)
plt.scatter(y_pred_train, residuals_train, alpha=0.6, color='blue')
plt.axhline(0, color='r', linestyle='--', linewidth=2)  # horizontal line at y=0 - reference line for residuals
plt.xlabel('Predicted MPG')
plt.ylabel('Residuals')
plt.title('Training: Residuals vs Predicted')
plt.grid(True, alpha=0.3)

# Plot 4: Test - Residuals vs Predicted
plt.subplot(2, 3, 4)
plt.scatter(y_pred_test, residuals_test, alpha=0.6, color='green')
plt.axhline(0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Predicted MPG')
plt.ylabel('Residuals')
plt.title('Test: Residuals vs Predicted')
plt.grid(True, alpha=0.3)

# Plot 5: Training Residual Distribution
plt.subplot(2, 3, 5)
plt.hist(residuals_train, bins=20, color='blue', alpha=0.7, edgecolor='black')
plt.axvline(residuals_train.mean(), color='red', linestyle='--', label=f'Mean: {residuals_train.mean():.3f}')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Training Residuals Distribution')
plt.legend()    
plt.grid(True, alpha=0.3)


# Plot 6: Test Residual Distribution
plt.subplot(2, 3, 6)
plt.hist(residuals_test, bins=20, color='green', alpha=0.7, edgecolor='black')
plt.axvline(residuals_test.mean(), color='red', linestyle='--', label=f'Mean: {residuals_test.mean():.3f}')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Test Residuals Distribution')
plt.legend()    
plt.grid(True, alpha=0.3)

plt.tight_layout()  # organizes subplots neatly
plt.show()          # show all plots

"""
# OBSERVATION:
The actual vs predicted plots show that the linear model captures the general
relationship between our top 2 features and MPG, but there is some scatter for higher MPG cars.
The residuals vs predicted plots show a curved pattern, suggesting that the 
relationship may not be strictly linear.
The histograms reveal that the residuals are centered near zero, roughly a normal distribution,
indicating no major bias or skewing in predictions.
"""
############################################################################
# 4. NONLINEAR TRANSFORM EXPERIMENTS (log / poly degree 2 / poly degree 3)
############################################################################

print('\n' + '='*50)
print("STEP 4: NONLINEAR TRANSFORM EXPERIMENTS")
print('='*50)

# Store results from all models
results = []

# Baseline: the original 2-feature model (no transformations)
results.append({
    'Model': 'Baseline',
    'Test_RMSE': rmse_test,
    'Residual_Mean': residuals_test.mean()
})

# LOG_FEATURES : Apply log to features
X_train_log = np.log1p(X_train)  # log1p handles zero values safely
X_test_log = np.log1p(X_test)

lr_log_feat = LinearRegression()
lr_log_feat.fit(X_train_log, y_train)
y_pred_log_feat = lr_log_feat.predict(X_test_log)

rmse_log_feat = math.sqrt(mean_squared_error(y_test, y_pred_log_feat))
residuals_log_feat = y_test - y_pred_log_feat

results.append({
    'Model': 'LOG_FEATURES',
    'Test_RMSE': rmse_log_feat,
    'Residual_Mean': residuals_log_feat.mean()
})

# LOG_TARGET: Apply log to MPG, predict, then convert back
y_train_log = np.log1p(y_train)   # log-transform mpg values

lr_log_target = LinearRegression()
lr_log_target.fit(X_train, y_train_log)
y_pred_log_target = lr_log_target.predict(X_test)
y_pred_log_target = np.expm1(y_pred_log_target)  # convert back from log scale

rmse_log_target = math.sqrt(mean_squared_error(y_test, y_pred_log_target))
residuals_log_target = y_test - y_pred_log_target

results.append({
    'Model': 'LOG_TARGET',
    'Test_RMSE': rmse_log_target,
    'Residual_Mean': residuals_log_target.mean()
})

# POLY2: Polynomial features degree 2
poly2 = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly2 = poly2.fit_transform(X_train)
X_test_poly2 = poly2.transform(X_test)

lr_poly2 = LinearRegression()
lr_poly2.fit(X_train_poly2, y_train)
y_pred_poly2 = lr_poly2.predict(X_test_poly2)

rmse_poly2 = math.sqrt(mean_squared_error(y_test, y_pred_poly2))
residuals_poly2 = y_test - y_pred_poly2

results.append({
    'Model': 'POLY2',
    'Test_RMSE': rmse_poly2,
    'Residual_Mean': residuals_poly2.mean()
})

# POLY3: Polynomial features degree 3
poly3 = PolynomialFeatures(degree=3, include_bias=False)
X_train_poly3 = poly3.fit_transform(X_train)
X_test_poly3 = poly3.transform(X_test)

lr_poly3 = LinearRegression()
lr_poly3.fit(X_train_poly3, y_train)
y_pred_poly3 = lr_poly3.predict(X_test_poly3)

rmse_poly3 = math.sqrt(mean_squared_error(y_test, y_pred_poly3))
residuals_poly3 = y_test - y_pred_poly3

results.append({
    'Model': 'POLY3',
    'Test_RMSE': rmse_poly3,
    'Residual_Mean': residuals_poly3.mean()
})

# Create a comparison table of all models
results_df = pd.DataFrame(results)
print("\nModel Comparison:")
print("=" * 40)
print(f"{'Model':<12} {'Test RMSE':<12} {'Residual Mean':<12}") # left align column names and reserve 12 spaces
print("-" * 40)

for _, row in results_df.iterrows():
    print(f"{row['Model']:<12} {row['Test_RMSE']:<12.4f} {row['Residual_Mean']:<12.4f}")

# Find the best model (lowest RMSE)
best_model = results_df.loc[results_df['Test_RMSE'].idxmin()]
print(f"\nBest Model: {best_model['Model']} with RMSE: {best_model['Test_RMSE']:.4f}")

""" OBSERVATION:
- Nonlinear transformation experiments improved performance over the baseline.
- The log_target model performed better than log_features, suggesting that the
MPG values benefit from a log-scaled prediction.
- POLY3 model achieved the lowest RMSE, indicating that a cubic relationship 
better captures the MPG dynamics.
"""

###########################################################
# 5. CONCLUSIONS
###########################################################

print('\n' + '='*50)
print("STEP 5: CONCLUSIONS")
print('='*50)

print('\nKey Findings:')
print("- Weight and model year are the most influential features for predicting MPG.")
print("- The model confirms real-world intuitions: newer, lighter cars are more fuel-efficient.")
print("- The residual vs predicted plots reveal a curved pattern, suggesting that the relationship" \
" may not be strictly linear.")
print("- Overall, non-linear transformations enhance predictive accuracy" \
" compared to the baseline linear model, and " \
"Polynomial degree 3 transformation provided the best performance.")
print("- The model is healthy (residuals are essentially normall distributed and " \
"overfitting is extremely minimal).\n")
print('~' * 50)

