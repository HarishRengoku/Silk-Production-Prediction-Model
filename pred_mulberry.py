import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

# 1️⃣ Load and clean data
df = pd.read_csv('Mulberry.csv', na_values=["NA", "na", "N/A", "NaN"])
df = df.fillna(0)

# 2️⃣ Melt to long format
df_melted = df.melt(id_vars=["State"], var_name="Year", value_name="Production")
df_melted["Production"] = pd.to_numeric(df_melted["Production"], errors="coerce").fillna(0)

# 3️⃣ Extract numeric year for sorting
df_melted['Year_num'] = df_melted['Year'].str.extract(r'(\d{4})').astype(int)
df_melted = df_melted.sort_values(by=['State', 'Year_num'])

# 4️⃣ One-hot encode state
ohe = OneHotEncoder(drop='first', sparse_output=False)  # Use sparse_output for compatibility
state_encoded = ohe.fit_transform(df_melted[['State']])
state_encoded_df = pd.DataFrame(state_encoded, columns=ohe.get_feature_names_out(['State']))

# Combine
df_melted = df_melted.reset_index(drop=True)
state_encoded_df = state_encoded_df.reset_index(drop=True)
df_final = pd.concat([df_melted.drop(columns=['State', 'Year']), state_encoded_df], axis=1)

# Features and target
X = df_final.drop(columns=['Production'])
y = df_final['Production']

# Train model
model = LinearRegression()
model.fit(X, y)

# 5️⃣ User Input
state_input = input("Enter the state: ").strip()
year_input = int(input("Enter the year (e.g., 2028): "))

# Get last known year of data
last_year = df_melted[df_melted['State'] == state_input]['Year_num'].max()

# Predict each year from last_year+1 to year_input
predictions = []
years = list(range(last_year + 1, year_input + 1))

for yr in years:
    state_array = ohe.transform([[state_input]])
    # Get the full list of feature names
    feature_names = ['Year_num'] + list(ohe.get_feature_names_out(['State']))

    # Create DataFrame with correct column names
    input_data = pd.DataFrame(
        np.concatenate(([[yr]], state_array), axis=1),
        columns=feature_names
    )

    # Predict
    predicted = model.predict(input_data)[0]

    predictions.append((yr, predicted))

# 📊 Show predictions
print("\n📊 Predicted Mulberry Silk Production:")
for year, val in predictions:
    print(f"  - {state_input} in {year}: {val:.2f} metric tons")

# 6️⃣ Plot actual + predicted
state_history = df_melted[df_melted['State'] == state_input].copy()

for year, val in predictions:
    state_history = pd.concat([state_history, pd.DataFrame({
        'Year_num': [year],
        'Production': [val]
    })], ignore_index=True)

# Sort for plotting
state_history = state_history.sort_values(by='Year_num')

# 📈 Trend Analysis
def analyze_trend(data):
    if len(data) < 5:
        return "📉 Not enough data to determine trend."

    # Get the last 5 actual + predicted points
    recent = data.tail(5)
    slope = np.polyfit(recent['Year_num'], recent['Production'], 1)[0]

    if recent['Production'].mean() < 1000:
        return "❗ Not enough silk for large-scale production."
    elif slope > 500:
        return "🚀 Rapid Increase in production."
    elif slope > 100:
        return "📈 Gradual Increase in production."
    elif slope < -500:
        return "⚠️ Rapid Decline in production."
    elif slope < -100:
        return "📉 Gradual Decline in production."
    else:
        return "➖ Production is stable."

trend_message = analyze_trend(state_history)

# 🖼️ Plotting
plt.figure(figsize=(10, 6))
plt.plot(state_history['Year_num'], state_history['Production'], marker='o', linestyle='-')
plt.axvline(x=year_input, color='red', linestyle='--', label='Final Prediction Year')
plt.title(f'Mulberry Silk Production for {state_input}')
plt.xlabel('Year')
plt.ylabel('Production (metric tons)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 🧠 Show trend-based recommendation
print(f"\n🧠 Recommendation for {state_input}: {trend_message}")

def predict_mulberry(state_input, year_input):
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.linear_model import LinearRegression

    df = pd.read_csv('Mulberry.csv', na_values=["NA", "na", "N/A", "NaN"])
    df = df.fillna(0)

    df_melted = df.melt(id_vars=["State"], var_name="Year", value_name="Production")
    df_melted["Production"] = pd.to_numeric(df_melted["Production"], errors="coerce").fillna(0)
    df_melted['Year_num'] = df_melted['Year'].str.extract(r'(\d{4})').astype(int)
    df_melted = df_melted.sort_values(by=['State', 'Year_num'])

    ohe = OneHotEncoder(drop='first', sparse_output=False)
    state_encoded = ohe.fit_transform(df_melted[['State']])
    state_encoded_df = pd.DataFrame(state_encoded, columns=ohe.get_feature_names_out(['State']))

    df_melted = df_melted.reset_index(drop=True)
    state_encoded_df = state_encoded_df.reset_index(drop=True)
    df_final = pd.concat([df_melted.drop(columns=['State', 'Year']), state_encoded_df], axis=1)

    X = df_final.drop(columns=['Production'])
    y = df_final['Production']

    model = LinearRegression()
    model.fit(X, y)

    # Predict from last year till requested year
    last_year = df_melted[df_melted['State'] == state_input]['Year_num'].max()

    predictions = []
    years = list(range(last_year + 1, year_input + 1))

    for yr in years:
        state_array = ohe.transform([[state_input]])
        feature_names = ['Year_num'] + list(ohe.get_feature_names_out(['State']))
        input_data = pd.DataFrame(
            np.concatenate(([[yr]], state_array), axis=1),
            columns=feature_names
        )
        predicted = model.predict(input_data)[0]
        predictions.append((yr, predicted))

    # Use the last prediction value
    predicted_production = predictions[-1][1]

    # Prepare history + predictions for trend analysis
    state_history = df_melted[df_melted['State'] == state_input].copy()

    for year, val in predictions:
        state_history = pd.concat([state_history, pd.DataFrame({
            'Year_num': [year],
            'Production': [val]
        })], ignore_index=True)

    state_history = state_history.sort_values(by='Year_num')

    def analyze_trend(data):
        if len(data) < 5:
            return "📉 Not enough data to determine trend."

        recent = data.tail(5)
        slope = np.polyfit(recent['Year_num'], recent['Production'], 1)[0]

        if recent['Production'].mean() < 1000:
            return "❗ Not enough silk for large-scale production."
        elif slope > 500:
            return "🚀 Rapid Increase in production."
        elif slope > 100:
            return "📈 Gradual Increase in production."
        elif slope < -500:
            return "⚠️ Rapid Decline in production."
        elif slope < -100:
            return "📉 Gradual Decline in production."
        else:
            return "➖ Production is stable."

    trend_message = analyze_trend(state_history)

    return f"{predicted_production:.2f}", trend_message

def predict_mulberry(state_input, year_input):
    # Your logic here...
    return f"{predicted_production:.2f}", trend_message


# ONLY runs if you execute this file directly (NOT on import)
if __name__ == "__main__":
    state_input = input("Enter the state: ").strip()
    year_input = int(input("Enter the year (e.g., 2026): "))
    pred, trend = predict_mulberry(state_input, year_input)
    print(f"Prediction: {pred} metric tons")
    print(f"Recommendation: {trend}")

