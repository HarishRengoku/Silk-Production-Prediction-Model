from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

states = sorted([
    "Andhra Pradesh", "Assam", "Bihar", "Chhattisgarh", "Jammu & Kashmir",
    "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra",
    "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal"
])

silk_types = ["Mulberry", "Tasar", "Eri", "Muga"]
years = list(range(2026, 3000))


def load_and_prepare_data(file_name):
    df = pd.read_csv(file_name, na_values=["NA", "na", "N/A", "NaN"])
    df = df.fillna(0)

    #Coverting Rows to columns and columns to rows
    df_melted = df.melt(id_vars=["State"], var_name="Year", value_name="Production")
    df_melted["Production"] = pd.to_numeric(df_melted["Production"], errors="coerce").fillna(0)

    #Extracting the first 4 digit in the year
    df_melted['Year_num'] = df_melted['Year'].str.extract(r'(\d{4})').astype(int)
    df_melted = df_melted.sort_values(by=['State', 'Year_num'])

    #Dropping duplicate values
    df_melted = df_melted.drop_duplicates()
    return df_melted


def evaluate_model_time_split(df_final):

    #Performing a time based split for training and testing
    train = df_final[df_final['Year_num'] <= 2018]
    test = df_final[df_final['Year_num'] > 2018]

    #If the test or training data is empty return this
    if test.empty or train.empty:
        return {
            "R2": None,
            "Within10%": None
        }

    #Seperating the Features and Target for both Train and Test Seperately
    X_train = train.drop(columns=['Production'])
    y_train = train['Production']
    X_test = test.drop(columns=['Production'])
    y_test = test['Production']

    #Building the model, fitting the model using the trained data
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    tolerance = 0.10
    within_tol = abs(y_test - y_pred) <= (tolerance * y_test)
    pseudo_acc = within_tol.mean() * 100

    return {
        "R2": r2,
        "Within10%": pseudo_acc
    }


def train_model(df_melted):

    ohe = OneHotEncoder(drop='first', sparse_output=False) #Dropping the first column to avoid multiCollinearity
                                                           #and setting sparse to false since most values are zeroes

    state_encoded = ohe.fit_transform(df_melted[['State']])
    state_encoded_df = pd.DataFrame(state_encoded, columns=ohe.get_feature_names_out(['State']))

    df_melted = df_melted.reset_index(drop=True)    #Making sure alignemnt is clean
    state_encoded_df = state_encoded_df.reset_index(drop=True) #Dropping State and year because they are non-numeric and are already encoded
    df_final = pd.concat([df_melted.drop(columns=['State', 'Year']), state_encoded_df], axis=1) #Concat everything

    # Splitting it into Features X and Target Y
    X = df_final.drop(columns=['Production']) #Droping Production only and using State and Year (Features)
    y = df_final['Production'] #Target Variable

    model = LinearRegression() #Initiating the linear regression model and fitting X, y
    model.fit(X, y)

    eval_scores = evaluate_model_time_split(df_final) #Evaluating the models performance
    return model, ohe, df_melted, eval_scores


def make_prediction(model, ohe, df_melted, state_input, year_input):
    last_year = df_melted[df_melted['State'] == state_input]['Year_num'].max() #Gets the most recent year of the recorded data

    #Defining the range of years you need prediction for
    predictions = []
    years_range = list(range(last_year + 1, year_input + 1))


    for yr in years_range:
        state_array = ohe.transform([[state_input]]) #Converts state into OneEncoded Array
        feature_names = ['Year_num'] + list(ohe.get_feature_names_out(['State']))

        input_data = pd.DataFrame(np.concatenate(([[yr]], state_array), axis=1), columns=feature_names) #merges year with one hot state array

        predicted = model.predict(input_data)[0] #Gives the production value for that state and year
        predictions.append((yr, predicted))

    predicted_production = predictions[-1][1] #Final Predicted value

    state_history = df_melted[df_melted['State'] == state_input].copy()
    for year, val in predictions:
        state_history = pd.concat([state_history, pd.DataFrame({'Year_num': [year], 'Production': [val]})], ignore_index=True)
    state_history = state_history.sort_values(by='Year_num')

    return predicted_production, state_history


def analyze_trend(data):
    if len(data) < 5:
        return " Not enough data to determine trend."
    recent = data.tail(5)
    slope = np.polyfit(recent['Year_num'], recent['Production'], 1)[0]

    if recent['Production'].mean() < 1000:
        return "! Not enough silk for large-scale production. Not Suitable."
    elif slope > 500:
        return " Rapid Increase in production. Suitable."
    elif slope > 100:
        return " Gradual Increase in production. Suitable in a few years"
    elif slope < -500:
        return " Rapid Decline in production. Might take a few years to become stable."
    elif slope < -100:
        return " Gradual Decline in production. Might become Unsuitable"
    else:
        return " Production is stable. Suitable for Production."


def generate_plot(df, selected_state, year_input):
    plt.figure(figsize=(10, 5))
    plt.plot(df['Year_num'], df['Production'], marker='o')
    plt.title(f"Silk Production in {selected_state}")
    plt.xlabel("Year")
    plt.ylabel("Production")
    plt.axvline(x=year_input, color='red', linestyle='--', label='Prediction Year')
    plt.legend()
    plt.grid(True)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return encoded


def predict_silk(silk_type, state_input, year_input):
    filename = f"{silk_type}.csv"
    df_melted = load_and_prepare_data(filename)
    model, ohe, df_melted, eval_scores = train_model(df_melted)
    predicted_production, state_history = make_prediction(model, ohe, df_melted, state_input, year_input)
    trend_message = analyze_trend(state_history)
    plot_url = generate_plot(state_history, state_input, year_input)

    # Log evaluation to console
    print(f"🔹 {silk_type} - Time-Based Evaluation:")
    print(f" R²: {eval_scores['R2']:.4f} | % within ±5%: {eval_scores['Within10%']:.1f}%")

    return f"{predicted_production:.2f}", trend_message, plot_url


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    recommendation = None
    plot_url = None
    selected_state = None
    selected_year = None
    selected_silk = None

    if request.method == "POST":
        selected_state = request.form.get("state")
        selected_year = request.form.get("year")
        selected_silk = request.form.get("silk")

        if selected_state and selected_year and selected_silk:
            try:
                year = int(selected_year)
                prediction, recommendation, plot_url = predict_silk(selected_silk, selected_state, year)
            except ValueError:
                prediction = None
                recommendation = " Invalid year format. Please enter a number."

    return render_template(
        "index.html",
        states=states,
        years=years,
        silk_types=silk_types,
        prediction=prediction,
        recommendation=recommendation,
        plot_url=plot_url,
        selected_state=selected_state,
        selected_year=selected_year,
        selected_silk=selected_silk
    )


app.run(debug=True, port=5001)
