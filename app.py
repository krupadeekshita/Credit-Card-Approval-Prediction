from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load('credit_approval_model.pkl')

# Model train chesina 18 columns - manual ga rasam
FEATURES = [
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
    'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'DAYS_BIRTH',
    'DAYS_EMPLOYED', 'FLAG_MOBIL', 'FLAG_WORK_PHONE', 'FLAG_PHONE',
    'FLAG_EMAIL', 'OCCUPATION_TYPE', 'CNT_FAM_MEMBERS', 'AGE'
]

@app.route('/', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        data = []
        for feature in FEATURES:
            val = request.form.get(feature, 0)
            data.append(float(val))

        df = pd.DataFrame([data], columns=FEATURES)
        prediction = model.predict(df)

        result = "APPROVED ✅" if prediction[0] == 1 else "REJECTED ❌"
        return render_template('index.html', prediction=result, features=FEATURES)

    return render_template('index.html', features=FEATURES)

if __name__ == '__main__':
    app.run(debug=True)