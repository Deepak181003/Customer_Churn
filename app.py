from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer

app = Flask(__name__)

# -----------------------------
# LOAD DATA
# -----------------------------
def load_data():

    df = pd.read_csv("telco_data.csv")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1,12,24,48,100],
        labels=["New","1-2 yrs","2-4 yrs","Loyal"]
    ).astype(str)

    df["AutoPayment"] = df["PaymentMethod"].str.contains("automatic").fillna(False).astype(str)

    df["MonthToMonth"] = (df["Contract"]=="Month-to-month").astype(str)

    return df


df = load_data()

# -----------------------------
# MODEL
# -----------------------------
y = df["Churn"].map({"Yes":1,"No":0})

X = df.drop(columns=["customerID","Churn"])

numerical_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend"
]

categorical_cols = [c for c in X.columns if c not in numerical_cols]

num_pipe = Pipeline([
("imputer",SimpleImputer(strategy="median")),
("scaler",StandardScaler())
])

cat_pipe = Pipeline([
("imputer",SimpleImputer(strategy="most_frequent")),
("encoder",OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
("num",num_pipe,numerical_cols),
("cat",cat_pipe,categorical_cols)
])

model = Pipeline([
("prep",preprocessor),
("clf",LogisticRegression(max_iter=1000,class_weight="balanced"))
])

X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,stratify=y,random_state=42
)

model.fit(X_train,y_train)

# -----------------------------
# ROUTE
# -----------------------------
@app.route("/",methods=["GET","POST"])
def index():

    prediction=None

    if request.method=="POST":

        tenure=int(request.form["tenure"])
        monthly=float(request.form["monthly"])
        contract=request.form["contract"]
        payment=request.form["payment"]

        template=X.iloc[0].to_dict()

        template.update({

        "tenure":tenure,
        "MonthlyCharges":monthly,
        "TotalCharges":monthly*tenure,
        "AvgMonthlySpend":monthly,
        "Contract":contract,
        "PaymentMethod":payment

        })

        template["TenureGroup"]=pd.cut(
        [tenure],
        bins=[-1,12,24,48,100],
        labels=["New","1-2 yrs","2-4 yrs","Loyal"]
        )[0]

        template["AutoPayment"]=str("automatic" in payment.lower())

        template["MonthToMonth"]=str(contract=="Month-to-month")

        input_df=pd.DataFrame([template])

        prob=model.predict_proba(input_df)[0][1]

        prediction=round(prob*100,2)

    return render_template("index.html",prediction=prediction)


if __name__=="__main__":
    app.run(debug=True)