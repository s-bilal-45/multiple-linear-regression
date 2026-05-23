import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import joblib
import os
import tempfile


@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("data.csv")


def main():
    st.set_page_config(page_title="Multiple Linear Regression", layout="wide")
    st.title("Multiple Linear Regression Explorer")

    st.sidebar.markdown("## Data & Settings")
    uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"]) 
    df = load_data(uploaded)

    st.sidebar.markdown("## Model")
    uploaded_model = st.sidebar.file_uploader("Upload saved model (joblib/pkl)", type=["joblib", "pkl"]) 
    use_local = False
    if os.path.exists("mlr_model.joblib"):
        use_local = st.sidebar.checkbox("Use local saved model (mlr_model.joblib)", value=False)

    st.markdown("### Dataset sample")
    st.dataframe(df.head())

    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        st.error("Need at least two numeric columns (features + target).")
        return

    cols = list(numeric.columns)
    target = st.sidebar.selectbox("Target column", cols, index=len(cols)-1)
    features = st.sidebar.multiselect("Feature columns", [c for c in cols if c != target], default=[c for c in cols if c != target])

    test_size = st.sidebar.slider("Test set fraction", 0.05, 0.5, 0.2, 0.05)
    random_state = st.sidebar.number_input("Random seed", value=42, step=1)

    X = numeric[features]
    y = numeric[target]

    model = None
    if uploaded_model is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".joblib") as tmp:
            tmp.write(uploaded_model.read())
            tmp_path = tmp.name
        model = joblib.load(tmp_path)
        st.sidebar.success("Loaded model from upload.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state))
        y_pred = model.predict(X_test)
    elif use_local:
        model = joblib.load("mlr_model.joblib")
        st.sidebar.success("Loaded local model: mlr_model.joblib")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state))
        y_pred = model.predict(X_test)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state))
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # Option to save trained model
    if not (uploaded_model is not None or use_local):
        if st.sidebar.button("Save trained model to mlr_model.joblib"):
            joblib.dump(model, "mlr_model.joblib")
            st.sidebar.success("Saved model to mlr_model.joblib")

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("R² (test)", f"{r2:.4f}")
        st.metric("MSE (test)", f"{mse:.4f}")

    with col2:
        coeffs = pd.DataFrame({"feature": features, "coefficient": model.coef_})
        st.markdown("**Model coefficients**")
        st.dataframe(coeffs)

    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.7)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

    st.markdown("---")
    st.header("Make a prediction")
    input_vals = {}
    cols_inputs = st.columns(len(features))
    for i, feat in enumerate(features):
        col = cols_inputs[i]
        min_v = float(X[feat].min())
        max_v = float(X[feat].max())
        mean_v = float(X[feat].mean())
        input_vals[feat] = col.number_input(feat, value=mean_v, min_value=min_v, max_value=max_v)

    if st.button("Predict"):
        row = np.array([input_vals[f] for f in features]).reshape(1, -1)
        pred = model.predict(row)[0]
        st.success(f"Predicted {target}: {pred:.4f}")

    st.markdown("---")
    st.header("Download prepared test results")
    out = X_test.copy()
    out["actual"] = y_test.values
    out["predicted"] = y_pred
    csv = out.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", data=csv, file_name="mlr_test_results.csv", mime="text/csv")


if __name__ == "__main__":
    main()
