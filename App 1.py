import streamlit as st
import pandas as pd
import pickle
import numpy as np

# -------------------------------
# 1. Load the trained model
# -------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return model


# -------------------------------
# 2. Predict function
# -------------------------------
def predict_df(pipe, df):
    # Drop the target column if present
    if 'Class' in df.columns:
        df = df.drop(columns=['Class'])

    # Optional: Drop any unnamed columns (like index)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Make predictions
    preds = pipe.predict(df)
    df['Predicted'] = preds

    # Add readable labels (for binary classification)
    df['Fraud_Label'] = np.where(df['Predicted'] == 1, 'Fraud', 'Not Fraud')

    return df


# -------------------------------
# 3. Streamlit App UI
# -------------------------------
def main():
    st.title("💳 Credit Card Fraud Detection App")
    st.write("Upload a CSV file to predict fraudulent transactions.")

    # Upload CSV file
    upload_pred_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if upload_pred_file is not None:
        # Read the uploaded file
        try:
            pred_df = pd.read_csv(upload_pred_file)
            st.subheader("Preview of Uploaded Data:")
            st.dataframe(pred_df.head())

            # Load trained model
            model = load_model()

            # Drop unwanted columns and predict
            if 'Class' in pred_df.columns:
                pred_df = pred_df.drop(columns=['Class'])

            # Predict using the model
            out = predict_df(model, pred_df)

            # Display results
            st.subheader("✅ Prediction Results:")
            st.dataframe(out)

            # Option to download results
            csv = out.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Predictions as CSV",
                data=csv,
                file_name="predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Error while processing file: {e}")


# -------------------------------
# 4. Run the app
# -------------------------------
if __name__ == "__main__":
    main()


