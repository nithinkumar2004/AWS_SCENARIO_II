import pandas as pd
import joblib
import boto3
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import logging

# --- Configuration ---
INPUT_FILE = "processed_data.csv" # Local file from etl.py
MODEL_FILE = "smv_predictor_v1.pkl"
S3_BUCKET = "smvec-data-bucket" # Bucket to save the model
S3_MODEL_KEY = f"models/{MODEL_FILE}" # Save in a 'models' folder in S3
# ---

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
cloudwatch = boto3.client('cloudwatch', region_name='eu-north-1')
s3 = boto3.client('s3')

def post_metric_to_cloudwatch(metric_name, value, unit='None'):
    """Posts a custom metric to CloudWatch."""
    try:
        cloudwatch.put_metric_data(
            Namespace='SMV/AIModel',
            MetricData=[
                {
                    'MetricName': metric_name,
                    'Value': value,
                    'Unit': unit
                },
            ]
        )
        logging.info(f"Successfully posted metric '{metric_name}' with value {value} to CloudWatch.")
    except Exception as e:
        logging.error(f"Failed to post metric to CloudWatch: {e}")

def main():
    logging.info("Starting model training...")
    
    # 1. Load data from local CSV
    try:
        df = pd.read_sql(INPUT_FILE)
    except Exception as e:
        logging.error(f"Failed to read {INPUT_FILE}. Did you run etl.py first? Error: {e}")
        return

    # Handle potential missing values (simple imputation)
    df['Quantity'].fillna(df['Quantity'].mean(), inplace=True)
    df['Price'].fillna(df['Price'].mean(), inplace=True)

    # 2. Feature Engineering & Model Training
    # Example: Predict 'Price' based on 'Quantity'
    # (Note: Predicting Price based on Price as in your example is not logical, 
    # so I'm predicting Price from Quantity)
    X = df[['Quantity']]
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 3. Evaluate Model
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    logging.info(f"Model training complete. Mean Squared Error (MSE): {mse}")

    # 4. Post metrics to CloudWatch
    post_metric_to_cloudwatch('Model_MSE', mse)
    post_metric_to_cloudwatch('Model_Feature_Count', len(X.columns), 'Count')

    # 5. Save model locally
    joblib.dump(model, MODEL_FILE)
    logging.info(f"Model saved locally as {MODEL_FILE}")
    
    # 6. Upload model to S3
    try:
        s3.upload_file(MODEL_FILE, S3_BUCKET, S3_MODEL_KEY)
        logging.info(f"Model successfully uploaded to s3://{S3_BUCKET}/{S3_MODEL_KEY}")
    except Exception as e:
        logging.error(f"Failed to upload model to S3: {e}")

if __name__ == "__main__":
    main()