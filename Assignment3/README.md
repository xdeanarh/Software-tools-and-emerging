# Predicting Airbnb Listing Prices with MLflow and AWS S3

## 1. Project overview and objectives

StayWise develops a machine learning workflow to estimate nightly Airbnb listing prices in New York City. The project retrieves data from AWS S3, compares regression models, tracks experiments with MLflow and registers the best-performing pipeline.

The objectives are to build a reproducible cloud-based data workflow, evaluate three regression models, select a model using validation performance and verify the registered model on independent test data. The intended use is preliminary pricing support, not automated pricing.

### Dataset

The [NYC Airbnb 2019 dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) contains 48,895 listings and 16 columns covering location, room type, host activity, reviews, minimum stay and availability. The target is nightly price in USD. After cleaning, 48,884 listings remain. The project copy is named `AB_NYC_2019_data.csv`.

## 2. Setup and execution

### AWS S3 and IAM configuration

Requirements: an AWS account, internet access and a [Google Colab](https://colab.research.google.com/) CPU runtime. The original bucket is private; reviewers can use their own bucket and credentials.

1. Download and extract the dataset linked above.
2. In the [S3 console](https://s3.console.aws.amazon.com/s3/), create a uniquely named bucket with Block Public Access enabled. Create an `airbnb` folder and upload the CSV as `AB_NYC_2019_data.csv`.
3. In the [IAM console](https://console.aws.amazon.com/iam/), select **Policies → Create policy → JSON** and enter the policy below, replacing `YOUR_BUCKET`. Name it `StayWiseAirbnbReadOnly`.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "s3:GetObject",
    "Resource": "arn:aws:s3:::YOUR_BUCKET/airbnb/AB_NYC_2019_data.csv"
  }]
}
```

4. Use an authorized role or temporary credentials where available. If a dedicated IAM user is required, select **Users → Create user**, attach the policy directly and create the user. Under **Security credentials → Create access key**, obtain programmatic credentials if permitted.
5. Store credentials securely; never commit access keys or tokens. AWS usage may incur charges. Remove unused credentials and resources after grading.

### Run in Google Colab (recommended)

1. Download `staywise_airbnb_price_prediction.ipynb` from GitHub and upload it using **File → Upload notebook** in Colab. Connect to a fresh CPU runtime.
2. Open **Secrets** (key icon), add `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, and enable notebook access. Add `AWS_SESSION_TOKEN` if using temporary credentials.
3. In Section 2, update `BUCKET_NAME` and `OBJECT_KEY` defaults to your own S3 location, or insert this configuration before the retrieval cell:

   ```python
   import os
   os.environ['AWS_S3_BUCKET'] = 'YOUR_BUCKET'
   os.environ['AWS_S3_KEY'] = 'airbnb/AB_NYC_2019_data.csv'
   ```

4. Run the dependency installation cell. Do not upgrade Colab's environment-provided IPython. If installation requires a restart, restart the session before continuing.
5. Select **Runtime → Run all**. Training can take considerable time because of grouped hyperparameter searches. Section 2 should retrieve 48,895 rows and 16 columns for the reference dataset.
6. Verify model comparison (Sections 9–10), registration (Section 11) and the final checkpoint `All workflow verification checks passed successfully.`
7. In Section 12, click the generated **Open StayWise MLflow Dashboard** link while the runtime is connected. Select **Model training → Runs** to view experiments, select completed runs to compare metrics, and open **Model registry** to inspect the registered model. The link is session-specific, not a public deployment.

### Local Jupyter (alternative; not independently tested)

Download and extract the repository. Configure an authorized AWS credential profile using the [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html). From the repository directory, run:

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` (Windows PowerShell) or `source .venv/bin/activate` (macOS/Linux), then run:

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Open the notebook in JupyterLab, configure the S3 location as above and run all cells. Use the local MLflow address generated in Section 12, not a Colab proxy link.

If S3 access fails, check credentials, object key and IAM permissions. If an earlier installation upgraded IPython in the reference Colab environment, restore `ipython==7.34.0`, restart and remove the temporary restoration cell. Do not skip failed cells.

## 3. Repository structure and workflow

```text
staywise-airbnb-price-prediction/
├── staywise_airbnb_price_prediction.ipynb
├── requirements.txt
├── .gitignore
├── README.md
└── screenshots/
    ├── mlflow_experiment_runs.png
    ├── mlflow_model_comparison.png
    ├── mlflow_cross_validation_comparison.png
    ├── mlflow_validation_comparison.png
    ├── mlflow_xgboost_test_metrics.png
    ├── mlflow_evaluation_artifacts.png
    └── mlflow_model_registry.png
```

Generated databases, model artifacts, raw data, credentials and virtual environments are excluded from GitHub. Each corrected notebook execution stores its outputs in `staywise_outputs/`.

```mermaid
flowchart TD
    A[AWS S3 dataset] --> B[EDA and cleaning]
    B --> C[Feature engineering]
    C --> D[Host-group data split]
    D --> E[Preprocessing and grouped cross-validation]
    E --> F[Linear Regression / Random Forest / XGBoost]
    F --> G[Validation model selection]
    G --> H[Independent test evaluation]
    H --> I[MLflow Model Registry]
    F --> J[MLflow experiment tracking]
    H --> J
```

The workflow removes non-positive prices, handles missing review information and engineers 13 features, including review recency, distance to Times Square and host activity. The final model uses 19 prepared predictors. Host-group splitting produces 34,160 training, 7,604 validation and 7,120 test records, with no host overlap. Five-fold grouped cross-validation and randomized searches (10 candidates per ensemble model) support model development. Validation MAE determines selection; test data is reserved for final evaluation. MLflow logs parameters, metrics, fitted pipelines and evaluation artifacts, and verifies the registered model against test predictions.

## 4. MLflow screenshots

The following screenshots document the original successful MLflow execution. The reported model performance was subsequently reproduced in a fresh Google Colab runtime.

### Experiment runs

The experiment lists the three completed models and an earlier unsuccessful Random Forest attempt.

![Experiment runs](screenshots/mlflow_experiment_runs.png)

### Model comparison

Parallel coordinates compare the three completed runs.

![Model comparison](screenshots/mlflow_model_comparison.png)

### Cross-validation metrics

Grouped cross-validation metrics for the three models.

![Cross-validation metrics](screenshots/mlflow_cross_validation_comparison.png)

### Validation metrics

Validation results used for model selection.

![Validation metrics](screenshots/mlflow_validation_comparison.png)

### XGBoost test metrics

Independent test metrics logged for the selected model.

![XGBoost test metrics](screenshots/mlflow_xgboost_test_metrics.png)

### Evaluation artifacts

Logged evaluation artifacts, including the validation R² comparison and test diagnostic files.

![Evaluation artifacts](screenshots/mlflow_evaluation_artifacts.png)

### Model Registry

Registered XGBoost model, version 1, with metadata.

![Model Registry](screenshots/mlflow_model_registry.png)

## 5. Key insights and observations

### Model comparison

| Model | CV MAE (USD) | Validation MAE (USD) | Validation RMSE (USD) | Validation R² |
|---|---:|---:|---:|---:|
| Linear Regression | 73.10 | 72.36 | 208.68 | 0.1256 |
| Random Forest | 66.49 | 67.46 | 205.63 | 0.1509 |
| **XGBoost** | **65.24** | **67.06** | **205.57** | **0.1515** |

XGBoost was selected using the lowest validation MAE, improving on the linear baseline by 7.33%. Its advantage over Random Forest was small and does not establish statistical significance.

### Independent test results

| Metric | XGBoost |
|---|---:|
| MAE (USD) | 65.21 |
| RMSE (USD) | 198.67 |
| R² | 0.1583 |
| Median absolute error (USD) | 30.99 |
| Test listings | 7,120 |

- Private rooms had lower absolute prediction errors than entire homes/apartments; Manhattan had the highest borough-level MAE. Differences in typical prices and group sizes should be considered.
- The large gap between MAE and RMSE indicates occasional substantial errors. The low R² shows that much of the price variation remains unexplained.
- The selected pipeline was registered as `StayWise_Airbnb_Price_Predictor`, version 1 in the reference execution, and reloaded to verify all test predictions. The reported performance was reproduced in a fresh Colab runtime; run identifiers and results may vary in other environments.
- The model is limited to historical NYC listing data; amenities, seasonality and booking demand are not captured. Full-dataset exploratory analysis preceded splitting, although test data was not used for fitting, tuning or model selection. The model is suitable for preliminary estimates, not autonomous pricing decisions.

**References:** [Dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) · [AWS S3](https://docs.aws.amazon.com/s3/) · [MLflow](https://mlflow.org/docs/latest/) · [scikit-learn](https://scikit-learn.org/stable/) · [XGBoost](https://xgboost.readthedocs.io/)
