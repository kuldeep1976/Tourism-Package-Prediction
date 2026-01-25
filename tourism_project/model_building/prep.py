# for data manipulation
import pandas as pd
import sklearn
# for creating a folder
import os
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split
# for converting text data in to numerical representation
from sklearn.preprocessing import LabelEncoder
# for hugging face space authentication to upload files
from huggingface_hub import login, HfApi, delete_file
from datetime import datetime

repo_id = "kuldeeptaiml/Tourism-Prediction-Analytics"
repo_type = "dataset"

# Define constants for the dataset and output paths
api = HfApi(token=os.getenv("HF_TOKEN"))
DATASET_PATH = "hf://datasets/kuldeeptaiml/Tourism-Prediction-Analytics/tourism.csv"

df = pd.read_csv(DATASET_PATH)
print("Dataset loaded successfully.")

# Drop unique identifier column (not useful for modeling)
df.drop(columns=['CustomerID'], inplace=True)


# Encode categorical columns
label_encoder = LabelEncoder()
categorical_cols = ['TypeofContact', 'Occupation', 'Gender', 'MaritalStatus', 'ProductPitched', 'CityTier', 'Passport', 'OwnCar','Designation']
for col in categorical_cols:
    df[col] = label_encoder.fit_transform(df[col])

# Define target variable
target_col = 'ProdTaken'

# Split into X (features) and y (target)
X = df.drop(columns=[target_col])
y = df[target_col]

# Perform train-test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save files to the specific data folder
os.makedirs("tourism_project/data", exist_ok=True)
Xtrain.to_csv("tourism_project/data/Xtrain.csv",index=False)
Xtest.to_csv("tourism_project/data/Xtest.csv",index=False)
ytrain.to_csv("tourism_project/data/ytrain.csv",index=False)
ytest.to_csv("tourism_project/data/ytest.csv",index=False)

# List of files to upload
files_to_upload = [
    "tourism_project/data/Xtrain.csv",
    "tourism_project/data/Xtest.csv",
    "tourism_project/data/ytrain.csv",
    "tourism_project/data/ytest.csv",
]

# Generate a unique timestamp for the commit message
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

# Upload each file individually to Hugging Face
for file_path_local in files_to_upload:
    path_in_repo = os.path.basename(file_path_local)
    try:
        # Check if the file exists on the repo and delete it
        api.delete_file(
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=f"Deleting {path_in_repo} before re-upload - {timestamp}"
        )
        print(f"Deleted existing {path_in_repo} from Hugging Face.")
    except Exception as e:
        # File might not exist, or permissions issue, or other error
        print(f"Could not delete {path_in_repo} from Hugging Face (might not exist or other error): {e}")

    api.upload_file(
        path_or_fileobj=file_path_local,
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"Upload {path_in_repo} - {timestamp}" # Unique commit message
    )
    print(f"Uploaded {path_in_repo} to Hugging Face.")
