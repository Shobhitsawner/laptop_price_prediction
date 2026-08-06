# 💻 Laptop Price Predictor

A Machine Learning web application that predicts laptop prices based on laptop specifications.

Built with **Python, Pandas, NumPy, Scikit-learn, and Streamlit**, this project demonstrates a complete ML workflow from data preprocessing and model training to an interactive prediction interface.

## 🚀 Features

- Predict laptop prices from hardware specifications
- Interactive Streamlit web interface
- Data preprocessing and feature engineering
- Scikit-learn machine learning pipeline
- Saved trained model for prediction
- Separate training and application scripts
- Jupyter Notebook for experimentation and analysis

## 🛠️ Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Streamlit**
- **Jupyter Notebook**
- **Pickle**

## 📁 Project Structure

```text
laptop_price_predictor/
│
├── app.py                         # Streamlit application
├── preprocessing.py               # Data preprocessing logic
├── train.py                       # Model training script
├── test_pipeline.py               # Pipeline testing
├── laptop-price-predictor.ipynb   # ML experimentation and analysis
├── laptop_data.csv                # Dataset
├── pipe.pkl                       # Trained ML pipeline
├── df.pkl                         # Saved dataframe/reference data
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── .gitignore                     # Git ignored files
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/laptop-price-predictor.git
cd laptop-price-predictor
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv myenv
myenv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv myenv
source myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## 🧠 Machine Learning Workflow

```text
Laptop Dataset
      ↓
Data Cleaning
      ↓
Feature Engineering
      ↓
Data Preprocessing
      ↓
Model Training
      ↓
Pipeline Serialization
      ↓
Streamlit Application
      ↓
Laptop Price Prediction
```

The trained machine learning pipeline is stored in `pipe.pkl` and loaded by the Streamlit application.

## 📊 Dataset

The project uses a laptop specifications dataset containing hardware and other relevant laptop attributes.

The dataset is used for preprocessing and model training.

## 🔄 Retrain the Model

If you modify the dataset or training code, retrain the model with:

```bash
python train.py
```

This regenerates the model artifacts used by the application.

## 🧪 Test the Pipeline

Run the pipeline test with:

```bash
python test_pipeline.py
```

## 📦 Dependencies

All required Python packages are listed in:

```text
requirements.txt
```

Install them with:

```bash
pip install -r requirements.txt
```

## 🔐 Git & Project Hygiene

The repository ignores files that should not be committed, including:

- Virtual environments
- Python cache files
- `.env` files
- IDE configuration
- OS-generated files
- Jupyter checkpoints

The dataset and trained model artifacts are intentionally kept because they are required by the current project workflow.

## 🎯 Future Improvements

- Improve prediction accuracy with additional algorithms and hyperparameter tuning
- Add model evaluation metrics
- Use a larger and more recent laptop-price dataset
- Add laptop recommendation functionality
- Add price comparison features
- Deploy the Streamlit application publicly
- Add model versioning

## 👨‍💻 Author

**Shobhit**

A machine learning project built to practice data preprocessing, feature engineering, model training, pipeline creation, and Streamlit application development.

---

⭐ If you found this project useful, consider giving the repository a star!
