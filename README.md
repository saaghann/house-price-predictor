# House Price Predictor 🏠
  
A Machine Learning project that predicts California house prices using the California Housing dataset.

## Features 
- Exploratory Data Analysis (EDA)
- Missing value handling  
- Categorical data encoding
- Linear Regression  
- Random Forest Regression
- Model evaluation and comparison
- House price prediction for new inputs  
- Actual vs Predicted visualization

## Technologies Used
- Python
- Pandas
- NumPy 
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Dataset
California Housing Prices dataset containing approximately 20,640 records.

Target variable: `median_house_value`

## Project Structure
```text
house-price-predictor/
├── data/
│   └── housing.csv
├── models/
│   └── house_price_model.pkl
├── train_model.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Install dependencies:
   `python -m pip install -r requirements.txt`

2. Train the model:
   `python train_model.py`

3. Make a prediction:
   `python predict.py`

## Machine Learning Models
- Linear Regression
- Random Forest Regressor

## Learning Outcomes

Through this project, I learned:

- How to perform Exploratory Data Analysis (EDA) on a real-world dataset.
- How to identify and handle missing values.
- How to analyze relationships between housing features and house prices.
- How to preprocess numerical and categorical data.
- How to apply One-Hot Encoding to categorical variables.
- How to split datasets into training and testing sets.
- How to build and train Linear Regression and Random Forest models.
- How to evaluate machine learning models using MAE, RMSE, and R² Score.
- How to compare different regression algorithms.
- How to save and load trained machine learning pipelines using Joblib.
- How to make predictions using new user-provided data.
- How to visualize actual versus predicted values.


## Author
MCA Student | Aspiring AI & Machine Learning Engineer
