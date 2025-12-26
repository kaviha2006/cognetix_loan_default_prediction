# Loan Default Prediction using Machine Learning

This project is a machine learning classification system designed to predict whether a customer will default on a loan based on their financial and demographic details. The model is built using **Decision Tree** and **Random Forest** algorithms and provides both **evaluation visualizations** and **real-time predictions through the terminal**.

---

## 📌 Project Objective

To develop an efficient classification model that predicts loan default risk using customer data such as income, age, credit score, loan amount, employment status, and other related financial and demographic factors.

---

## 📂 Dataset

- **Source:** Kaggle – Loan Default Dataset  
- **File used:** `Loan_default.csv`  
- **Target column:** `Default`  
  - `1` → Customer is likely to default  
  - `0` → Customer is not likely to default  

---

## 🛠️ Technologies Used

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Seaborn  

---

## ⚙️ Functionalities Implemented

- Dataset loading and preprocessing  
- Handling missing values  
- Encoding categorical variables  
- Feature scaling using `StandardScaler`  
- Train–test split  
- Model training using:
  - Decision Tree Classifier
  - Random Forest Classifier
- Model evaluation using:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
- Visualization:
  - Confusion Matrix
  - Feature Importance plot
- Real-time loan default prediction via terminal input
- Option to continue or exit prediction using **Y / N**

---

## ▶️ How to Run the Project

### Step 1: Clone the Repository
git clone <your-github-repo-link>

Step 2: Place the Dataset

Ensure Loan_default.csv is present in the same directory as the Python file.

Step 3: Install Required Libraries

pip install pandas numpy scikit-learn matplotlib seaborn

Step 4: Run the Program

python loan_prediction.py

---

## Sample Input Format (Terminal)
The program will display the feature order.

Enter all values in one line, separated by commas.

Example Input:

Copy code

35,50000,20000,24,700,1,0,1,2,1,0,1,5,0.25,1,0

---

## 📢 Sample Output

📢 FINAL RESULT:

✅ SAFE — NOT likely to default.

OR

📢 FINAL RESULT:

⚠️ HIGH RISK — May DEFAULT.

After prediction:

Do you want to continue? (Y/N):

---

## 🚀 Future Enhancements

Convert the project into a Web Application using Streamlit or Flask

Save trained models using Pickle or Joblib

Add advanced input validation and range checks

Deploy the model as a REST API

---

## 👩‍💻 Author

Kaviha R M

B.E Computer Science and Engineering

V.S.B College of Engineering Technical Campus
