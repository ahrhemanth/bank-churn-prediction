#  Bank Customer Churn Prediction

This project predicts whether a bank customer is likely to **churn (exit)** using a **Multilayer Perceptron (MLP)** neural network built with TensorFlow/Keras.

##  Dataset
- Synthetic dataset of **100 customers** (`bank_churn_100.csv`)  
- Features:
  - `CustomerId`: Unique customer identifier
  - `Age`: Customer age (18–70)
  - `Balance`: Bank balance
  - `NumOfProducts`: Number of bank products (1–3)
  - `IsActiveMember`: Whether the customer is active (0/1)
  - `EstimatedSalary`: Annual salary
  - `Exited`: Target (1 = churned, 0 = stayed)

##  Installation
Clone the repository:
```bash
git clone https://github.com/<your-username>/bank-churn-prediction.git
cd bank-churn-prediction

pip install -r requirements.txt