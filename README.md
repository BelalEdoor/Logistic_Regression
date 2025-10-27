# Logistic Regression on Iris Dataset 🌸

## 📘 Overview
This project modifies a simple **Linear Regression** script to perform **Logistic Regression** using **Gradient Descent**.  
The model is trained on the **Iris dataset** to classify **two of the three flower classes**:  
**Iris Setosa** and **Iris Versicolor**.

---

## 🎯 Objective
- Convert a linear regression implementation into a logistic regression model.
- Use the logistic regression model to classify two Iris flower species.
- Visualize the decision boundary on a 2D feature space.

---

## 🧠 Theoretical Background
- **Linear Regression** predicts continuous values using a linear equation.
- **Logistic Regression** predicts probabilities between 0 and 1 using the **sigmoid function**:

  \[
  \sigma(z) = \frac{1}{1 + e^{-z}}
  \]

  The predicted probability is then thresholded at 0.5 to determine the final class (0 or 1).

- The model minimizes **binary cross-entropy loss** using **gradient descent**:
  \[
  L = -\frac{1}{m}\sum [y\log(\hat{y}) + (1-y)\log(1-\hat{y})]
  \]

---

## ⚙️ Implementation Details
- **Language:** Python  
- **Libraries Used:**  
  - `numpy` for numerical operations  
  - `matplotlib` for visualization  
  - `scikit-learn` for dataset loading and preprocessing  

- **Training Setup:**
  - Learning rate: `0.1`
  - Epochs: `1000`
  - Dataset: First 100 samples of Iris dataset (Setosa & Versicolor)
  - Features used: Sepal length and Sepal width

---

## 🚀 How to Run

1. Clone or download the repository.
2. Ensure you have the required libraries:
   ```bash
   pip install numpy matplotlib scikit-learn
