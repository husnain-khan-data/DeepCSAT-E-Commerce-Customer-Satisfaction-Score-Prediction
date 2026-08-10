# DeepCSAT — E-Commerce Customer Satisfaction Score Prediction

An end-to-end Deep Learning project that uses an Artificial Neural Network (ANN) to predict Customer Satisfaction (CSAT) scores from e-commerce customer-service interaction data.

## 📌 Project Overview

Customer Satisfaction (CSAT) is an important indicator of customer experience in e-commerce.

Traditionally, businesses collect CSAT scores after a customer-service interaction through surveys. This approach is reactive because the business learns about dissatisfaction only after the interaction has already taken place.

DeepCSAT aims to make customer-service management more proactive by predicting the likely CSAT category from customer-service interaction data.

The project uses an Artificial Neural Network (ANN) to learn patterns from historical customer-service interactions and predict the satisfaction category of a new interaction.

### Complete Workflow

Business Problem → Data Understanding → Data Cleaning → EDA → Feature Engineering → Preprocessing → Train/Validation/Test Split → Class Imbalance Handling → ANN → Training → Evaluation → Error Analysis → Business Insights → Model Saving → Local Deployment

---

## 🎯 Business Problem

E-commerce companies handle a large number of customer-service interactions every day.

Customer satisfaction can depend on several factors, including:

- Customer-service channel
- Issue category
- Issue sub-category
- Product category
- Item price
- Handling time
- Customer information
- Order information
- Customer remarks
- Date and time information
- Agent-related information

The objective of this project is to use these features to predict the customer's CSAT Score.

A predictive CSAT system can help businesses:

- Identify potentially dissatisfied customers
- Prioritize customer-service interactions
- Support proactive service recovery
- Identify operational bottlenecks
- Understand customer-service patterns
- Improve customer experience
- Support data-driven decision making

---

## 🎯 Project Objectives

The main objectives of this project are:

- Understand the e-commerce customer-service dataset
- Perform data cleaning and validation
- Conduct exploratory data analysis
- Engineer useful predictive features
- Preprocess numerical and categorical variables
- Prevent data leakage
- Create training, validation and test datasets
- Handle class imbalance
- Build an Artificial Neural Network
- Train and optimize the ANN
- Evaluate the model using multiple metrics
- Perform error analysis
- Identify important predictive features
- Generate business insights
- Save the trained model and preprocessing artifacts
- Prepare the model for local inference

---

## 📊 Dataset

The project uses an E-Commerce Customer Support dataset containing customer-service interaction information.

The dataset contains information related to:

- Customer interactions
- Communication channels
- Issue categories
- Issue sub-categories
- Customer remarks
- Orders
- Products
- Item prices
- Handling time
- Date and time information
- Customer information
- Support agents
- Agent tenure
- Agent shifts
- CSAT scores

### Target Variable

CSAT Score

The CSAT Score represents the customer's satisfaction rating after the customer-service interaction.

For this project, CSAT prediction is treated as a multi-class classification problem.

---

## 🛠️ Technologies Used

### Programming
- Python

### Data Analysis
- Pandas
- NumPy

### Visualization
- Matplotlib
- Seaborn

### Machine Learning
- Scikit-learn

### Deep Learning
- TensorFlow
- Keras

### Deployment
- Streamlit

### Development Environment
- Jupyter Notebook
- Google Colab
- VS Code

---

## 🧠 Deep Learning Model

The core model used in this project is an Artificial Neural Network (ANN).

### Architecture

Input Layer  
↓  
Dense Layer — 128 Neurons  
↓  
Batch Normalization  
↓  
Dropout  
↓  
Dense Layer — 64 Neurons  
↓  
Batch Normalization  
↓  
Dropout  
↓  
Dense Layer — 32 Neurons  
↓  
Dropout  
↓  
Output Layer

### Activation Functions

Hidden layers use ReLU activation.

The output layer uses Softmax activation.

Softmax provides probabilities across the different CSAT classes.

---

## ⚙️ Data Preprocessing

The raw dataset is not directly suitable for neural-network training.

The preprocessing workflow includes:

### Data Cleaning

- Missing-value analysis
- Missing-value handling
- Duplicate detection
- Data-type correction
- Removal of unnecessary identifiers
- Timestamp processing

### Numerical Features

Numerical features are processed using:

- Imputation
- Standardization

### Categorical Features

Categorical features are processed using:

- Imputation
- One-Hot Encoding

### Data Leakage Prevention

The preprocessing pipeline is fitted only on the training data and then applied to validation and test data.

This prevents information from the test set from influencing the training process.

---

## 🔧 Feature Engineering

Feature engineering was performed to convert raw customer-service information into useful predictive signals.

### Date & Time Features

Useful features were extracted from timestamps, such as:

- Hour
- Day of week
- Month
- Weekend indicator

### Duration Features

Where applicable, timing information was converted into duration-based features such as:

- Response time
- Order-to-issue duration
- Response-to-survey duration

### Customer Remarks Features

Customer remarks were converted into numerical features such as:

- Character count
- Word count
- Exclamation count
- Question count
- Uppercase ratio

---

## ⚖️ Class Imbalance

Customer satisfaction datasets may contain unequal numbers of examples across different CSAT categories.

If class imbalance is ignored, a model may become biased toward the majority class.

To address this, class weights are calculated from the training data and incorporated during ANN training.

This gives more importance to underrepresented classes during optimization.

---

## 🚀 Model Training

The ANN is trained using the Adam Optimizer.

Training also uses several techniques to improve generalization.

### Dropout

Helps reduce overfitting by randomly disabling a proportion of neurons during training.

### L2 Regularization

Helps discourage excessively large model weights.

### Batch Normalization

Helps stabilize the training process.

### Early Stopping

Stops training when validation performance stops improving.

### ReduceLROnPlateau

Reduces the learning rate when validation performance reaches a plateau.

### Model Checkpointing

Saves the best-performing model during training.

---

## 📈 Model Evaluation

The final model is evaluated using an unseen test dataset.

Multiple metrics are used to understand model performance:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC where applicable

Using multiple metrics provides a more complete understanding of model performance, especially when class distributions are not perfectly balanced.

---

## 🔲 Confusion Matrix

A confusion matrix is used to understand class-level performance.

It helps identify:

- Correct predictions
- Incorrect predictions
- Frequently confused CSAT classes
- Classes where the model needs improvement

This provides more detailed information than overall accuracy alone.

---

## 🔍 Error Analysis

Error analysis is performed to understand the model's incorrect predictions.

The analysis considers:

- Actual CSAT
- Predicted CSAT
- Prediction confidence
- Frequently occurring prediction errors

The goal is to identify systematic patterns in model failures and determine what should be improved next.

---

## 📊 Feature Importance

Because neural networks do not provide traditional tree-based feature importance, permutation-based feature importance is used.

The method measures how model performance changes when individual transformed features are shuffled.

A larger performance decrease indicates greater model reliance on that feature.

Feature importance indicates model reliance and should not automatically be interpreted as causation.

---

## 💼 Business Insights

The model can support several customer-service use cases.

### Proactive Customer Service

Identify interactions that are likely to result in low customer satisfaction.

### Service Recovery

Prioritize potentially dissatisfied customers for additional support or escalation.

### Operational Analysis

Identify channels, issue categories, product categories or other operational segments associated with lower satisfaction.

### Customer Experience Improvement

Use predicted CSAT patterns to identify areas where customer-service processes may need improvement.

---

## 💾 Model Artifacts

The trained model and preprocessing components are saved for future inference.

```text
deepcsat_artifacts/
│
├── deepcsat_final_model.keras
├── best_deepcsat.keras
├── preprocessor.joblib
├── metadata.json
└── metrics.json
