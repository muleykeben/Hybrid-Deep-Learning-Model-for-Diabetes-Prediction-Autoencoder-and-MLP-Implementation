# Hybrid-Deep-Learning-Model-for-Diabetes-Prediction-Autoencoder-and-MLP-Implementation
This study was developed as part of the IST493 Seminar Course in the Department of Statistics at Hacettepe University, with the aim of predicting the diabetes status of individuals based on their health data. In the project, the SMOTE method was applied to address data imbalance, followed by a hybrid deep learning architecture comprising an Autoencoder for dimensionality reduction and a Multi-Layer Perceptron (MLP) for classification.

# 📝 1. Data Preprocessing

The dataset includes 21 independent variables such as age, BMI, physical and mental health status, smoking/alcohol use, blood pressure, and cholesterol, as well as the target variable named Diabetes\_binary (0: Healthy, 1: Diabetic Patient).

## 1.1 Library Loading and Data Import

The essential Python libraries (NumPy, Pandas, TensorFlow, scikit-learn, and imblearn) required for the analysis have been loaded.

<img width="828" height="704" alt="image" src="https://github.com/user-attachments/assets/b241d643-4c7d-4287-8358-1dfa8b377d25" />


<img width="314" height="100" alt="image" src="https://github.com/user-attachments/assets/2b42bb13-4840-469c-9b69-996f81bd1875" />


<img width="640" height="316" alt="image" src="https://github.com/user-attachments/assets/b0dac9b8-3733-41ab-aa73-502867a13ce3" />


<img width="881" height="169" alt="image" src="https://github.com/user-attachments/assets/d94e82a5-35aa-4d98-a255-8cb72cc32440" />


A heatmap was plotted to check for relationships between variables, and no significant correlation was found between any two variables. 


<img width="945" height="724" alt="image" src="https://github.com/user-attachments/assets/9a7f4e2d-4759-4717-b1c9-cbcc63eeff1e" />


## 1.2 Target Variable Analysis and Balancing

A significant imbalance was detected in the distribution of the target variable (Diabetes\_binary) (0: 218334, 1: 35346). To improve the classification model's ability to accurately predict diabetic individuals, the SMOTE method was used to balance the dataset.


<img width="620" height="188" alt="image" src="https://github.com/user-attachments/assets/2d23a9b0-9eef-4098-afbc-5d40681146bf" />


<img width="945" height="148" alt="image" src="https://github.com/user-attachments/assets/f87177d8-a7a0-4c2f-8def-884d63a631e8" />


# 🧠 2. Model Training

A hybrid deep learning architecture consisting of an Autoencoder and MLP was implemented to perform diabetes prediction.

## 2.1 Feature Extraction with Autoencoder

The Autoencoder was used to reduce the dimensionality of the input data, extracting a more compact and meaningful summary representation with an $encoding\_dim = 10$.


<img width="863" height="563" alt="image" src="https://github.com/user-attachments/assets/7e93891a-14b5-4a6a-b0fb-01048a81b8c5" />


## 2.2 Classification with MLP Model

The 10-dimensional summary representation obtained from the Autoencoder was fed as input to the MLP model. The model used two hidden layers with 64 and 32 neurons, and the softmax activation function was used in the output layer for binary classification.


<img width="817" height="447" alt="image" src="https://github.com/user-attachments/assets/536e4ca7-2359-4fa4-8709-a605519218bd" />


# ✅ 3. Model Evaluation

The model's success was evaluated using key metrics such as overall accuracy and class-specific Precision, Recall, and F1-score.

## 3.1 Performance Metrics

The overall accuracy of the model on the test data was achieved as 74.06%.


<img width="817" height="447" alt="image" src="https://github.com/user-attachments/assets/d8a8b518-798a-42a5-81c7-75a0f32b96ca" />


### Output Summary:


<img width="813" height="382" alt="image" src="https://github.com/user-attachments/assets/a66bcdc0-f760-46ba-925b-f22bae26a1e5" />


<img width="289" height="58" alt="image" src="https://github.com/user-attachments/assets/109b5785-5ce4-4645-b8fd-b6471f729294" />


<img width="696" height="225" alt="image" src="https://github.com/user-attachments/assets/d72411c7-fc0e-4218-9da8-5e36a876c312" />


### Recall Interpretation:

The rate of correctly predicting diabetic individuals (Recall value) was quite high at 79%. This indicates that the model is particularly effective at recognizing the positive class (diabetes).

## 3.2 Confusion Matrix

The confusion matrix showed in detail which classes the model classified correctly and incorrectly.

<img width="790" height="276" alt="image" src="https://github.com/user-attachments/assets/3d976266-6323-4b92-981d-f5c18d11ccc8" />


<img width="691" height="465" alt="image" src="https://github.com/user-attachments/assets/81a54497-90dc-4f24-8083-63b9840338c7" />


### Matrix Interpretation:

The model correctly classified a large proportion of diabetic individuals (79%) and 69% of healthy individuals.

## 3.3 ROC Curve and AUC Score

The ROC Curve was plotted and the Area Under the Curve (AUC) was calculated to better evaluate the model's ability to distinguish between classes.


<img width="860" height="274" alt="image" src="https://github.com/user-attachments/assets/6d15b4aa-30c8-4f93-ac34-27d0025dd8fc" />


<img width="814" height="365" alt="image" src="https://github.com/user-attachments/assets/15d30b68-6bfd-4c00-8df0-5a2fda2a3461" />


<img width="706" height="521" alt="image" src="https://github.com/user-attachments/assets/b473097d-6562-45b8-875b-e7f86fefb975" />


<img width="600" height="467" alt="image" src="https://github.com/user-attachments/assets/d245b65c-1ffc-4b76-a0a8-9447ff96c5c9" />


### AUC Interpretation:

The obtained AUC value of 0.81 indicates that the model has a very good ability to distinguish the positive class (diabetic patients) compared to a random classifier.

# 🚀 Conclusion and Commentary

The implemented SMOTE + Autoencoder + MLP hybrid architecture demonstrated reliable and stable performance for diabetes prediction. The model's 74% accuracy rate and especially the high Recall value of 79% suggest that this method offers clinically viable potential for accurately identifying individuals at risk of diabetes.

# 🔗 References

Main sources and library documentation used:
TensorFlow/Keras Official Documentation
imbalanced-learn (SMOTE) Documentation
Hacettepe University Deep Learning Resources

# 🎓 Project Credits

Prepared by: Müleyke Önal
Course Instructor: Prof. Dr. Serpil Aktaş Altunay
Institution: Hacettepe University, Department of Statistics
