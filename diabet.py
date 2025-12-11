# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 18:34:30 2025

@author: onalt
"""

# =============================================================================
# VERİ ÖN İŞLEME 
# =============================================================================

import numpy as np 
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.utils import to_categorical
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_curve, auc

# 1. VERİYİ YÜKLE
data = pd.read_excel(r"C:\Users\onalt\OneDrive\Masaüstü\okul\
                     Bahar Dönemi\Seminer\databinary.xlsx")
print(data["Diabetes_binary"].value_counts())

#değişkenlerin dağılım grafikleri
for col in data:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=data, x=col, kde=True, bins=30, color='skyblue')
    plt.title(f"{col} - Dagılım Grafigi")
    plt.xlabel(col)
    plt.ylabel("Frekans")
    plt.tight_layout()
    plt.show()
    
#korelasyon ve ısı haritası
corr_matrix = data.corr() 
plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Degiskenler Arası Korelasyon Isı Haritası")
plt.tight_layout()
plt.show()

# 2. GİRİŞ ve ÇIKIŞ AYIRMA
X = data.drop(columns=["Diabetes_binary"]).values
y = data["Diabetes_binary"].values

# 3. ÖLÇEKLEME
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 4. SMOTE ile VERİ DENGELEME
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X_scaled, y)
y_resampled_cat = to_categorical(y_resampled, num_classes=2)

# 5. EĞİTİM-TEST AYRIMI
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled_cat, test_size=0.2, random_state=42)

# =============================================================================
# AUTOENCODER
# =============================================================================

input_dim = X_train.shape[1]
encoding_dim = 10

input_layer = Input(shape=(input_dim,))
encoded = Dense(encoding_dim, activation='relu')(input_layer)
decoded = Dense(input_dim, activation='sigmoid')(encoded)

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(X_train, X_train, epochs=10, batch_size=32, 
                shuffle=True, validation_data=(X_test, X_test))

# Kodlayıcı model
encoder = Model(input_layer, encoded)
X_train_encoded = encoder.predict(X_train)
X_test_encoded = encoder.predict(X_test)

# =============================================================================
# MLP MODELİ
# =============================================================================

mlp_input = Input(shape=(encoding_dim,))
x = Dense(64, activation='relu')(mlp_input)
x = Dense(32, activation='relu')(x)
output = Dense(2, activation='softmax')(x)

mlp_model = Model(mlp_input, output)
mlp_model.compile(optimizer='adam', loss='categorical_crossentropy',
                  metrics=['accuracy'])

# Eğitim
history = mlp_model.fit(X_train_encoded, y_train,
                        epochs=10, batch_size=32,
                        validation_data=(X_test_encoded, y_test),
                        verbose=1)

# =============================================================================
# DEĞERLENDİRME
# =============================================================================

# Doğruluk
loss, accuracy = mlp_model.evaluate(X_test_encoded, y_test)
print("Test Doğruluğu: %.2f%%" % (accuracy * 100))

# Tahmin ve Matris
y_pred_probs = mlp_model.predict(X_test_encoded)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Sınıflandırma raporu
print(classification_report(y_true, y_pred, 
                            target_names=["Sağlıklı (0)", "Diyabet (1)"])) 

# Karışıklık matrisi
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["0", "1"], yticklabels=["0", "1"])
plt.xlabel("Tahmin Edilen Sınıf")
plt.ylabel("Gerçek Sınıf")
plt.title("Karışıklık Matrisi - SMOTE + Autoencoder + MLP")
plt.tight_layout()
plt.show()


# Doğruluk eğrisi
plt.figure(figsize=(10, 4))
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.title('Model Doğruluk Eğrisi')
plt.legend()
plt.grid(True)
plt.show()


# Diyabet (1) sınıfına ait olasılıkları al
y_pred_probs = mlp_model.predict(X_test_encoded)
y_true = np.argmax(y_test, axis=1)
y_scores = y_pred_probs[:, 1]  # Pozitif sınıfın olasılıkları

# ROC hesapla
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# ROC eğrisi çiz
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label='ROC eğrisi (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Eğrisi - SMOTE + Autoencoder + MLP')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
