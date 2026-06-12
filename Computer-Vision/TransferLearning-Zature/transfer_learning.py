"""
zatürre sınıflandırması için transfer learning uygulaması
zatürre: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

transfer learning, önceden eğitilmiş bir modelin, yeni bir görev için yeniden eğitilmesi sürecidir. Bu yöntem, özellikle sınırlı veri setlerine sahip durumlarda, modelin daha hızlı ve daha etkili bir şekilde öğrenmesini sağlar. Bu örnekte, önceden eğitilmiş bir konvolüsyonel sinir ağı

transfer learning model: densenet121
"""

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

