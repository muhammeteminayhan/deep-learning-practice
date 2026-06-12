"""
RNN ile Duygu Dedektifi(Sentiment Analysis)
Problem Tanimi: Bir yorumun olumlu mu yoksa olumsuz mu olduğunu belirlemek için 
    bir RNN modeli eğitmek.(classification problem)
    -IMDB Movie Reviews Dataset kullanılarak.
    -- this movie is awesome! -> Positive
    -- it was a waste of time. -> Negative

RNN: Tekrar eden Sinir Ağı (Recurrent Neural Network); sıralı verilerle 
    çalışmak için tasarlanmış bir yapay sinir ağı türüdür.
    Girdi: film -> çok -> kotuydu
    Bellek: önceki kelimelerden öğrenilen bilgiler
    Çıktı: anlam anlam olumsuz

Veri Seti: IMDB Movie Reviews Dataset
    - 50,000 film yorumu içerir.
    - 0 negative, 1 positive olarak etiketlenmiştir.
    - great = 65


Plan/Program:


Gerekli Kurulumlar:


import Libraries


"""

# import Libraries
import numpy as np
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences


# stopwords lists belirle
nltk.download('stopwords') # nltk içinden stopwords indir
stop_words = set(stopwords.words('english')) # küçük ve anlamsız kelimeler ayıklanacak

# model parametreleri
max_features = 10000  # en çok kullanılan kelime sayısı
maxlen = 500  # her yorumun maksimum uzunluğu

# load dataset
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)  

# ornek veri inceleme
original_word_index = imdb.get_word_index()

# sayi ile kelime donusum sozlugu hazirlama
inv_word_index = {v + 3: k for k, v in original_word_index.items()}
inv_word_index[0] = '<PAD>' # 0 bosluk padding icin
inv_word_index[1] = '<START>' # 1 baslangic tokeni icin 
inv_word_index[2] = '<UNK>' # 2 bilinmeyen kelime icin
# inv_word_index[3] -> great: 65

# sayi dizisini kelime dizisine donusturme fonksiyonu
def decode_review(encoded_review):
    return ' '.join([inv_word_index.get(i, '?') for i in encoded_review])

movie_index = 0
# ilk egitim verisini yazdıralım
print("ilk yorum: (sayı dizisi)")
print(X_train[movie_index])
print("ilk yorum: (kelime dizisi)")
print(decode_review(X_train[movie_index]))

print(f"Label: {'Positive' if y_train[movie_index] == 1 else 'Negative'}")


print("X_train örnek uzunluk:", len(X_train[0]))
print("İlk 20 token:", X_train[0][:20])


print("Etiket:", y_train[0])

print(decode_review(X_train[0][:30]))

# gerekli sözlüklerin oluşturulması: word to index ve index to word
word_index = imdb.get_word_index()
index_to_word = {index + 3: word for word, index in word_index.items()}
index_to_word[0] = '<PAD>'
index_to_word[1] = '<START>'
index_to_word[2] = '<UNK>'
word_to_index = {word: index for index, word in index_to_word.items()}

# data preprocessing
def preprocess_review(encoded_review):
    # sayiları kelimelere dönüştür
    words = [index_to_word.get(i, "") for i in encoded_review if i >= 3]
    # sadece harflerden oluşan ve stopwords olmayan kelimeleri al
    cleaned = [
        word.lower() for word in words if word.isalpha() and word.lower() not in stop_words
    ]
    # tekrardan temizlenmiş kelimeleri sayılara dönüştür
    return [word_to_index.get(word, 2) for word in cleaned]  # 2 = <UNK>

# veriyi temizle ve sabit uzunluğu pad et
X_train = [preprocess_review(review) for review in X_train]
X_test = [preprocess_review(review) for review in X_test]

print("PRE önce uzunluk:", len(imdb.load_data(num_words=max_features)[0][0][0]))
print("PRE sonra uzunluk:", len(preprocess_review(imdb.load_data(num_words=max_features)[0][0][0])))


# pad sequence
"""
merhaba bugun hava cok guzel
merhaba naber
"""

X_train = pad_sequences(X_train, maxlen=maxlen)
X_test = pad_sequences(X_test, maxlen=maxlen)

# RNN Modeli oluşturma
model = Sequential()

# embedding katmanı: kelime indexlerini 32 boyutlu vektörlere dönüştür
model.add(Embedding(input_dim=max_features, output_dim=32, input_length=maxlen))

# simple RNN katmanı: metni sırayla işler ve bağlam ilişkisini öğrenir
model.add(SimpleRNN(units=32))

# output katmanı: binary classification için sigmoid aktivasyon, 1 nöron
"""
negatif -> 0.7  ---- buradan pozizitifin 0.3 olduğu anlaşılır
"""
model.add(Dense(1, activation='sigmoid'))

# model compile
model.compile(
    optimizer='adam', # ağırlık güncellemesi için kullanılan algoritma
    loss='binary_crossentropy', # binary classification için uygun kayıp fonksiyonu
    metrics=['accuracy'] # model performansını değerlendirmek için metrik
)

# train the model
history = model.fit(
    X_train, y_train,# girdi ve çıktılar
    epochs=2, # eğitim döngüsü sayısı
    batch_size=64, # her seferinde işlenecek örnek sayısı
    validation_split=0.2 # eğitim verisinin %20'si doğrulama için ayrılacak
)

# model evaluation
def plot_history(hist):
    plt.figure(figsize=(12, 4))

    # accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(hist.history['accuracy'], label='Training')
    plt.plot(hist.history['val_accuracy'], label='Validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # loss plot
    plt.subplot(1, 2, 2)
    plt.plot(hist.history['loss'], label='Training')
    plt.plot(hist.history['val_loss'], label='Validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

plot_history(history)

# test verisiyle modeli değerlendirme
test_loss, test_accuracy = model.evaluate(X_test, y_test) # test

# eğitilen modelin kaydedilmesi
model.save('rnn_sentiment_model.h5')
print("Model kaydedildi: rnn_sentiment_model.h5")