"""
eğitilmiş RNN modelini kullanarak yeni film yorumlarının duyarlılığını tahmin etme
"""

import numpy as np
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence

# model parametreleri
max_features = 10000  # en çok kullanılan kelime sayısı
maxlen = 500  # her yorumun maksimum uzunluğu

# stopwords lists belirle
nltk.download('stopwords') # nltk içinden stopwords indir
stop_words = set(stopwords.words('english')) # küçük ve anlamsız kelimeler ayıklanacak

# imdb veri setinden kelime indeksini al
word_index = imdb.get_word_index()

# sayi ile kelime donusum sozlugu hazirlama
index_to_word = {index + 3: word for word, index in word_index.items()}
index_to_word[0] = '<PAD>' # 0 bosluk padding icin
index_to_word[1] = '<START>' # 1 baslangic tokeni icin 
index_to_word[2] = '<UNK>' # 2 bilinmeyen kelime icin

# kelime -> sayi donusum sozlugu hazirlama
word_to_index = {word: index for index, word in index_to_word.items()}

# model yükleme
model = load_model('rnn_sentiment_model.h5')
print("Model yüklendi.")

# tahmin fonksiyonu
def predict_review_sentiment(text):
    """
     kullanicidan gelen metin yorumunu alır, ön işler ve model kullanarak duyarlılığını tahmin eder
    """
    # yorumu kucuk harfli kelime listesine donustur
    words = text_to_word_sequence(text)

    # stopwords ve anlamsız kelimeleri ayıkla
    cleaned = [
        word.lower() for word in words if word.isalpha() and word.lower() not in stop_words
    ]

    # temizlenmiş kelimeleri sayılara dönüştür
    encoded = [word_to_index.get(word, 2) for word in cleaned]  # 2 = <UNK>

    # modelin beklediği sabit uzunluğa pad et
    padded = pad_sequences([encoded], maxlen=maxlen)

    # tahmin yapalım -> prediction ( 0 ve 1 arasında bir değer döner )
    prediction = model.predict(padded)[0][0]

    print(f"Tahmin edilen duyarlılık (0-1 arası): {prediction:.4f}")
    if prediction >= 0.5:
        print("Yorum Pozitif.")
    else:
        print("Yorum Negatif.")

# kullanıcıdan yorum al ve tahmin et
# konsol üzerinden test edilebilir
user_review = input("Film yorumunuzu girin: ")
predict_review_sentiment(user_review)
