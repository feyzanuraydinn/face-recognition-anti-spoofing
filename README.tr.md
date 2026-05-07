# 🧠 Yüz Tanıma ve Anti-Spoofing Sistemi

[English](README.md) · **Türkçe**

Gerçek zamanlı yüz tanıma sistemi; opsiyonel anti-spoofing (canlılık) tespiti içerir. `customtkinter` ile inşa edilmiş bir kullanıcı arayüzü sunar; canlı webcam girişi ve önceden eğitilmiş modellerle hassas tanıma + canlılık doğrulama destekler.

> ✅ **Test edildiği sürüm:** Python **3.10.13**

---

## ⚙️ Kurulum

Projeyi yerelde kurmak için aşağıdaki adımları izleyin.

### Repoyu Klonla

```bash
git clone https://github.com/feyzanuraydinn/face-recognition-anti-spoofing.git
cd face-recognition-anti-spoofing
```

### 📦 Gerekli Bağımlılıklar

Gerekli paketleri pip ile kurun:

```bash
pip install -r requirements.txt
```

> Eğitimi hızlandırmak için GPU kullanmayı planlıyorsanız TensorFlow'u GPU desteğiyle kurmanız önerilir. CUDA/cuDNN kurulumu için
[resmi kılavuza](https://www.tensorflow.org/install/pip#linux) bakın.

---

## 📥 Gerekli Modeller ve Veri Setlerini İndir

### 🧠 VGG-Face Önceden Eğitilmiş Ağırlıklar

VGG-Face ağırlık dosyasını indirip doğru dizine yerleştirin:

```bash
# Gerekli dizin yapısını oluştur
mkdir -p models/pre_trained_models

# VGG-Face ağırlıklarını indir (aşağıdaki seçeneklerden birini kullanabilirsiniz):
```

**Seçenek 1: Kaggle (Önerilen)**
- 📎 [VGG Face Weights — Kaggle](https://www.kaggle.com/datasets/vincentscheltjens/vgg-face-weightsh5)
- `vgg_face_weights.h5` dosyasını indirin ve `models/pre_trained_models/` altına koyun

**Seçenek 2: Hugging Face**
- 📎 [VGG Face Weights — Hugging Face](https://huggingface.co/RaphaelLiu/EvalCrafter-Models/blob/main/vgg_face_weights.h5)
- `vgg_face_weights.h5` dosyasını indirip `models/pre_trained_models/` altına koyun

**Seçenek 3: GitHub**
- 📎 [VGG Face Weights — GitHub](https://github.com/yzhang559/vgg-face/blob/master/vggface.h5)

### 📊 Veri Seti Seçenekleri

Aşağıdaki veri setlerinden birini seçin veya kendi verinizi toplayın:

**Seçenek 1: Proje Veri Seti (Önerilen — Kullanıma Hazır)**
- 📎 [Proje Yüz Tanıma Veri Seti — Google Drive](https://drive.google.com/file/d/1cPuukTOAoHfNtMm4s8ZoIiA8QOyVyWzo/view?usp=drive_link)
- ✅ Bu projeye özel **ön işlenmiş ve optimize edilmiş**
- ✅ **Doğru klasör yapısı** zaten uygulanmış
- ✅ VGG-Face'e hazır **224x224 çözünürlüklü** görseller
- 🎯 Sistemi anında test etmek için **mükemmel**
- 🔧 **Genişletilebilir**: Kendi yüz verinizi ekleyebilirsiniz
- 📁 Yeterli eğitim örneğine sahip birden fazla ünlü sınıfı içerir

**Seçenek 2: Celebrity Face Recognition Veri Seti (Büyük)**
- 📎 [Celebrity Dataset — 800k+ görsel, 1100+ ünlü](https://github.com/prateekmehta59/Celebrity-Face-Recognition-Dataset)
- Sınıf başına ~700-800 görsel
- Google'dan kazınmış, duplicate yok

**Seçenek 3: CelebA Veri Seti (Akademik Standart)**
- 📎 [CelebA Resmi Site](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
- 📎 [CelebA — Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
- 200K+ ünlü görseli, 40 öznitelik etiketi

**Seçenek 4: Küçük Ünlü Veri Seti (Hızlı Başlangıç)**
- 📎 [Celebrity Face Dataset — Kaggle](https://www.kaggle.com/datasets/vishesh1412/celebrity-face-image-dataset)
- 18 ünlüye ait 1800+ görsel
- Test ve hızlı prototipleme için uygun

### 📁 Veri Seti Yapısı

**⚠️ ÖNEMLİ:** `dataset/` klasörü **proje kök dizinine** (ana scriptlerle aynı seviyeye) yerleştirilmelidir.

En iyi sonuç için veri setinizi şu yapıya göre düzenleyin (proje veri setiyle aynı):

```
face-recognition-anti-spoofing/          # Proje kök dizini
├── dataset/                             # ← Veri seti klasörü kökte
│   ├── train/
│   │   ├── Person1/
│   │   │   ├── image1.jpg
│   │   │   ├── image2.jpg
│   │   │   ├── image3.jpg
│   │   │   └── ... (önerilen: kişi başına 400-500 görsel)
│   │   ├── Person2/
│   │   │   ├── image1.jpg
│   │   │   ├── image2.jpg
│   │   │   └── ...
│   │   └── ...
│   └── val/
│       ├── Person1/
│       │   ├── val_image1.jpg
│       │   └── ... (önerilen: kişi başına 50-100 görsel)
│       ├── Person2/
│       │   └── ...
│       └── ...
├── models/
├── collect_data/
├── app.py
├── requirements.txt
└── ... (diğer proje dosyaları)
```

### 🔧 Proje Veri Setini Genişletme

Proje veri setini temel alıp kendi yüzlerinizi eklemek isterseniz:

1. **Proje veri setini indirin** (yukarıdaki Google Drive bağlantısı)
2. **Proje kök dizinine çıkartın** (`dataset/` klasörü `app.py` ile aynı seviyede olsun)
3. Hem `train/` hem `val/` altında **kendi kişi klasörünüzü ekleyin**:
   ```bash
   dataset/train/IsmInİz/
   dataset/val/IsmInİz/
   ```
4. **Yüz görsellerinizi toplayın** — webcam scripti: `collect_data/collect_data_cam.py`
5. **Görsellerinizi 224x224'e ön işleyin** — verilen scriptlerle
6. Yeni sınıfı dahil etmek için **modeli yeniden eğitin**

### 💡 Özel Veri Seti Oluşturma İpuçları

- **Görsel kalitesi**: Yüksek çözünürlüklü, iyi aydınlatılmış yüz görselleri
- **Çeşitlilik**: Farklı açılar, ifadeler ve ışık koşulları
- **Tutarlılık**: VGG-Face uyumluluğu için tüm görseller 224x224 piksel olmalı
- **Denge**: Kişi başına benzer sayıda görsel (eğitim için 400-500)
- **Doğrulama oranı**: Görsellerin %10-20'si test için `val/` klasöründe
- **Konum**: `dataset/` klasörünün proje kök dizininde olduğundan emin olun

---

## 📦 1. Veri Seti Hazırlığı

Yüz tanıma modelini kurmak ve eğitmek için iyi yapılandırılmış, etiketli yüz görsellerinden oluşan bir veri setine ihtiyacınız var. Veri seti iki ana yöntemle toplanabilir:

> **📍 Önemli:** Veri toplama veya eğitime başlamadan önce `dataset/` klasörünüzün proje kök dizininde olduğundan emin olun.

---

### 1.1 🌐 Web Kazıma

`collect_data/web_scrapping/` altındaki bu scriptler, çeşitli arama motorlarından otomatik yüz görseli toplamayı sağlar.

#### Scriptler:

---

#### `bing_download.py`

```python
from bing_image_downloader import downloader

class_file_path = 'files/classes.txt'

lst = []
with open(class_file_path, 'r') as file:
    for line in file:
        _, name = line.strip().split(': ')
        lst.append(name)

for rep in lst:
    downloader.download(rep, limit=5, output_dir='bing_images',
                        adult_filter_off=True, force_replace=False, timeout=60)
```

> Gerekli: `pip install bing-image-downloader`

---

#### `celebrity_images_download.py`

```python

# Çeşitli anahtar kelime kombinasyonlarıyla ünlü yüz görselleri indirir
search_keyword = ['Tom Hanks']
keywords = [' face', ' side face', ' looking up', ' looking down',
            ' wearning glasses', ' happy face', ' nose', ' close up']
```

> İsim + tanımlayıcı varyasyonlarını indirir.
> Çıktı, her ünlünün adıyla isimlendirilmiş klasörlere kaydedilir.

---

#### `duckduckgo_download.py`

```python
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

# DuckDuckGo görsel aramayı kullanır, Selenium ile görsel URL'lerini toplar
# Sorgu listesi için görselleri kaydeder
```

> Gerekli: `pip install selenium webdriver-manager requests`

---

#### `simple_download.py`

```python
from simple_image_download import simple_image_download as simp

response = simp.simple_image_download
lst = ["Nick Offerman", "Leonardo Dicaprio"]

for rep in lst:
    response().download(rep, 300)
```

> Gerekli: `pip install simple_image_download`

---

#### `google_download.py`

```python
from google_images_download import google_images_download

def download_images(query, limit, output_directory):
    response = google_images_download.googleimagesdownload()
    arguments = {
        "keywords": query,
        "limit": limit,
        "print_urls": True,
        "output_directory": output_directory
    }
    response.download(arguments)

# Örnek:
download_images("Brad Pitt", 100, "downloads")
```

> ⚠ Google Image Search değişiklikleri nedeniyle güncel olmayabilir.

---

### 1.2 📷 Webcam ile Toplama

Script: `collect_data/collect_data_cam.py`

Bu script yerel webcam ile görsel yakalar:

- Görselleri yapılandırılmış klasörlere kaydeder, örn. `dataset/train/PersonName/`
- Kendi yüz verinizi gerçek zamanlı toplamak için faydalı
- Kişi başına otomatik çoklu örnek alır

> **Not:** Bu script otomatik olarak proje kökündeki doğru `dataset/` klasör yapısına kaydeder.

---

### 1.3 ✂️ Ön İşleme ve Yeniden Boyutlandırma

Toplanan görseller, modelin tutarlılığı ve uyumluluğu için kırpılıp boyutlandırılmalı.

#### Scriptler:

- `crop_and_resize.py` — Yüzleri tespit eder, kırpar, yeniden boyutlandırır.
- `crop_and_resize_delete_broken.py` — Aynısı + bozuk/okunamayan dosyaları siler.
- `resize.py` — Tüm görselleri belirli bir çözünürlüğe (genelde 224x224) yeniden boyutlandırır.

> Tüm görseller VGG-Face giriş şekliyle uyumlu olması için **224x224** boyutuna getirilmelidir.

---
## 🧠 2. Model Eğitimi

Veri setiniz hazır ve proje kökünde ön işlenmiş halde olduğunda yüz tanıma sınıflandırıcısını eğitebilirsiniz. Bu adım şunları içerir:

- **VGG-Face** önceden eğitilmiş modelini yükleme
- Görsellerden öznitelik vektörü çıkarma
- Bu embedding'ler üzerinde özel bir sınıflandırıcı eğitme
- Hem eğitilmiş modeli hem sınıf etiketlerini kaydetme

### 📥 2.1 VGG-Face Model Yükleme

Script özel bir `get_vgg_face_model()` fonksiyonu ile VGG-Face ağını şu yoldan yüklenen önceden eğitilmiş ağırlıklarla kurar:

```
models/pre_trained_models/vgg_face_weights.h5
```

Bu model bir öznitelik çıkarıcı olarak kullanılır; son softmax katmanı kaldırılarak çıktı 2622 boyutlu bir embedding vektörü olur.

### 🧹 2.2 Veri Seti ve Etiket Hazırlığı

Eğitim başlamadan önce script:

1. `dataset/train/` (proje kökünden) altındaki tüm kişi klasörlerini okur
2. `files/classes.txt` formatında bir dosya oluşturur:
    ```
    0: Adele
    1: Amy Acker
    ...
    ```

Bu, sınıf adları ile indeksler arasında tutarlı bir eşleme sağlar.

### ✏️ 2.3 Öznitelik Çıkarma

`train/` ve `val/` klasörlerindeki her görsel için script:

- Görseli yükler ve **224x224** boyutuna getirir
- NumPy dizisine dönüştürür
- VGG normalizasyonu uygular
- VGG modelinden geçirip öznitelik vektörü alır

Bu öznitelik vektörleri, son sınıflandırıcıyı eğitmek için kullanılır.

### 🧠 2.4 Özel Sınıflandırıcı

`tensorflow.keras.Sequential` ile özel bir tam bağlantılı sinir ağı tanımlanır. İçeriği:

- `tanh` aktivasyonlu Dense katmanlar + dropout
- Kişi sınıflarından birini tahmin eden son `softmax` Dense katmanı

```python
classifier_model = Sequential()
classifier_model.add(Dense(100, input_dim=..., activation='tanh'))
classifier_model.add(Dropout(0.3))
classifier_model.add(Dense(10, activation='tanh'))
classifier_model.add(Dropout(0.2))
classifier_model.add(Dense(num_classes, activation='softmax'))
```

> 🔎 **Not:** Bu mimari şu makaleden esinlenmiştir:
> [**Face Images Classification using VGG CNN**](https://www.academia.edu/65297166/Face_Images_Classification_using_VGG_CNN)
> Yazarlar, VGG embedding'leri üzerinde inşa edilmiş basit ama verimli bir tam bağlantılı sınıflandırıcı tanımlıyor.
> Ağ yapısı ve deneysel sonuçların derin anlatımı için makaleye göz atabilirsiniz.

### 🏃 2.5 Model Eğitimi ve Kaydetme

Model şunlarla derlenir:

- Loss: `sparse_categorical_crossentropy`
- Optimizer: `Nadam`
- Metric: `accuracy`

Çıkarılan embedding'ler üzerinde eğitilir:

```python
classifier_model.fit(x_train, y_train, epochs=100, validation_data=(x_test, y_test))
```

Eğitim sonrasında model şu konuma kaydedilir:

```
models/my_trained_models/my_model.h5
```

> ⚠️ Bu scripti çalıştırmadan önce `models/my_trained_models/` klasörünün var olduğundan emin olun.

---
## 🧪 3. Model Test ve Entegrasyonu

Bu proje **iki ana test seçeneği** sunar: (1) anti-spoofing'li klasik login tabanlı yüz doğrulama, (2) spoof tespiti ile/olmadan gerçek zamanlı kamera akışı tanıma.

---

### 📌 3.1 Yüz Tanıma Modeli

`FaceRecognition` sınıfı, önceden eğitilmiş VGG-Face modelini ve özel bir sınıflandırma katmanını kullanarak gerçek zamanlı tanıma yapar.

Ne yapıyor:
- VGG-Face model ağırlıklarını yükler.
- Yüzleri `cvzone.FaceDetectionModule` ile tespit eder.
- Yüz embedding'leri çıkarıp kimlik tahmini yapar.
- VGG modelinden encode edilmiş vektörleri almak için `K.eval(...)` kullanır.

---

### 🛡️ 3.2 Anti-Spoofing Modeli

[InsightFace anti-spoofing projesini](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) iş akışımıza entegre ettik.

Anti-spoofing şunlara karşı oldukça hassastır:
- **Aydınlatma**
- **Kamera kalitesi**
- **Çerçeveleme ve çözünürlük**

Çeşitli koşullarda kapsamlı test öneririz.

📂 Bizim implementasyonumuz, resmi modeli şu modüllere sarar:
- `AntiSpoofPredict`
- `generate_patches.py`
- `utility.py`

### 🔍 Real vs. Spoof Etiketleri

- `label == 1 ve score > 0.8` → Real (gerçek)
- Diğer her şey → Spoofed (sahte)

Daha fazla bilgi için orijinal repoya bakın:
> https://github.com/minivision-ai/Silent-Face-Anti-Spoofing

---

### 📱 3.3 Mobil Kamera ile Test

Varsayılan webcam yerine sistemi akıllı telefon kamerasıyla test etmek için **Camo Studio** aracını kullandık.

> 🔗 [Camo Studio — Reincubate](https://reincubate.com/camo/)

Avantajları:
- Daha kaliteli görsel
- Daha gerçekçi spoof testi

---

### 🧪 3.4 Test Seçenekleri

| Mod | Script | Anti-Spoofing | GUI |
|------|--------|----------------|-----|
| **Login** | `app.py` | ✅ Evet (Toggle) | ✅ Evet |
| **Canlı Kamera Akışı** | `app_cam_feed.py` | ✅ Evet (Toggle) | ✅ Evet |

Her iki uygulamada da arayüzde **Anti-Spoofing toggle anahtarı** vardır; canlılık tespitini gerçek zamanlı açıp kapatabilirsiniz.

---

### 🖥️ 3.5 Arayüz

`app.py` scripti [`customtkinter`](https://github.com/TomSchimansky/CustomTkinter) ile şık bir GUI sağlar. Kendi arayüzünüzü oluşturmak isterseniz:

> ✅ Bakın: https://github.com/TomSchimansky/CustomTkinter

Özellikler:
- Modern dark tema arayüz
- Ortalanmış canlı video önizleme
- Görsel geri bildirimli login butonu
- Gerçek zamanlı canlılık tespiti için **Anti-Spoofing toggle anahtarı**
- Renkli tanıma ve spoofing geri bildirimi (başarı için yeşil, başarısızlık için kırmızı)
- `pygame` ile login geri bildirim sesleri

---

## 🚀 Uygulamayı Çalıştırma

Yukarıdaki kurulum ve eğitim adımlarını tamamladıktan sonra şunlardan birini çalıştırın:

```bash
# Anti-spoofing'li login tabanlı yüz doğrulama
python app.py

# Gerçek zamanlı kamera akışı tanıma
python app_cam_feed.py
```

---

## 📚 Ek Kaynaklar

- [VGG-Face Makale](https://www.robots.ox.ac.uk/~vgg/publications/2015/Parkhi15/parkhi15.pdf)
- [Silent Face Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
- [DeepFace Kütüphane Dokümantasyonu](https://github.com/serengil/deepface)
- [CustomTkinter Dokümantasyonu](https://github.com/TomSchimansky/CustomTkinter)

---

## 🤝 Katkıda Bulunma

Katkılar memnuniyetle karşılanır! Pull Request açmaktan çekinmeyin.
