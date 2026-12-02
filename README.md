# MNIST Rakam Sınıflandırma — Yapay Sinir Ağı (ANN)

Bu projede, **MNIST el yazısı rakam veri seti** kullanılarak 0–9 arasındaki rakamları sınıflandıran bir Yapay Sinir Ağı (Artificial Neural Network — ANN) modeli geliştirilmiştir.

Model, 28×28 piksel boyutundaki el yazısı rakam görüntülerini alır ve görüntünün hangi rakama ait olduğunu tahmin eder.

## Amaç

- MNIST veri setini kullanarak çok sınıflı görüntü sınıflandırması yapmak.
- Görüntüleri modele uygun hâle getirmek için normalize etmek ve düzleştirmek.
- Etiketleri One-Hot Encoding yöntemiyle dönüştürmek.
- ANN modelini eğitmek ve doğrulama metriklerini incelemek.
- Early Stopping ve Model Checkpoint callback'leriyle en iyi modeli korumak.
- Eğitilen modeli test veri setinde değerlendirmek.

## Veri seti

Projede TensorFlow Keras içerisinden yüklenen **MNIST** veri seti kullanılır.

- Toplam görüntü: 70.000
- Eğitim görüntüsü: 60.000
- Test görüntüsü: 10.000
- Görüntü boyutu: 28 × 28 piksel
- Sınıflar: 0, 1, 2, ..., 9

### Örnek görüntüler

![MNIST örnekleri](images/mnist-samples.webp)

## Uygulama adımları

1. MNIST veri setinin yüklenmesi ve örnek görüntülerin görselleştirilmesi
2. Görüntülerin 784 elemanlı vektörlere dönüştürülmesi
3. Piksel değerlerinin 0–1 aralığında normalize edilmesi
4. Etiketlerin 10 sınıf için One-Hot Encoding ile dönüştürülmesi
5. ANN mimarisinin oluşturulması
6. Modelin derlenmesi ve eğitilmesi
7. Early Stopping ve Model Checkpoint callback'lerinin kullanılması
8. Eğitim/doğrulama Accuracy ve Loss grafiklerinin çizdirilmesi
9. En iyi modelin yüklenmesi ve test veri setinde değerlendirilmesi

## Model mimarisi

Model, Keras `Sequential` yapısı kullanılarak oluşturulmuştur.

| Katman | Nöron sayısı | Aktivasyon |
|---|---:|---|
| Giriş katmanı | 784 giriş özelliği | — |
| Dense | 512 | ReLU |
| Dense | 256 | tanh |
| Çıkış katmanı | 10 | Softmax |

**Derleme ayarları:**

- Optimizer: `Adam`
- Loss: `categorical_crossentropy`
- Metric: `accuracy`
- Epoch: 10
- Batch size: 60
- Validation split: 0.20

### Callback'ler

- **EarlyStopping:** `val_loss` değerini izler. 5 epoch boyunca iyileşme olmazsa eğitimi durdurur ve en iyi ağırlıkları geri yükler.
- **ModelCheckpoint:** `val_loss` iyileştiğinde en iyi modeli `ann_best_model.keras` adıyla kaydeder.

## Kurulum

Python ortamınızda gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Alternatif olarak:

```bash
pip install tensorflow matplotlib
```

## Çalıştırma

Proje klasöründe aşağıdaki komutu çalıştırın:

```bash
python mnist_ann.py
```

İlk çalıştırmada MNIST veri seti TensorFlow/Keras tarafından indirilir. Eğitim tamamlandığında model dosyası oluşturulur ve test performansı terminale yazdırılır. Grafikler ekranda gösterilir.

## Sonuçlar

Paylaşılan çalıştırmada elde edilen test sonuçları:

| Metrik | Sonuç |
|---|---:|
| Test Loss | 0.08215 |
| Test Accuracy | 0.9768 (%97.68) |

### Accuracy grafiği

![ANN Accuracy grafiği](images/accuracy.webp)

Eğitim doğruluğu epoch'lar boyunca artmıştır. Doğrulama doğruluğu ise yaklaşık %97–98 aralığında seyretmiştir.

### Loss grafiği

![ANN Loss grafiği](images/loss.webp)

Eğitim kaybı düzenli olarak azalırken doğrulama kaybı ilk epoch'lardan sonra sınırlı ölçüde iyileşmiş ve daha sonra yatay seyretmiştir. Bu durum eğitim ve doğrulama eğrileri arasında bir miktar ayrışma olduğunu gösterir.

> Not: README'deki metrikler paylaşılan çalıştırmanın çıktılarıdır. Model yeniden eğitildiğinde sonuçlar küçük farklılıklar gösterebilir.

## Proje yapısı

```text
mnist-ann-classification/
├── images/
│   ├── mnist-samples.webp
│   ├── accuracy.webp
│   └── loss.webp
├── mnist_ann.py
├── requirements.txt
└── README.md
```

## Kullanılan teknolojiler

- Python
- TensorFlow / Keras
- NumPy (TensorFlow bağımlılığı olarak kullanılır)
- Matplotlib
- Artificial Neural Network (ANN)

---

Bu proje, MNIST veri seti üzerinde temel bir ANN sınıflandırma uygulamasıdır.
