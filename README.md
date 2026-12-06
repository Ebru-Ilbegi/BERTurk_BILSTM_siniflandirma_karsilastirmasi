# Türkçe Müşteri Şikâyetlerinin Öncelik Sınıflandırılması: BERTurk vs BiLSTM

Bu projede, Türkçe telekomünikasyon müşteri şikâyetlerinin öncelik seviyelerini belirlemek amacıyla iki farklı derin öğrenme yaklaşımı karşılaştırılmıştır: **BERTurk ve BiLSTM**.

Yaklaşık 24.080 müşteri şikâyetinden oluşan veri seti kullanılarak metin sınıflandırma modelleri geliştirilmiş, modeller aynı eğitim ve test verileri üzerinde değerlendirilmiştir.

Çalışmanın temel amacı, Türkçe metin sınıflandırma görevinde Transformer tabanlı BERTurk modeli ile tekrarlayan sinir ağı mimarilerinden BiLSTM'nin performanslarını karşılaştırmak ve müşteri şikâyetlerini öncelik seviyelerine göre otomatik olarak sınıflandırmaktır.

## Projenin Amacı

Müşteri destek süreçlerinde gelen şikâyetlerin öncelik seviyelerine göre ayrılması, taleplerin daha verimli yönetilmesine yardımcı olabilir.

Bu kapsamda geliştirilen sistem, müşteri şikâyetlerini üç farklı sınıfa ayırmaktadır:

| Sınıf | Etiket | Açıklama |
|---|---|---|
| Düşük | 0 | Düşük öncelikli talepler |
| Orta | 1 | Orta öncelikli şikâyetler |
| Yüksek | 2 | Yüksek öncelikli ve hızlı değerlendirilmesi gereken şikâyetler |

## Kullanılan Teknolojiler

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- BERTurk
- BiLSTM
- Streamlit

## Veri Seti

Projede Türkçe telekomünikasyon müşteri şikâyetlerinden oluşan `Telecom_Customer_Complaints_Turkish.csv` veri seti kullanılmıştır.

Veri seti üzerinde metin temizleme ve ön işleme işlemleri gerçekleştirilmiştir.

Veri seti, eğitim, doğrulama ve test kümelerine **%80 / %10 / %10** oranlarında ayrılmıştır.

| Veri kümesi | Oran | Örnek sayısı |
|---|---:|---:|
| Eğitim | %80 | 19.264 |
| Doğrulama | %10 | 2.408 |
| Test | %10 | 2.408 |
| **Toplam** | **%100** | **24.080** |

Modellerin karşılaştırılabilir olması için aynı veri bölünmesi kullanılmıştır.

## Veri Ön İşleme

Model eğitiminden önce metin verileri üzerinde temizleme işlemleri gerçekleştirilmiştir.

Uygulanan temel adımlar:

- Eksik ve uygun olmayan metin kayıtlarının kontrol edilmesi.
- Gereksiz karakterlerin ve metin gürültülerinin temizlenmesi.
- URL ve benzeri gereksiz ifadelerin kaldırılması.
- Metinlerin model girişine uygun hâle getirilmesi.
- Eğitim, doğrulama ve test verilerinin ayrılması.

Her model kendi tokenizer yapısı ile hazırlanmıştır:

- **BiLSTM:** Keras Tokenizer ile metinlerin sayısal dizilere dönüştürülmesi ve padding uygulanması.
- **BERTurk:** Hugging Face Transformers üzerinden BERTurk tokenizer kullanılarak metinlerin modele uygun biçimde kodlanması.

## Kullanılan Modeller

### 1. BiLSTM (Referans Model)

BiLSTM (Bidirectional Long Short-Term Memory), metin içerisindeki kelime sıralarını ve bağlamsal ilişkileri iki yönlü olarak öğrenebilen tekrarlayan sinir ağı mimarisidir.

Bu projede BiLSTM, BERTurk ile karşılaştırmak amacıyla referans model olarak kullanılmıştır.

### 2. BERTurk (Transformer Model)

BERTurk, Türkçe metinler üzerinde önceden eğitilmiş BERT tabanlı bir dil modelidir.

Model, müşteri şikâyetlerinin öncelik seviyelerini belirlemek amacıyla sınıflandırma görevi için fine-tuning işleminden geçirilmiştir.

BERTurk'ün bağlamsal metin temsilleri oluşturma yeteneği ile BiLSTM'nin sıralı metin öğrenme yaklaşımı karşılaştırılmıştır.

## Model Performans Karşılaştırması

Her iki model, aynı test kümesi üzerinde değerlendirilmiştir.

### Genel Performans Sonuçları

| Metrik | BiLSTM | BERTurk |
|---|---:|---:|
| Accuracy | **0.9622** | 0.9597 |
| Macro Precision | 0.9528 | **0.9545** |
| Macro Recall | **0.9602** | 0.9563 |
| Macro F1-Score | **0.9564** | 0.9551 |
| Weighted F1-Score | **0.9623** | 0.9596 |

### Sınıf Bazlı F1-Score

| Sınıf | BiLSTM | BERTurk |
|---|---:|---:|
| Düşük (0) | 0.9390 | **0.9492** |
| Orta (1) | 0.9686 | **0.9697** |
| Yüksek (2) | **0.9616** | 0.9463 |

### BiLSTM Performansı

- Accuracy: **%96,22**
- Macro F1-Score: **%95,64**
- Weighted F1-Score: **%96,23**

### BERTurk Performansı

- Accuracy: **%95,97**
- Macro F1-Score: **%95,51**
- Weighted F1-Score: **%95,96**

### Sonuçların Değerlendirilmesi

Deney sonuçlarına göre BiLSTM modeli genel doğruluk ve Macro F1-Score bakımından BERTurk modelinin önünde yer almıştır.

BERTurk düşük ve orta öncelikli şikâyetlerde daha yüksek F1-Score elde ederken BiLSTM yüksek öncelikli şikâyetleri sınıflandırmada daha başarılı olmuştur.

İki model arasındaki genel performans farkı oldukça düşüktür. Bu sonuç, kullanılan veri setinde BiLSTM mimarisinin de güçlü bir alternatif olabileceğini göstermektedir.

## Görselleştirmeler

Projede model performansını değerlendirmek amacıyla aşağıdaki görselleştirmeler hazırlanmıştır:

- Veri bölme oranlarının karşılaştırılması.
- Eğitim ve doğrulama kayıp grafikleri.
- Confusion Matrix.
- Sınıflandırma raporları.
- Model performans karşılaştırmaları.

## Proje Dosya Yapısı

```text
BERTurk_B-LSTM_siniflandirma_karsilastirmasi/
│
├── BERTurk_modeli.ipynb
├── BiLSTM_referans_modeli.ipynb
├── model_karşilaştirmalari.ipynb
├── veri_temizleme.ipynb
├── test_oranlarinin_secilmesi.ipynb
│
├── optimize_berturk_modeli/
│
├── Telecom_Customer_Complaints_Turkish.csv
├── cleaned_Telecom_Customer_Complaints_Turkish.csv
│
├── train.csv
├── val.csv
├── test.csv
│
├── bilstm_aciliyet_modeli.keras
├── berturk_y_pred.npy
├── bilstm_y_pred.npy
│
├── bilstm_confusion_matrix.png
├── bilstm_loss_grafigi.png
├── bilstm_siniflandirma_raporu.png
├── bolme_karar_analizi.png
├── tum_oranlar_karsilastirma.png
│
├── web_sayfasi.py
├── LICENSE
└── README.md
```

## Web Uygulaması

Projede eğitilen iki modeli karşılaştırmak amacıyla Streamlit tabanlı bir web arayüzü geliştirilmiştir.

Uygulama üzerinden kullanıcı tarafından girilen müşteri şikâyeti metni hem BiLSTM hem de BERTurk modeline gönderilir.

Uygulamada:

- İki modelin tahmin ettiği öncelik sınıfı gösterilir.
- Her sınıf için tahmin olasılıkları sunulur.
- Modellerin tahmin süreleri karşılaştırılır.
- İki modelin aynı veya farklı sınıf tahmini üretmesi görüntülenir.

### Uygulamayı Çalıştırma

Gerekli kütüphaneleri yükledikten sonra proje dizininde aşağıdaki komutu çalıştırabilirsiniz:

```bash
streamlit run web_sayfasi.py
```

Uygulamanın çalışabilmesi için eğitilmiş BiLSTM modeli, BERTurk modeli, eğitim tokenizer verisi ve gerekli veri dosyalarının ilgili dizinlerde bulunması gerekmektedir.

## Çalışmanın Kazanımları

Bu çalışma kapsamında:

- Türkçe metinler üzerinde metin ön işleme süreçleri uygulandı.
- BiLSTM ve Transformer tabanlı BERTurk mimarileri incelendi.
- İki farklı derin öğrenme yaklaşımıyla metin sınıflandırma modelleri geliştirildi.
- Eğitim, doğrulama ve test süreçleri oluşturuldu.
- Sınıflandırma metrikleri üzerinden model performansları karşılaştırıldı.
- Eğitilen modeller kullanılarak interaktif bir web arayüzü geliştirildi.

## Web Arayüzü
## Web Uygulaması

![Streamlit Web Uygulaması](web_arayuzu.png)
## Lisans

Bu proje MIT Lisansı kapsamında paylaşılmıştır. Ayrıntılar için [LICENSE](LICENSE) dosyasını inceleyebilirsiniz.
