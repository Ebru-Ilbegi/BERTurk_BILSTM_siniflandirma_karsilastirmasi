import re
import time
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Sayfa yapılandırması
st.set_page_config(
    page_title="BiLSTM vs BERTurk Performans Karşılaştırması",
    layout="wide"
)

# Sınıf etiketleri ve renkleri
SINIFLAR = {
    0: {"ad": "Düşük (0)", "renk": "#2ca02c"},
    1: {"ad": "Orta (1)", "renk": "#ff7f0e"},
    2: {"ad": "Yüksek (2)", "renk": "#d62728"}
}

# Eğitimdeki metin temizleme fonksiyonu
def gurultu_temizleme(metin):
    metin = str(metin).lower()
    metin = re.sub(r"http\S+|www\S+", " ", metin)
    metin = re.sub(r"\d+", " ", metin)
    metin = re.sub(r"[^\w\sçğıöşü]", " ", metin)
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin

# Modelleri önbelleğe (cache) alarak yükleme (sayfa yenilendiğinde tekrar yüklenmez)
@st.cache_resource
def modelleri_yukle():
    # 1. BiLSTM Modeli ve Tokenizer Yükleme
    bilstm_model = tf.keras.models.load_model("bilstm_aciliyet_modeli.keras")
    
    # Modelin Embedding ve Input katmanından kelime sayısı ve max_len değerlerini otomatik alma
    vocab_size = bilstm_model.layers[0].input_dim
    max_len = bilstm_model.input_shape[1]
    
    train_df = pd.read_csv("train.csv")
    bilstm_tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    bilstm_tokenizer.fit_on_texts(train_df["Model_Metni"].astype(str))
    
    # 2. BERTurk Modeli ve Tokenizer Yükleme
    bert_yol = "./optimize_berturk_modeli"
    bert_tokenizer = AutoTokenizer.from_pretrained(bert_yol)
    bert_model = AutoModelForSequenceClassification.from_pretrained(bert_yol)
    bert_model.eval()
    
    return bilstm_model, bilstm_tokenizer, max_len, bert_tokenizer, bert_model

with st.spinner("Modeller ve kelime dağarcıkları yükleniyor, lütfen bekleyin..."):
    bilstm_model, bilstm_tokenizer, max_len, bert_tokenizer, bert_model = modelleri_yukle()

# --- ARAYÜZ BAŞLIĞI ---
st.title("BiLSTM ve BERTurk Performans Karşılaştırılması")
st.markdown("Müşteri destek metnini aşağıya girin; her iki modelin aciliyet sınıfı tahminlerini, olasılık dağılımlarını ve yanıt sürelerini yan yana karşılaştırın.")

# Örnek metin 
with st.expander("Örnek Test Metinleri (Kopyalayıp aşağıya yapıştırabilirsiniz)", expanded=True):
    st.markdown("""
    * Yüksek Aciliyet (2) Örneği: *İnternetim 4 gündür tamamen kesik, evden çalışıyorum ve tüm işlerim aksadı. Acil çözüm sağlanmazsa aboneliğimi iptal edip Tüketici Hakem Heyetine başvuracağım!*
    * Orta Aciliyet (1) Örneği: *Bu ayki faturamda bilgim dışında ek paket ücreti yansıtılmış görünüyor, faturamın incelenip düzeltilmesini rica ediyorum.*
    * Düşük Aciliyet (0) Örneği: *Taahhüt sürem ne zaman bitiyor ve mevcut tarifemin içeriğini nereden görüntüleyebilirim?*
    """)
ornek_metin="Taahhüt sürem ne zaman bitiyor ve mevcut tarifemin içeriğini nereden görüntüleyebilirim?(Düşük)"
# Kullanıcı Giriş Alanı
kullanici_metni = st.text_area(
    "Destek / Şikayet Metni Girin:",
    value=ornek_metin,
    height=130,
    placeholder="Örn: Modem ışıkları yanmıyor, iki gündür internete bağlanamıyorum..."
)

analiz_butonu = st.button("Modelleri Karşılaştır", type="primary", use_container_width=True)

#  TAHMİN VE KARŞILAŞTIRMA ALANI
if analiz_butonu:
    if not kullanici_metni.strip():
        st.warning("Lütfen analiz etmek için bir metin girin.")
    else:
        temiz_metin = gurultu_temizleme(kullanici_metni)
        
        st.divider()
        sol_sutun, sag_sutun = st.columns(2)
        
      
        # SOL TARAF: BiLSTM SONUCU
       
        with sol_sutun:
            st.subheader("🔵 BiLSTM (Referans Model)")
            
            t0 = time.perf_counter()
            seq = bilstm_tokenizer.texts_to_sequences([temiz_metin])
            padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
            bilstm_probs = bilstm_model.predict(padded, verbose=0)[0]
            bilstm_sure_ms = (time.perf_counter() - t0) * 1000
            
            bilstm_sinif = int(np.argmax(bilstm_probs))
            bilstm_guven = float(bilstm_probs[bilstm_sinif]) * 100
            bilgi = SINIFLAR[bilstm_sinif]
            
            st.markdown(
                f"""
                <div style="padding:16px; border-radius:10px; border-left: 6px solid {bilgi['renk']}; background-color: rgba(128,128,128,0.1);">
                    <h4 style="margin:0;">Tahmin: {bilgi['ad']}</h4>
                    <p style="margin:6px 0 0 0;"><b>Güven Skoru:</b> %{bilstm_guven:.2f} &nbsp;|&nbsp; <b>Yanıt Süresi:</b> {bilstm_sure_ms:.2f} ms</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown("##### Sınıf Olasılık Dağılımı")
            bilstm_df = pd.DataFrame({
                "Sınıf": ["Düşük (0)", "Orta (1)", "Yüksek (2)"],
                "Olasılık (%)": [round(float(p) * 100, 2) for p in bilstm_probs]
            }).set_index("Sınıf")
            st.bar_chart(bilstm_df, color="#1f77b4")
            st.dataframe(bilstm_df, use_container_width=True)

       
        # SAĞ TARAF: BERTurk SONUCU
     
        with sag_sutun:
            st.subheader("🟢 BERTurk (Fine-Tuned Model)")
            
            t1 = time.perf_counter()
            inputs = bert_tokenizer(
                temiz_metin,
                return_tensors="pt",
                truncation=True,
                max_length=256
            )
            with torch.no_grad():
                outputs = bert_model(**inputs)
                bert_probs = torch.softmax(outputs.logits, dim=-1).numpy()[0]
            bert_sure_ms = (time.perf_counter() - t1) * 1000
            
            bert_sinif = int(np.argmax(bert_probs))
            bert_guven = float(bert_probs[bert_sinif]) * 100
            bilgi_bert = SINIFLAR[bert_sinif]
            
            st.markdown(
                f"""
                <div style="padding:16px; border-radius:10px; border-left: 6px solid {bilgi_bert['renk']}; background-color: rgba(128,128,128,0.1);">
                    <h4 style="margin:0;">Tahmin:  {bilgi_bert['ad']}</h4>
                    <p style="margin:6px 0 0 0;"><b>Güven Skoru:</b> %{bert_guven:.2f} &nbsp;|&nbsp; <b>Yanıt Süresi:</b> {bert_sure_ms:.2f} ms</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown("##### Sınıf Olasılık Dağılımı")
            bert_df = pd.DataFrame({
                "Sınıf": ["Düşük (0)", "Orta (1)", "Yüksek (2)"],
                "Olasılık (%)": [round(float(p) * 100, 2) for p in bert_probs]
            }).set_index("Sınıf")
            st.bar_chart(bert_df, color="#2ca02c")
            st.dataframe(bert_df, use_container_width=True)
            
        #  KARŞILAŞTIRMA ÖZETİ
        st.divider()
        if bilstm_sinif == bert_sinif:
            st.success(f"İki model aynı aciliyet sınıfında hemfikir: **{SINIFLAR[bilstm_sinif]['ad']}**. BiLSTM yanıtı **{bert_sure_ms / max(bilstm_sure_ms, 0.01):.1f} kat** daha hızlı üretti.")
        else:
            st.warning(f"Modeller farklı tahmin üretti! **BiLSTM:** {SINIFLAR[bilstm_sinif]['ad']} (%{bilstm_guven:.1f}) — **BERTurk:** {SINIFLAR[bert_sinif]['ad']} (%{bert_guven:.1f})")