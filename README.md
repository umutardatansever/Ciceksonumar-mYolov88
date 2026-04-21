# Çiçek YOLOv8 - Akıllı Çiçek Tanıma Sistemi

Bu proje, YOLOv8 (You Only Look Once) mimarisini kullanarak çeşitli çiçek türlerini (Lale, Papatya, Karahindiba, Gül, Ayçiçeği) yüksek doğrulukla tespit etmek ve segmentasyon yapmak amacıyla geliştirilmiştir.

![Python](https://img.shields.io/badge/Python-3.14+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0+-red.svg)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Proje Hakkında

Proje, 5 farklı çiçek sınıfını tanıyabilen gelişmiş bir derin öğrenme modeline dayanmaktadır. Hem nesne tespiti (detection) hem de örnek segmentasyonu (segmentation) yeteneklerine sahiptir.

### Desteklenen Sınıflar
*   Lale (Tulip)
*   Papatya (Daisy)
*   Karahindiba (Dandelion)
*   Gül (Rose)
*   Ayçiçeği (Sunflower)

## Kurulum

1.  Depoyu klonlayın veya indirin.
2.  Python'ın yüklü olduğundan emin olun (Önerilen: 3.10+).
3.  Gerekli bağımlılıkları yüklemek için install.bat dosyasını çalıştırın veya terminale şunları yazın:

```bash
pip install -r requirements.txt
```

## Kullanım

### Test ve Tahmin Yapma
Eğitilmiş modeli test etmek veya kendi resimleriniz üzerinde tahmin yürütmek için test.py dosyasını kullanabilirsiniz:

```bash
# Test seti üzerinde değerlendirme yap ve rastgele 5 örnek göster
python test.py

# Belirli bir resim üzerinde tahmin yap
python test.py --image resim_yolu.jpg

# Bir klasör dolusu resim üzerinde tahmin yap
python test.py --folder resimler/

# Sadece doğrulama (Validation) metriklerini göster
python test.py --val-only
```

### Modeli Eğitme
Kendi veri setinizle eğitimi başlatmak için:

```bash
python train.py
```

## Klasör Yapısı

*   dataset/: Eğitim, doğrulama ve test verilerini içerir.
*   predictions/: Tahmin edilen görsellerin kaydedildiği klasör.
*   runs/: Eğitim günlükleri ve ağırlık dosyaları.
*   test.py: Model performansı ölçümü ve tahmin aracı.
*   train.py: Eğitim scripti.
*   best (3).pt: Mevcut en iyi model ağırlıkları.

## Lisans

Bu proje MIT Lisansı altında lisanslanmıştır. Daha fazla bilgi için LICENSE dosyasına göz atabilirsiniz.

---
Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!
