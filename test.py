"""
=============================================================
🌸 Çiçek YOLOv8 - Test & Tahmin
=============================================================
Eğitilmiş modeli test eder ve görüntüler üzerinde tahmin yapar.

Kullanım:
    python test.py                       # Test seti değerlendirme + örnek tahminler
    python test.py --image cicek.jpg     # Tek görüntü üzerinde tahmin
    python test.py --folder resimler/    # Klasördeki tüm görüntülerde tahmin
    python test.py --val-only            # Sadece validation değerlendirme
=============================================================
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def evaluate(model, data_yaml, split="val"):
    """Validation veya test seti üzerinde değerlendirme yap."""
    print(f"\n📊 {split.upper()} seti üzerinde değerlendirme yapılıyor...")
    results = model.val(data=str(data_yaml), split=split, plots=True)

    print(f"\n{'=' * 50}")
    print(f"📊 {split.upper()} SONUÇLARI")
    print(f"{'=' * 50}")

    # Segmentation metrikleri
    if hasattr(results, 'seg') and results.seg is not None:
        print(f"   [Segmentation]")
        print(f"   mAP50:     {results.seg.map50:.4f}")
        print(f"   mAP50-95:  {results.seg.map:.4f}")

    # Detection metrikleri
    if hasattr(results, 'box') and results.box is not None:
        print(f"   [Detection]")
        print(f"   mAP50:     {results.box.map50:.4f}")
        print(f"   mAP50-95:  {results.box.map:.4f}")

    print(f"{'=' * 50}")
    return results


def predict_images(model, image_paths, output_dir, conf=0.25):
    """Görüntüler üzerinde tahmin yap ve göster."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔮 {len(image_paths)} görüntü üzerinde tahmin yapılıyor...\n")

    for img_path in image_paths:
        img_path = Path(img_path)
        print(f"   📷 {img_path.name}...", end=" ")

        results = model.predict(
            source=str(img_path),
            conf=conf,
            save=False,
            verbose=False,
        )

        # Sonucu kaydet
        result_img = results[0].plot()  # BGR
        result_img_rgb = result_img[:, :, ::-1]  # RGB

        save_path = output_dir / f"pred_{img_path.name}"
        Image.fromarray(result_img_rgb).save(str(save_path))

        # Tespit sonuçları
        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls)
                conf_val = float(box.conf)
                cls_name = results[0].names[cls_id]
                detections.append(f"{cls_name}(%{conf_val*100:.0f})")

        if detections:
            print(f"✅ {', '.join(detections)}")
        else:
            print(f"⚠️ Tespit yok")

    print(f"\n✅ Tahmin sonuçları: {output_dir}")
    return output_dir


def show_predictions(output_dir, max_show=5):
    """Tahmin sonuçlarını pencerede tek tek göster."""
    output_dir = Path(output_dir)
    # En son oluşturulan dosyaları almak için dosya değişiklik zamanına göre sıralayalım
    pred_images = sorted(output_dir.glob("pred_*"), key=os.path.getmtime, reverse=True)[:max_show]

    if not pred_images:
        print("⚠️ Gösterilecek tahmin bulunamadı.")
        return

    print(f"\n📸 {len(pred_images)} adet tahmin sonucu tek tek gösteriliyor...")
    print("   (Sonraki fotoğrafa geçmek için açılan görsel penceresini kapatın)")

    for img_path in pred_images:
        img = Image.open(img_path)
        plt.figure(figsize=(9, 7))
        plt.imshow(img)
        
        # Başlığı görselin adından al
        title_text = img_path.stem.replace("pred_", "")[:50]
        plt.title(f"🌸 {title_text}", fontsize=14, fontweight="bold")
        plt.axis("off")
        plt.tight_layout()
        
        # Ekrandaki pencereyi kapatana kadar kodu bekletir
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="🌸 Çiçek YOLOv8 - Test & Tahmin"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model yolu (varsayılan: runs/seg_train/weights/best (3).pt)"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Tek görüntü üzerinde tahmin"
    )
    parser.add_argument(
        "--folder", type=str, default=None,
        help="Klasördeki tüm görüntülerde tahmin"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Minimum güven eşiği (varsayılan: 0.25)"
    )
    parser.add_argument(
        "--val-only", action="store_true",
        help="Sadece validation değerlendirme"
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Görselleri açma, sadece kaydet"
    )

    args = parser.parse_args()

    # Yollar
    base_dir = Path(__file__).parent
    data_yaml = base_dir / "dataset" / "data.yaml"
    default_model = base_dir / "best (3).pt"

    # Model yolu belirle
    model_path = Path(args.model) if args.model else default_model

    if not model_path.exists():
        print(f"❌ Model bulunamadı: {model_path}")
        print(f"   Önce eğitim yapın: python train.py")

        # Alternatif kontrol
        alt_path = base_dir / "runs" / "seg_train" / "weights" / "last.pt"
        if alt_path.exists():
            print(f"   💡 last.pt bulundu, onu kullanabilirsiniz:")
            print(f"      python test.py --model \"{alt_path}\"")
        sys.exit(1)

    # Model yükle
    from ultralytics import YOLO
    print(f"📦 Model yükleniyor: {model_path}")
    model = YOLO(str(model_path))
    print(f"✅ Model yüklendi!")

    output_dir = base_dir / "predictions"

    # --- Tek görüntü ---
    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"❌ Görüntü bulunamadı: {img_path}")
            sys.exit(1)

        predict_images(model, [img_path], output_dir, args.conf)
        if not args.no_show:
            show_predictions(output_dir, max_show=1)
        return

    # --- Klasör ---
    if args.folder:
        folder = Path(args.folder)
        if not folder.exists():
            print(f"❌ Klasör bulunamadı: {folder}")
            sys.exit(1)

        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_paths = [f for f in folder.iterdir() if f.suffix.lower() in image_exts]

        if not image_paths:
            print(f"⚠️ Klasörde görüntü bulunamadı: {folder}")
            sys.exit(1)

        predict_images(model, image_paths, output_dir, args.conf)
        if not args.no_show:
            show_predictions(output_dir)
        return

    # --- Varsayılan: Validation + Test ---
    if not data_yaml.exists():
        print(f"❌ data.yaml bulunamadı: {data_yaml}")
        print(f"   Önce çalıştırın: python prepare_dataset.py")
        sys.exit(1)

    # Validation
    evaluate(model, data_yaml, split="val")

    if args.val_only:
        return

    # Test
    test_dir = base_dir / "dataset" / "test" / "images"
    if test_dir.exists() and any(test_dir.iterdir()):
        evaluate(model, data_yaml, split="test")

        # Test görüntülerinden örnek tahmin
        import random
        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        test_images = [f for f in test_dir.iterdir() if f.suffix.lower() in image_exts]
        sample = random.sample(test_images, min(5, len(test_images)))

        predict_images(model, sample, output_dir, args.conf)
        if not args.no_show:
            show_predictions(output_dir, max_show=5)
    else:
        print("⚠️ Test klasörü boş veya bulunamadı.")

    print(f"\n✅ Tüm işlemler tamamlandı!")


if __name__ == "__main__":
    main()
