"""
=============================================================
🌸 Çiçek YOLOv8 Segmentation Eğitimi (Checkpoint Destekli)
=============================================================
Bu script YOLOv8 segmentation modelini eğitir.

Özellikler:
  - Checkpoint desteği (eğitim kesilirse kaldığı yerden devam)
  - En iyi model otomatik kaydedilir (best.pt)
  - Her N epoch'ta checkpoint kaydeder
  - Early stopping desteği

Kullanım:
    python train.py                    # Sıfırdan eğitim
    python train.py --resume           # Checkpoint'ten devam
    python train.py --epochs 200       # 200 epoch eğitim
    python train.py --model yolov8s-seg.pt  # Farklı model

Önce çalıştırın:
    python prepare_dataset.py
=============================================================
"""

import argparse
import os
import sys
import time
import shutil
from pathlib import Path


def check_gpu():
    """GPU durumunu kontrol et."""
    import torch

    print("=" * 60)
    print("🖥️  Sistem Bilgisi")
    print("=" * 60)
    print(f"   PyTorch: {torch.__version__}")
    print(f"   CUDA Mevcut: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        print(f"   GPU Bellek: {gpu_mem:.1f} GB")
        return "cuda"
    else:
        print("   ⚠️  GPU bulunamadı, CPU ile eğitim yapılacak (yavaş olabilir)")
        return "cpu"


def find_checkpoint(project_dir, experiment):
    """Mevcut checkpoint'i bul."""
    weights_dir = Path(project_dir) / experiment / "weights"
    last_pt = weights_dir / "last.pt"

    if last_pt.exists():
        size_mb = last_pt.stat().st_size / (1024 * 1024)
        print(f"\n🔄 Checkpoint bulundu: {last_pt} ({size_mb:.1f} MB)")
        return str(last_pt)

    return None


def train(args):
    """Ana eğitim fonksiyonu."""
    from ultralytics import YOLO

    base_dir = Path(__file__).parent
    data_yaml = base_dir / "dataset" / "data.yaml"
    project_dir = base_dir / "runs"

    # Dataset kontrol
    if not data_yaml.exists():
        print("❌ data.yaml bulunamadı!")
        print("   Önce çalıştırın: python prepare_dataset.py")
        sys.exit(1)

    # GPU kontrol
    device = check_gpu()

    # Checkpoint kontrol
    checkpoint = find_checkpoint(project_dir, args.experiment)

    print(f"\n{'=' * 60}")
    print(f"🚀 EĞİTİM AYARLARI")
    print(f"{'=' * 60}")
    print(f"   Model:         {args.model}")
    print(f"   Epochs:        {args.epochs}")
    print(f"   Batch Size:    {args.batch}")
    print(f"   Image Size:    {args.imgsz}")
    print(f"   Patience:      {args.patience}")
    print(f"   Device:        {device}")
    print(f"   Data:          {data_yaml}")
    print(f"   Save Dir:      {project_dir / args.experiment}")

    if args.resume and checkpoint:
        print(f"   Mode:          🔄 CHECKPOINT'TEN DEVAM")
        print(f"   Checkpoint:    {checkpoint}")
    elif args.resume and not checkpoint:
        print(f"   Mode:          ⚠️ Checkpoint bulunamadı, sıfırdan başlıyor")
        args.resume = False
    else:
        print(f"   Mode:          🆕 SIFIRDAN EĞİTİM")

    print(f"{'=' * 60}\n")

    # Onay iste
    if not args.yes:
        confirm = input("Eğitimi başlatmak istiyor musunuz? (e/h): ").strip().lower()
        if confirm not in ("e", "evet", "y", "yes"):
            print("❌ Eğitim iptal edildi.")
            return

    # Eğitimi başlat
    start_time = time.time()

    if args.resume and checkpoint:
        print(f"\n🔄 Checkpoint'ten devam ediliyor...")
        model = YOLO(checkpoint)
        results = model.train(resume=True)
    else:
        print(f"\n🆕 Sıfırdan eğitim başlatılıyor: {args.model}")
        model = YOLO(args.model)
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            workers=args.workers,
            device=device,
            project=str(project_dir),
            name=args.experiment,
            exist_ok=True,
            # Augmentation
            augment=True,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            flipud=0.5,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.1,
            # Optimizasyon
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            warmup_epochs=3,
            # Kaydetme
            save=True,
            save_period=args.save_period,
            plots=True,
            val=True,
        )

    elapsed = time.time() - start_time
    minutes = elapsed / 60

    print(f"\n{'=' * 60}")
    print(f"✅ EĞİTİM TAMAMLANDI!")
    print(f"   Süre: {minutes:.1f} dakika")
    print(f"{'=' * 60}")

    # Sonuç bilgileri
    weights_dir = project_dir / args.experiment / "weights"
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"

    if best_pt.exists():
        size_mb = best_pt.stat().st_size / (1024 * 1024)
        print(f"\n🏆 En iyi model: {best_pt} ({size_mb:.1f} MB)")

    if last_pt.exists():
        size_mb = last_pt.stat().st_size / (1024 * 1024)
        print(f"💾 Son checkpoint: {last_pt} ({size_mb:.1f} MB)")

    print(f"\n📊 Sonuçları görmek için: python test.py")
    print(f"📊 Grafiklere bakın: {project_dir / args.experiment}")


def main():
    parser = argparse.ArgumentParser(
        description="🌸 Çiçek YOLOv8 Segmentation Eğitimi"
    )
    parser.add_argument(
        "--model", type=str, default="yolov8n-seg.pt",
        help="Model boyutu: yolov8n-seg.pt, yolov8s-seg.pt, yolov8m-seg.pt, yolov8l-seg.pt (varsayılan: yolov8n-seg.pt)"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Toplam epoch sayısı (varsayılan: 100)"
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch boyutu - GPU belleğine göre ayarlayın (varsayılan: 16)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Görüntü boyutu (varsayılan: 640)"
    )
    parser.add_argument(
        "--patience", type=int, default=20,
        help="Early stopping sabır değeri (varsayılan: 20)"
    )
    parser.add_argument(
        "--workers", type=int, default=2,
        help="Veri yükleme thread sayısı (varsayılan: 2)"
    )
    parser.add_argument(
        "--save-period", type=int, default=5,
        help="Kaç epoch'ta bir checkpoint kaydet (varsayılan: 5)"
    )
    parser.add_argument(
        "--experiment", type=str, default="seg_train",
        help="Deney adı (varsayılan: seg_train)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Eğitimi checkpoint'ten devam ettir"
    )
    parser.add_argument(
        "--yes", "-y", action="store_true",
        help="Onay sormadan başlat"
    )

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
