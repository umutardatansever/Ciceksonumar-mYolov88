"""
=============================================================
🌸 Çiçek Dataset Hazırlama - Train/Val/Test Split
=============================================================
Bu script, tek bir train klasöründeki verileri
%70 Train / %20 Val / %10 Test olarak böler.

Kullanım:
    python prepare_dataset.py
=============================================================
"""

import os
import shutil
import random
from pathlib import Path

# ============================================================
# AYARLAR
# ============================================================
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10
SEED = 42

# Dizinler
BASE_DIR = Path(__file__).parent
SRC_IMAGES = BASE_DIR / "train" / "images"
SRC_LABELS = BASE_DIR / "train" / "labels"
DATASET_DIR = BASE_DIR / "dataset"


def main():
    print("=" * 60)
    print("🌸 Çiçek Dataset Hazırlama")
    print("=" * 60)

    # Kaynak kontrol
    if not SRC_IMAGES.exists():
        print(f"❌ Kaynak dizin bulunamadı: {SRC_IMAGES}")
        return
    if not SRC_LABELS.exists():
        print(f"❌ Label dizini bulunamadı: {SRC_LABELS}")
        return

    # Eski dataset varsa sil
    if DATASET_DIR.exists():
        print(f"🗑️  Eski dataset siliniyor: {DATASET_DIR}")
        shutil.rmtree(DATASET_DIR)

    # Klasörleri oluştur
    for split in ["train", "valid", "test"]:
        (DATASET_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    # Tüm görüntü dosyalarını al
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    all_images = sorted([
        f.name for f in SRC_IMAGES.iterdir()
        if f.suffix.lower() in image_extensions
    ])

    # Label'ı olan görüntüleri filtrele
    valid_images = []
    skipped = 0
    for img_name in all_images:
        label_name = Path(img_name).stem + ".txt"
        if (SRC_LABELS / label_name).exists():
            valid_images.append(img_name)
        else:
            skipped += 1

    print(f"\n📊 Toplam görüntü: {len(all_images)}")
    print(f"📊 Eşleşen görüntü-label çifti: {len(valid_images)}")
    if skipped > 0:
        print(f"⚠️  Label'sız atlanan: {skipped}")

    # Shuffle & split
    random.seed(SEED)
    random.shuffle(valid_images)

    n = len(valid_images)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": valid_images[:n_train],
        "valid": valid_images[n_train:n_train + n_val],
        "test": valid_images[n_train + n_val:],
    }

    print(f"\n📂 Split sonuçları:")
    for split_name, images in splits.items():
        print(f"   {'🟢' if split_name == 'train' else '🟡' if split_name == 'valid' else '🔴'} {split_name}: {len(images)} görüntü")

    # Dosyaları kopyala
    print(f"\n📋 Dosyalar kopyalanıyor...")
    for split_name, images in splits.items():
        for img_name in images:
            # Görüntü
            shutil.copy2(
                SRC_IMAGES / img_name,
                DATASET_DIR / split_name / "images" / img_name,
            )
            # Label
            label_name = Path(img_name).stem + ".txt"
            shutil.copy2(
                SRC_LABELS / label_name,
                DATASET_DIR / split_name / "labels" / label_name,
            )

    # data.yaml oluştur
    data_yaml = DATASET_DIR / "data.yaml"
    # Absolute path kullan
    abs_dataset = DATASET_DIR.resolve()
    yaml_content = f"""train: {abs_dataset / 'train' / 'images'}
val: {abs_dataset / 'valid' / 'images'}
test: {abs_dataset / 'test' / 'images'}

nc: 5
names: ['Tulip', 'daisy', 'dandeleon', 'rose', 'sunflower']
"""
    data_yaml.write_text(yaml_content, encoding="utf-8")

    # Doğrulama
    print(f"\n✅ Dosya kontrolleri:")
    for split_name in ["train", "valid", "test"]:
        img_c = len(list((DATASET_DIR / split_name / "images").iterdir()))
        lbl_c = len(list((DATASET_DIR / split_name / "labels").iterdir()))
        status = "✅" if img_c == lbl_c else "❌"
        print(f"   {status} {split_name}: {img_c} görüntü, {lbl_c} label")

    print(f"\n✅ data.yaml oluşturuldu: {data_yaml}")
    print(f"✅ Dataset hazır: {DATASET_DIR}")
    print(f"\n{'=' * 60}")
    print(f"Sonraki adım: python train.py")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
