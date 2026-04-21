@echo off
echo ============================================================
echo 🌸 Cicek YOLOv8 - Bagimliliklari Kurma
echo ============================================================
echo.

:: Python kontrol
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python bulunamadi! Lutfen Python 3.8+ yukleyin.
    echo    https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Python bulundu:
python --version
echo.

:: pip guncelle
echo 📦 pip guncelleniyor...
python -m pip install --upgrade pip

echo.
echo 📦 Bagimliliklari yukleniyor...
pip install -r requirements.txt

echo.
echo ============================================================
echo ✅ Kurulum tamamlandi!
echo.
echo Siradaki adimlar:
echo   1. python prepare_dataset.py    (Dataset hazirlama)
echo   2. python train.py              (Egitim baslat)
echo   3. python test.py               (Test et)
echo ============================================================
pause
