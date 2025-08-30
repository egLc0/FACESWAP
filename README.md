
# FaceSwap Pro — Deployment Bundle

Bu klasör, `faceswap_webapp` klasörüyle birlikte kullanılır.

## Render.com (önerilen — tek tık)
1. GitHub'ta yeni bir repo oluştur, `faceswap_webapp` içeriğini + bu klasördeki dosyaları (Dockerfile, render.yaml) ekle.
2. Render.com → **New +** → **Blueprint** → repo'yu seç.
3. Bölge: Frankfurt (EU) önerilir. Plan: Starter (CPU). İlk çalıştırmada model indirir.
4. Deploy bitince Render sana bir URL verecek: `https://faceswap-pro-web.onrender.com` gibi.

## Railway.app
- Projeyi Railway'e bağla → Deploy. `railway.toml` Docker build'i tetikler.

## Yerel Docker
```bash
docker build -t faceswap-web .
docker run -p 8000:8000 faceswap-web
# http://localhost:8000
```
