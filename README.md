# wh-track

Sıradan bir web kamerasıyla çalışan, [opentrack](https://github.com/opentrack/opentrack) üzerinden DCS World ve diğer simülatörlere bağlanan kafa takip programı. Loş ışıkta titremeyecek ve yüzü kaybedince görüşü sıçratmayacak şekilde tasarlandı.

*Webcam head tracker for opentrack (DCS World and other sims), built to stay steady in poor light.*

## Nasıl çalışır

`kamera → gürültü azaltma → yüz bulma → baş pozu → uyarlanır filtre → UDP → opentrack → oyun`

- Yüz noktaları yerine, opentrack ile gelen baş pozu modellerini kullanır. Modeller bu depoda yoktur, kurulu opentrack klasöründen okunur.
- Karanlık kareleri yüz aramadan önce aydınlatır.
- Filtre gürültüyü kendisi ölçer: dururken sakin, hareket ederken hızlıdır.
- Yüz kaybolursa görüş olduğu yerde kalır, geri gelince yumuşakça devam eder.

Görüntü bilgisayardan çıkmaz; opentrack'e yalnızca altı sayı (konum ve açı) gönderilir.

## İndirme

[Son sürüm](https://github.com/cavitbagci/wh-track/releases/latest) sayfasından `wh-track.exe` dosyasını indirip aç. Kurulum ve Python gerekmez, ama **opentrack kurulu olmalıdır**. Ayarlar `.exe`'nin yanına yazıldığı için onu kendi klasörüne koy.

Dosya imzalı olmadığından Windows ilk açılışta uyarı gösterebilir: *Ek bilgi → Yine de çalıştır*.

## Gerekenler

- Windows 10/11
- opentrack 2026.1.0 (`C:\Program Files (x86)\opentrack`; başka yerdeyse `config.toml` içindeki `model_dir` değiştirilir)
- 640x480 görüntü veren bir kamera (PS3 Eye ile denendi)
- Derlemek için [uv](https://docs.astral.sh/uv/)

## Derleme

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

`wh-track.exe` proje klasöründe oluşur.

## Kullanım

1. `wh-track.exe` dosyasını aç, yüzünün çevresinde yeşil kutuyu gör.
2. opentrack'te giriş olarak **UDP over network** (port 4242) seç ve başlat.
3. Düz bakarken opentrack'in ortalama tuşuna bas.

Titriyorsa "Dururken yumuşatma", geriden geliyorsa "Harekette tepki" artırılır. Ayarlar kapanışta `config.toml` dosyasına yazılır.

Hazır bir opentrack profili üretmek için: `python make_profile.py wh-track.ini`

## Test ve ölçüm

```powershell
python -m pytest
python bench.py <kayıt.avi>
```

Testler bilgisayarda çizilmiş, açısı bilinen bir kafa kullanır. "Test kaydı" düğmesi 40 saniyelik videoyu `%USERPROFILE%\.wh-track\kayitlar` klasörüne kaydeder.

## Teşekkür

Baş pozu modelleri ve eksen kuralları opentrack'in NeuralNet takipçisine aittir.
