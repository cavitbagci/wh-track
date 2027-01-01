import sys
import tomllib
from pathlib import Path

# The packaged .exe unpacks to a temp folder; settings belong next to the .exe.
ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
ICON = Path(getattr(sys, "_MEIPASS", ROOT)) / "assets" / "wh-track.ico"
PATH = ROOT / "config.toml"
# Face videos stay out of the project folder, which may sync to a cloud drive.
RECORDINGS = Path.home() / ".wh-track" / "kayitlar"

# key: (default, comment)
SPEC = {
    "camera": (0, "Kamera sırası (DirectShow)"),
    "fps": (60, "60 = az gecikme, 30 = loş ışıkta daha az gürültü"),
    "fov": (56, "Kameranın çapraz görüş açısı (PS3 Eye mavi/dar: 56, geniş: 75)"),
    "model_dir": (r"C:\Program Files (x86)\opentrack\modules\models", "opentrack modelleri"),
    "model": ("head-pose-0.4-small-f32.onnx", "ya da head-pose-0.4-big-f32.onnx (daha yavaş)"),
    "threads": (3, "Modelin kullanacağı CPU iş parçacığı"),
    "gpu": (False, "Modeli ekran kartında çalıştır (DirectML)"),
    "denoise": (0.7, "Loş ışıkta gürültü azaltma, 0 = kapalı, en çok 0.9"),
    "smoothing": (65, "0-100, dururken yumuşatma"),
    "response": (80, "0-100, hareket ederken tepki"),
    "lock": (50, "0-100, dururken görüşü kilitleme, 0 = kapalı"),
    "ip": ("127.0.0.1", "opentrack adresi"),
    "port": (4242, "opentrack 'UDP over network' portu"),
}


def load(path=PATH):
    cfg = {k: v for k, (v, _) in SPEC.items()}
    if Path(path).is_file():
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        for k, v in data.items():
            if k in cfg:
                want = type(cfg[k])
                if not isinstance(v, (int, float) if want is float else want):
                    raise ValueError(f"config.toml: '{k}' için geçersiz değer: {v!r}")
                cfg[k] = want(v)
    return cfg


def save(cfg, path=PATH):
    def fmt(v):
        if isinstance(v, bool):
            return str(v).lower()
        return f"'{v}'" if isinstance(v, str) else str(v)
    lines = []
    for k, (_, comment) in SPEC.items():
        lines += [f"# {comment}", f"{k} = {fmt(cfg[k])}", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
