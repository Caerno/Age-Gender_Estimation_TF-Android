"""Проверка .tflite перед тем, как положить его в приложение.
Сверяет контракт оболочки (FaceModel.kt): сигнатура, вход image [1,H,W,3] float32|uint8, выходы age/gender/race/face
нужных форм, только встроенные операции (без Flex), и прогоняет кропы-образцы: ответы в допустимых пределах.
Запуск: python tools/check_model.py <model.tflite> [папка с кропами 200×200]
Код выхода 0 — можно класть в app/src/main/assets/."""
import glob
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

EXPECTED = {"age": (1, 1), "gender": (1, 1), "race": (1, 5), "face": (1, 1)}
path = sys.argv[1]
chips = sorted(glob.glob(f"{sys.argv[2]}/*.jpg"))[:20] if len(sys.argv) > 2 else []
errors, warnings = [], []

blob = open(path, "rb").read()
it = tf.lite.Interpreter(model_content=blob)
sigs = it.get_signature_list()
key = "serving_default" if "serving_default" in sigs else (next(iter(sigs)) if sigs else None)
if key is None:
    sys.exit("НЕТ сигнатуры: оболочка ищет выходы по имени. Экспорт через tf.saved_model.save(..., signatures=...)")
ins, outs = sigs[key]["inputs"], sigs[key]["outputs"]
print(f"сигнатура {key}: входы {ins}, выходы {outs}")
if ins != ["image"]:
    (warnings if len(ins) == 1 else errors).append(f"вход {ins}, ожидался ['image']")
runner = it.get_signature_runner(key)
det_in = runner.get_input_details()[ins[0]]
shape, dtype = tuple(det_in["shape"]), det_in["dtype"]
print(f"вход: {shape} {dtype.__name__}")
if len(shape) != 4 or shape[0] != 1 or shape[3] != 3:
    errors.append(f"форма входа {shape}, нужна [1,H,W,3]")
if dtype not in (np.float32, np.uint8):
    errors.append(f"тип входа {dtype.__name__}, оболочка умеет float32 и uint8")
det_out = runner.get_output_details()
if not set(EXPECTED) & set(det_out):
    errors.append(f"ни одного из выходов {sorted(EXPECTED)}: имена не заданы при экспорте")
for name, want in EXPECTED.items():
    if name not in det_out:
        warnings.append(f"нет выхода {name} — строка в приложении не появится")
    elif tuple(det_out[name]["shape"]) != want:
        errors.append(f"выход {name}: форма {tuple(det_out[name]['shape'])}, нужна {want}")

# только встроенные операции: Flex-операции тянут весь TF в .apk, а в LiteRT без него не запустятся
try:
    from tensorflow.lite.python import analyzer
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyzer.ModelAnalyzer.analyze(model_content=blob)
    report = buf.getvalue()
    flex = sorted({line.strip()[:80] for line in report.splitlines() if "Flex" in line})
    n_ops = sum("Op#" in line for line in report.splitlines())
    print(f"операций в графе: {n_ops}, Flex: {len(flex)}")
    if n_ops == 0:
        warnings.append("анализатор не показал операций — Flex не проверен")
    if flex:
        errors.append("есть Flex-операции: " + "; ".join(flex)[:300])
except Exception as e:  # анализатор не обязателен
    warnings.append(f"анализатор операций не запустился: {e!r}"[:200])

if not errors:
    H, W = shape[1], shape[2]
    imgs = [np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR)) for p in chips] or \
           [np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)]
    for i, im in enumerate(imgs):
        o = runner(**{ins[0]: im[None].astype(dtype)})
        o = {k: np.asarray(v).reshape(-1) for k, v in o.items()}
        bad = []
        if "age" in o and not 0 <= o["age"][0] <= 116: bad.append(f"age {o['age'][0]:.1f} вне 0..116")
        for k in ("gender", "face"):
            if k in o and not 0 <= o[k][0] <= 1: bad.append(f"{k} {o[k][0]:.3f} вне 0..1")
        if "race" in o and abs(o["race"].sum() - 1) > 1e-3: bad.append(f"race в сумме {o['race'].sum():.3f}")
        if bad: errors.append(f"кроп {i}: " + ", ".join(bad))
        if i < 5:
            print(f"  {chips[i].split('/')[-1] if chips else 'шум'}: " + ", ".join(
                f"{k}={np.array2string(v, precision=2, separator=' ')}" for k, v in sorted(o.items())))
    print(f"прогнано кропов: {len(imgs)}")

for w in warnings: print("ВНИМАНИЕ:", w)
for e in errors: print("ОШИБКА:", e)
print("ГОДИТСЯ" if not errors else "НЕ ГОДИТСЯ")
sys.exit(1 if errors else 0)
