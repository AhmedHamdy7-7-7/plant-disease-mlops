"""Exercise the native app on a known validation image."""
import csv, hashlib, sys
from zipfile import ZipFile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from src.application.model_provider import provide, FIELD, FINAL, FIELD_PROFILES
from src.application.image_validation import decode
from src.application.inference import predict
from src.application.explanations import gradcam

torch.set_num_threads(4)
with (FINAL/'evidence/v2_mobilenetv2_validation/predictions.csv').open() as f:
    row=next(csv.DictReader(f))
with ZipFile(FIELD/'field_8286529_final_seed42/validation.zip') as z:
    raw=z.read(row['path'])
assert hashlib.sha256(raw).hexdigest()==row['sha256']
(FIELD/'stage6/demo.jpg').write_bytes(raw)
image=decode(raw,'demo.jpg')
for role in FIELD_PROFILES:
    ref=None
    for device,mode in [('cpu','checkpoint'),('cpu','registry'),('cuda','registry')]:
        model=provide(role,device,mode)
        result=predict(image,model)
        if ref is None:
            ref=result.probabilities
        np.testing.assert_allclose(result.probabilities,ref,atol=.001)
        if role=='v2_champion':
            np.testing.assert_allclose(ref,[float(row[f'p{i}']) for i in range(3)],atol=.001)
        cam=gradcam(image,model,result.index)
        assert np.isfinite(cam).all() and cam.shape==(224,224) and cam.max()>0
        print(role,device,mode,result.label,result.probabilities,cam.max())
