import numpy as np
from PIL import Image, ImageChops, ImageEnhance

def inspect_image(original, generated):
    a=np.asarray(original.convert("RGB").resize((256,256)), dtype=np.float32)
    b=np.asarray(generated.convert("RGB").resize((256,256)), dtype=np.float32)
    diff=np.abs(a-b).mean(axis=2)
    changed=float((diff>12).mean()*100)
    # Heuristic threshold only; not a trained or certified quality model.
    score=min(99.0, 50.0 + changed*2.0)
    return {"status":"Defect simulated" if changed>0.5 else "No visible change",
            "change_percent":changed, "score":score}
