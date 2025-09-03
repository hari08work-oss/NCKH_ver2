from PIL import Image
import numpy as np
from src.infer.predictor import Predictor


def test_predictor_returns_mask():
    p = Predictor()
    img = Image.new('RGB', (64, 64), color='white')
    mask, meta = p.predict_pil(img)
    assert mask.size == (256, 256)
    assert 'est_dice' in meta
