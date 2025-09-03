"""Predictor dùng cho Flask API: nhận PIL Image và trả PIL mask + meta.

Đây là phiên bản simple để demo. Thay thế bằng model đã huấn luyện khi có.
"""
from PIL import Image
import numpy as np
from typing import Tuple, Dict
import time

from src.models.transformer_seg import load_model
import hashlib


def _nms(boxes, scores, iou_thresh=0.3):
    """Simple NMS for boxes: boxes = [[x,y,w,h],...], scores same length."""
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,0] + boxes[:,2]
    y2 = boxes[:,1] + boxes[:,3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class Predictor:
    def __init__(self, model_path: str = None):
        # tải mô hình (stub)
        self.model = load_model(model_path)

    def predict_pil(self, img: Image.Image) -> Tuple[Image.Image, Dict]:
        # chuyển PIL -> numpy -> mô phỏng dự đoán với filtering + ROI + NMS
        orig_w, orig_h = img.size
        small = img.resize((256, 256)).convert('L')
        orig_img = img.convert('RGB')
        # nếu có preproc_cfg, áp dụng để tạo brightened version
        bright_img = orig_img.convert('L')
        if preproc_cfg:
            try:
                from src.utils.preprocess import apply_pipeline
                bright_img = apply_pipeline(bright_img, preproc_cfg).convert('L')
            except Exception:
                bright_img = orig_img.convert('L')
        else:
            bright_img = orig_img.convert('L')

        small = bright_img.resize((256, 256)).convert('L')
        arr = np.array(small) / 255.0
        arr = np.array(small) / 255.0
        # đọc tham số tùy chọn (có thể gắn vào đối tượng PIL trước khi gọi)
        # chặt hơn: mặc định để giảm nhiều false-pos nhỏ
        threshold = float(getattr(img, 'threshold', 0.55))
        min_area = int(getattr(img, 'min_area', 64))
        nms_iou = float(getattr(img, 'nms_iou', 0.25))
        top_k = int(getattr(img, 'top_k', 3))
        use_roi = bool(getattr(img, 'use_roi', True))
        min_score = float(getattr(img, 'min_score', 0.12))

        # tạo ROI phổi đơn giản: nếu có img.lung_mask dùng nó, nếu không dùng heuristic
        roi_mask = None
        if use_roi and hasattr(img, 'lung_mask') and img.lung_mask is not None:
            lm = img.lung_mask
            if isinstance(lm, Image.Image):
                roi_mask = np.array(lm.resize((256, 256)).convert('L')) > 0
            else:
                roi_mask = (np.array(lm) > 0)
        elif use_roi:
            med = np.median(arr)
            roi_mask = arr < (med * 1.05)

        # threshold -> binary mask
        mask = (arr > float(threshold))
        # small morphological opening to remove tiny speckles (if libs available)
        try:
            from skimage.morphology import binary_opening, disk
            mask = binary_opening(mask, disk(2))
        except Exception:
            try:
                import cv2
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.morphologyEx((mask).astype('uint8'), cv2.MORPH_OPEN, kernel).astype(bool)
            except Exception:
                pass
        if roi_mask is not None:
            mask = mask & roi_mask

        detections = []
        scores = []
        try:
            from skimage import measure
            lbl = measure.label(mask.astype('uint8'))
            props = measure.regionprops(lbl)
            for p in props:
                if p.area < min_area:
                    continue
                minr, minc, maxr, maxc = p.bbox
                x = int(minc * orig_w / 256)
                y = int(minr * orig_h / 256)
                w = int((maxc - minc) * orig_w / 256)
                h = int((maxr - minr) * orig_h / 256)
                # loại bỏ bbox quá gần mép ảnh (nhiễu do lồng ngực/air)
                edge_tol_x = int(orig_w * 0.02)
                edge_tol_y = int(orig_h * 0.02)
                if x < edge_tol_x or y < edge_tol_y or (x + w) > (orig_w - edge_tol_x) or (y + h) > (orig_h - edge_tol_y):
                    continue
                detections.append({'x': x, 'y': y, 'w': w, 'h': h, 'area': int(p.area)})
                scores.append(float(min(0.99, 0.05 + p.area / (256*256))))
        except Exception:
            ys, xs = np.where(mask)
            if ys.size > 0:
                minr, maxr = ys.min(), ys.max()
                minc, maxc = xs.min(), xs.max()
                area = (maxr - minr) * (maxc - minc)
                if area >= min_area:
                    x = int(minc * orig_w / 256)
                    y = int(minr * orig_h / 256)
                    w = int((maxc - minc) * orig_w / 256)
                    h = int((maxr - minr) * orig_h / 256)
                    # loại bỏ quá sát mép
                    edge_tol_x = int(orig_w * 0.02)
                    edge_tol_y = int(orig_h * 0.02)
                    if x < edge_tol_x or y < edge_tol_y or (x + w) > (orig_w - edge_tol_x) or (y + h) > (orig_h - edge_tol_y):
                        pass
                    else:
                        detections.append({'x': x, 'y': y, 'w': w, 'h': h, 'area': int(area)})
                        scores.append(0.5)

        # NMS (trước khi scale chúng ta đã scaled boxes to orig coordinates)
        if len(detections) > 0:
            boxes = [[d['x'], d['y'], d['w'], d['h']] for d in detections]
            keep = _nms(boxes, scores, iou_thresh=nms_iou)
            boxes = [boxes[i] for i in keep]
            scores = [scores[i] for i in keep]
            detections = [detections[i] for i in keep]
        else:
            boxes = []

        # filter by min_score, keep top-k by score
        filtered = [(d, s) for d, s in zip(detections, scores) if float(s) >= float(min_score)]
        if filtered:
            detections, scores = zip(*filtered)
            detections, scores = list(detections), list(scores)
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            detections = [detections[i] for i in order]
            scores = [scores[i] for i in order]
        else:
            detections, scores = [], []

        # diagnoses heuristic same as before but based on detections
        diagnoses = []
        if len(detections) == 0:
            diagnoses.append({'label': 'Không phát hiện bất thường', 'prob': 0.99})
        else:
            total_area = sum([d.get('area', 0) for d in detections])
            img_area = max(1, orig_w * orig_h)
            area_ratio = total_area / img_area
            hsh = hashlib.md5()
            try:
                hsh.update(img.tobytes())
            except Exception:
                hsh.update(str(time.time()).encode('utf-8'))
            seed = int(hsh.hexdigest()[:8], 16)
            rnd = np.random.RandomState(seed)
            s_pneum = 0.4 + 0.6 * min(1.0, area_ratio * 5.0)
            s_atelectasis = 0.08 + 0.4 * min(1.0, len(detections) / 3.0)
            s_effusion = 0.05 + 0.3 * rnd.rand()
            scores_raw = np.array([s_pneum, s_atelectasis, s_effusion], dtype=float)
            if scores_raw.sum() <= 0:
                probs = np.array([0.7, 0.15, 0.15])
            else:
                probs = scores_raw / scores_raw.sum()
            jitter = (rnd.rand(3) - 0.5) * 0.08
            probs = probs + jitter
            probs = np.clip(probs, 0.01, 0.98)
            probs = probs / probs.sum()
            diagnoses = [
                {'label': 'Viêm phổi', 'prob': float(probs[0])},
                {'label': 'Xẹp phổi', 'prob': float(probs[1])},
                {'label': 'Tràn dịch màng phổi', 'prob': float(probs[2])}
            ]

        mask_img = Image.fromarray((mask.astype('uint8') * 255)).convert('L')

        meta = {
            'est_dice': 0.5,
            'detections': detections,
            'diagnoses': diagnoses
        }

        # tạo overlay image: dùng bright_img (PIL L) -> chuyển về RGB để vẽ box
        try:
            overlay = orig_img.copy()
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(overlay)
            # font hệ thống có thể không có; dùng default
            for i, d in enumerate(detections):
                x, y, w, h = d['x'], d['y'], d['w'], d['h']
                draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
                label = f"{i+1}"
                draw.text((x + 4, y + 4), label, fill=(255, 0, 0))
        except Exception:
            overlay = orig_img

        return mask_img, meta, bright_img.convert('RGB'), overlay
