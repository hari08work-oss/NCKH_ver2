"""Flask app: cung cấp giao diện web để khởi chạy huấn luyện (training) và suy
luận (inference). Tất cả chú thích và văn bản hiển thị bằng tiếng Việt.

Routes chính:
 - GET / -> trang chính
 - GET/POST /train -> giao diện khởi chạy training
 - GET /train/status -> trạng thái training (JSON)
 - GET /infer -> form upload ảnh + tùy chọn
 - POST /predict -> inference, trả về JSON chứa mask (base64) và meta
 - GET /health -> {'status':'ok'}
"""
from flask import Flask, request, jsonify, send_file, render_template
import os
from io import BytesIO
from PIL import Image
import time
import base64
import threading
from typing import Dict

from src.infer.predictor import Predictor
from src.train.runner import run_training
from src.train.runner import run_mfwoa_then_fulltrain
import json

# templates thực tế nằm ở thư mục project root: d:/demo_code/templates
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
# Khởi tạo Flask với static_folder trỏ tới thư mục project-level static
app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR, static_url_path='/static')
predictor = Predictor()

# Trạng thái training được lưu toàn cục (đơn giản cho demo)
TRAIN_STATUS: Dict = {'running': False, 'progress': 0.0, 'epoch': 0, 'message': ''}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/train', methods=['GET', 'POST'])
def train_page():
    # Giao diện đơn giản: form gửi dataset_path và epochs
    if request.method == 'GET':
        return render_template('train.html')

    data = request.form
    # Không lấy đường dẫn từ client nữa; dùng đường dẫn cố định dataset_split nằm trong project
    dataset = os.path.join(BASE_DIR, 'dataset_split')
    epochs = int(data.get('epochs', 5))
    batch_size = int(data.get('batch_size', 4) or 4)
    num_samples = int(data.get('num_samples', 0) or 0)

    if TRAIN_STATUS.get('running'):
        return jsonify({'error': 'Đang có tiến trình training chạy'}), 400

    # chạy training trong thread nền
    def target():
        TRAIN_STATUS.update({'running': True, 'progress': 0.0, 'epoch': 0, 'message': 'Bắt đầu'})

        def progress_cb(progress_dict):
            TRAIN_STATUS.update(progress_dict)

        try:
            # Nếu client yêu cầu optimize (MFWOA), gọi đường chạy tương ứng
            if str(data.get('optimize', '')).lower() in ('1', 'true', 'yes', 'on'):
                # tạo tasks đơn giản dựa trên dataset path (user có thể tùy chỉnh)
                tasks = [
                    {'name': os.path.basename(dataset.rstrip('/\\')) or 'dataset', 'data': dataset, 'train_budget': 6, 'full_epochs': 40}
                ]
                run_mfwoa_then_fulltrain(tasks, generations=int(data.get('generations', 12)), pop_size=int(data.get('pop', 24)), progress_callback=progress_cb)
            else:
                # truyền batch_size và num_samples cho runner (runner có thể ignore nếu không cần)
                run_training(dataset_path=dataset, epochs=epochs, batch_size=batch_size, num_samples=num_samples, progress_callback=progress_cb)
            TRAIN_STATUS.update({'message': 'Hoàn thành', 'running': False})
        except Exception as e:
            TRAIN_STATUS.update({'message': f'Lỗi: {e}', 'running': False})

    th = threading.Thread(target=target, daemon=True)
    th.start()
    return jsonify({'status': 'started'})


@app.route('/train/status', methods=['GET'])
def train_status():
    return jsonify(TRAIN_STATUS)


@app.route('/infer', methods=['GET'])
def infer_page():
    return render_template('infer.html')


@app.route('/predict', methods=['POST'])
def predict():
    # Nhận file ảnh (PNG/JPG) trong form-data với key 'file'
    if 'file' not in request.files:
        return jsonify({'error': 'Không tìm thấy file'}), 400
    f = request.files['file']
    img = Image.open(f.stream).convert('RGB')
    # --- đọc tham số suy luận từ form hoặc query string và gán vào ảnh ---
    def _parse_float(name, default):
        v = request.form.get(name)
        if v is None:
            v = request.args.get(name)
        if v is None or v == '':
            return default
        try:
            return float(v)
        except Exception:
            return default

    def _parse_int(name, default):
        return int(_parse_float(name, default))

    def _parse_bool(name, default):
        v = request.form.get(name)
        if v is None:
            v = request.args.get(name)
        if v is None or v == '':
            return default
        return str(v).lower() in ('1', 'true', 'yes', 'on')

    # giá trị mặc định tương ứng với predictor defaults
    img.threshold = _parse_float('threshold', 0.55)
    img.min_area = _parse_int('min_area', 64)
    img.nms_iou = _parse_float('nms_iou', 0.25)
    img.top_k = _parse_int('top_k', 3)
    img.use_roi = _parse_bool('use_roi', True)
    img.min_score = _parse_float('min_score', 0.12)
    # --- kết thúc parsing tham số ---
    # Nếu client gửi `task` (tên dataset/task), cố gắng load pipeline tốt nhất
    task_name = request.form.get('task') or request.args.get('task')
    preproc_cfg = None
    if task_name:
        try:
            bp_path = os.path.join('checkpoints', 'best_pipelines.json')
            if os.path.exists(bp_path):
                with open(bp_path, 'r', encoding='utf-8') as f:
                    bp = json.load(f)
                preproc_cfg = bp.get(task_name)
        except Exception:
            preproc_cfg = None

    start = time.time()
    # predictor now returns mask, meta, bright_img, overlay
    mask, meta, bright_img, overlay = predictor.predict_pil(img if preproc_cfg is None else img, preproc_cfg=preproc_cfg)
    duration = time.time() - start

    # Nếu client muốn JSON, trả base64 của PNG + meta
    if request.form.get('format') == 'json' or request.args.get('format') == 'json':
        # trả cả ảnh đã làm sáng (bright) và ảnh overlay (bbox)
        buf1 = BytesIO(); bright_img.save(buf1, format='PNG'); b1 = base64.b64encode(buf1.getvalue()).decode('ascii')
        buf2 = BytesIO(); overlay.save(buf2, format='PNG'); b2 = base64.b64encode(buf2.getvalue()).decode('ascii')
        buf3 = BytesIO(); mask.save(buf3, format='PNG'); b3 = base64.b64encode(buf3.getvalue()).decode('ascii')
        resp = {
            'infer_time': duration,
            'est_dice': meta.get('est_dice', None),
            'bright_png_b64': b1,
            'overlay_png_b64': b2,
            'mask_png_b64': b3,
            'detections': meta.get('detections', []),
            'diagnoses': meta.get('diagnoses', [])
        }
        return jsonify(resp)

    # Mặc định trả về file PNG
    buf = BytesIO()
    mask.save(buf, format='PNG')
    buf.seek(0)
    response = send_file(buf, mimetype='image/png')
    response.headers['X-Infer-Time'] = str(duration)
    response.headers['X-Estimate-Dice'] = str(meta.get('est_dice', 0.0))
    return response


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)

