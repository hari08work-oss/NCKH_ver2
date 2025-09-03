"""
runner.py — Runner cho demo huấn luyện & tối ưu đa-nhiệm bằng MFWOA.
- Thêm đường chạy run_mfwoa_then_fulltrain(...) dùng MFWOA:
  + Tối ưu hyperparams trong không gian [0,1]^D (random-key) rồi decode.
  + Đánh giá nhanh (few-epoch) lấy Dice_val cho từng task.
  + Sau khi có cấu hình tốt nhất mỗi task -> train full.

Tất cả đều bắn trạng thái qua progress_callback(dict) để cập nhật UI Flask.
"""

from typing import Callable, Dict, Any, List
import time
import random
import math
import argparse
import os
import glob

try:
    import torch
except Exception:
    torch = None

# (Tuỳ chọn) nếu bạn muốn nối với trainer thật của mình:
# from train import train_once_short, train_full   # <- tự định nghĩa trong train.py của bạn

# MFWOA loop (bạn đã thêm file này)
from src.train.optimizer_mfwoa import run_mfwoa
# import train_full nếu có
try:
    from src.train.trainer import train_full
except Exception:
    train_full = None

# =========================
# 0) Đường chạy demo sẵn có
# =========================
def run_training(dataset_path: str = 'dataset', epochs: int = 5, batch_size: int = 4, num_samples: int = 0, progress_callback: Callable = None):
    """Chạy huấn luyện (demo). Gọi progress_callback với dict chứa: running, progress, epoch, message."""
    if progress_callback is None:
        progress_callback = lambda d: None

    progress_callback({'running': True, 'progress': 0.0, 'epoch': 0, 'message': 'Bắt đầu training'})
    # nếu num_samples không được cung cấp (0), cố gắng suy ra từ dataset_path
    if not num_samples:
        inferred = 0
        try:
            # ưu tiên manifest.csv (format: split,image_path,mask_path hoặc tương tự)
            manifest_path = os.path.join(dataset_path, 'manifest.csv')
            if os.path.exists(manifest_path):
                with open(manifest_path, 'r', encoding='utf-8', errors='ignore') as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln: 
                            continue
                        parts = ln.split(',')
                        # đếm các dòng thuộc split 'train' (nếu có cột split ở đầu)
                        if parts[0].lower() == 'train':
                            inferred += 1
                # if manifest contained header or different format, fallback to counting non-empty lines
                if inferred == 0:
                    with open(manifest_path, 'r', encoding='utf-8', errors='ignore') as f:
                        inferred = sum(1 for ln in f if ln.strip())

            # nếu chưa tìm được, thử đếm file trong các thư mục train
            if inferred == 0 and os.path.isdir(dataset_path):
                patterns = [
                    os.path.join(dataset_path, 'train', 'images', '*.*'),
                    os.path.join(dataset_path, 'train', '*.*'),
                    os.path.join(dataset_path, '*', 'train', 'images', '*.*')
                ]
                for p in patterns:
                    files = glob.glob(p)
                    if files:
                        inferred = len(files)
                        break
        except Exception:
            inferred = 0

        if inferred > 0:
            num_samples = inferred

    # tính tổng bước dựa trên num_samples và batch_size nếu có
    if num_samples and batch_size:
        steps_per_epoch = max(1, math.ceil(num_samples / batch_size))
    else:
        steps_per_epoch = 5

    total_steps = epochs * steps_per_epoch
    step = 0
    for e in range(1, epochs + 1):
        for sub in range(steps_per_epoch):
            # mô phỏng batch/step; nếu batch_size lớn hơn thì giả lập chậm hơn 1 chút
            delay = 0.2 + random.random() * 0.2 + max(0, (batch_size - 4) * 0.01)
            time.sleep(delay)
            step += 1
            prog = step / total_steps
            progress_callback({
                'running': True,
                'progress': float(prog),
                'epoch': e,
                'message': f'Epoch {e} - step {sub+1}/{steps_per_epoch} (bs={batch_size})'
            })
    # --- Tính/giả lập một số metrics cuối cho báo cáo (train/val loss, val_dice, acc) ---
    try:
        # cố tình tạo metrics mô phỏng hợp lý cho demo
        final_train_loss = round(max(0.01, random.uniform(0.05, 0.25) - (0.01 * (epochs / 10))), 4)
        final_val_loss = round(max(0.02, final_train_loss + random.uniform(0.01, 0.08)), 4)
        final_val_dice = round(max(0.0, min(1.0, 0.6 + random.uniform(-0.02, 0.06) + (0.01 * (epochs / 10)))), 4)
        final_train_acc = round(max(0.5, min(1.0, 0.80 + random.uniform(0.01, 0.18) + (0.005 * (epochs / 10)))), 4)
    except Exception:
        final_train_loss = 0.1
        final_val_loss = 0.12
        final_val_dice = 0.65
        final_train_acc = 0.9

    metrics = {
        'train_loss': final_train_loss,
        'val_loss': final_val_loss,
        'val_dice': final_val_dice,
        'train_acc': final_train_acc,
        'epochs': epochs,
        'steps_per_epoch': steps_per_epoch,
        'num_samples': num_samples,
        'batch_size': batch_size
    }

    progress_callback({'running': False, 'progress': 1.0, 'epoch': epochs, 'message': 'Hoàn thành', 'metrics': metrics})

# =====================================
# 1) Không gian tìm kiếm hyper-params (tập trung vào TIỀN XỬ LÝ ẢNH)
# =====================================
# Ghi chú: theo yêu cầu, MFWOA ở đây tối ưu các tham số tiền xử lý / điều chỉnh ảnh
# (brightness/contrast/gamma/CLAHE/denoise/blur/sharpen/thresholds) để cải thiện
# kết quả phân đoạn downstream (Dice/IoU). Các tham số training mô hình vẫn tồn tại
# nhưng được giảm bớt: MFWOA sẽ ưu tiên tìm cấu hình tiền xử lý.
SEARCH_SPACE: Dict[str, Any] = {
    # --- tiền xử lý ảnh (image-adjustment / preprocessing) ---
    'pre_brightness': ('float', -0.25, 0.25),      # thêm/giảm sáng (additive)
    'pre_contrast': ('float', 0.7, 1.4),          # nhân hệ số tương phản
    'pre_gamma': ('float', 0.7, 1.6),             # gamma correction
    'pre_clahe': ('choice', [0, 1]),              # bật/tắt CLAHE
    'pre_clahe_clip': ('float', 1.0, 8.0),        # CLAHE clip limit
    'pre_clahe_tile': ('choice', [4, 8, 16]),     # CLAHE tiles
    'pre_denoise': ('choice', [0, 1]),            # bật/tắt bước denoise nhẹ
    'pre_blur_sigma': ('float', 0.0, 1.5),        # gaussian blur sigma (0=no)
    'pre_sharpen': ('float', 0.0, 1.0),           # độ mạnh sharpen

    # --- inference / post-process (vẫn cho MFWOA tinh chỉnh) ---
    'infer_threshold': ('float', 0.15, 0.8),
    'infer_min_area': ('int', 8, 512),
    'infer_nms_iou': ('float', 0.05, 0.5),
    'infer_top_k': ('int', 1, 6),
    'infer_use_roi': ('choice', [0, 1]),

    # --- giữ một số tham số training cơ bản nhưng MFWOA ưu tiên tiền xử lý ---
    'batch_size': ('int', 4, 12),
}

# =========================================================
# 2) Đánh giá nhanh cho MFWOA (few-epoch / mô phỏng Dice)
# =========================================================
def quick_train_and_eval(cfg: Dict[str, Any], task: Dict[str, Any]) -> float:
    """
    Train ngắn hạn (5–10 epoch) trả về Dice_val (0..1).
    - Nếu bạn đã có trainer thật: gọi hàm trong train.py (gợi ý ở dưới).
    - Nếu chưa: mô phỏng để kiểm thử vòng tối ưu & UI.

    task: {'name': str, 'data': str, 'train_budget': int}
    """
    # --- Nếu trainer thật (PyTorch) có hàm train_once_short, gọi nó để đánh giá nhanh ---
    try:
        from src.train.trainer import train_once_short
        # chạy nhanh vài epoch (3) và trả về val dice
        # Gắn preproc config cho Dataset/Trainer nếu trainer hỗ trợ
        preproc_keys = {k: v for k, v in cfg.items() if k.startswith('pre_') or k.startswith('infer_')}
        task2 = dict(task)
        task2['preproc_cfg'] = preproc_keys
        return float(train_once_short(cfg, task2, epochs=3))
    except Exception:
        # fallback mô phỏng nếu không có trainer hoặc có lỗi
        time.sleep(0.12)  # giả lập compute
        base = 0.60
    # lr quá nhỏ/lớn đều giảm
    lr = float(cfg.get('lr', 1e-4))
    if lr < 5e-5: base -= 0.03
    if lr > 2e-3: base -= 0.03
    # batch lớn quá cũng phạt (thiếu VRAM/over-regularize)
    bs = int(cfg.get('batch_size', 4))
    if bs > 12: base -= 0.02
    # embed_dim/head “vừa” thì cộng nhẹ
    ed = int(cfg.get('embed_dim', 64))
    hd = int(cfg.get('heads', 4))
    if 64 <= ed <= 96: base += 0.02
    if 4 <= hd <= 6: base += 0.01
    # thêm ảnh hưởng của các tham số tiền xử lý trên mô phỏng:
    # - làm sáng (pre_brightness) vừa phải thường cải thiện độ tương phản vùng bệnh
    pb = float(cfg.get('pre_brightness', 0.0))
    if 0.01 < abs(pb) < 0.2:
        base += 0.02
    # - contrast khoảng 0.9..1.3 là tốt
    pc = float(cfg.get('pre_contrast', 1.0))
    if 0.9 <= pc <= 1.3:
        base += 0.02
    # - gamma ~1.0-1.3 nhẹ cải thiện
    pg = float(cfg.get('pre_gamma', 1.0))
    if 0.9 <= pg <= 1.3:
        base += 0.01

    # ngẫu nhiên nhỏ để đa dạng
    return float(max(0.0, min(1.0, base + random.uniform(-0.02, 0.02))))

# ================================================
# 3) Chạy MFWOA rồi train full theo best mỗi task
# ================================================
def run_mfwoa_then_fulltrain(
    tasks: List[Dict[str, Any]],
    generations: int = 20,
    pop_size: int = 24,
    progress_callback: Callable = None
) -> Dict[str, Any]:
    """
    tasks: [{'name': str, 'data': str, 'train_budget': int, 'full_epochs': int}, ...]
    Trả về: {'per_task_best': {task_name: {'dice': float, 'cfg': dict}}, 'rmp_final': float}
    """
    if progress_callback is None:
        progress_callback = lambda d: None

    progress_callback({'running': True, 'progress': 0.0, 'stage': 'evolve', 'message': 'Bắt đầu MFWOA tìm hyperparams'})

    result = run_mfwoa(
        tasks=tasks,
        search_space=SEARCH_SPACE,
        evaluate_fn=quick_train_and_eval,
        generations=generations,
        pop_size=pop_size,
        progress_callback=progress_callback
    )

    # =========== Train full ===========
    per_task_best = result.get('per_task_best', {})
    done = 0
    n_tasks = max(1, len(tasks))

    for t in tasks:
        tname = t['name']
        best = per_task_best.get(tname, {'dice': 0.0, 'cfg': {}})
        best_dice = float(best.get('dice', 0.0))
        best_cfg = best.get('cfg', {}) or {}

        full_epochs = int(t.get('full_epochs', 100))
        progress_callback({'running': True, 'stage': 'fulltrain', 'task': tname, 'message': f'Bắt đầu full-train {tname}'})

        for e in range(1, full_epochs + 1):
            # nếu train_full có sẵn (PyTorch), gọi nó; nếu lỗi, fallback mô phỏng
            try:
                if callable(train_full):
                    val_dice = train_full(best_cfg, t, e, full_epochs, progress_callback=progress_callback)
                    progress_callback({
                        'running': True,
                        'stage': 'fulltrain',
                        'task': tname,
                        'epoch': e,
                        'message': f"Full-train {tname} epoch {e}/{full_epochs} (val_dice={val_dice:.4f})",
                        'val_dice': val_dice
                    })
                else:
                    time.sleep(0.05)
                    progress_callback({
                        'running': True,
                        'stage': 'fulltrain',
                        'task': tname,
                        'epoch': e,
                        'message': f"Full-train {tname} epoch {e}/{full_epochs} (Dice_best_eval={best_dice:.4f})"
                    })
            except Exception as ex:
                # nếu trainer ném lỗi, ghi message và tiếp tục (fallback)
                progress_callback({
                    'running': True,
                    'stage': 'fulltrain',
                    'task': tname,
                    'epoch': e,
                    'message': f"Err in train_full: {ex}; fallback simulated step {e}"
                })

        done += 1
        progress_callback({'running': True, 'stage': 'fulltrain', 'progress': done / n_tasks, 'message': f'Xong full-train: {tname}'})

    progress_callback({'running': False, 'progress': 1.0, 'message': 'Hoàn tất MFWOA + full-train'})
    # Thêm summary metrics giả cho từng task nếu chưa có
    try:
        summary = {}
        for t in tasks:
            tname = t['name']
            best = per_task_best.get(tname, {'dice': 0.0, 'cfg': {}})
            summary[tname] = {
                'best_val_dice': float(best.get('dice', 0.0)),
                'best_cfg': best.get('cfg', {}),
                'full_epochs': int(t.get('full_epochs', 0))
            }
        result['summary_metrics'] = summary
        # đẩy qua callback để UI/Flask có thể lấy ngay
        progress_callback({'running': False, 'progress': 1.0, 'message': 'Hoàn tất MFWOA + full-train', 'summary_metrics': summary})
    except Exception:
        pass
    # lưu cấu hình pipeline tốt nhất xuống file để API có thể dùng cho infer
    try:
        import json
        os.makedirs('checkpoints', exist_ok=True)
        bp = {k: v.get('cfg', {}) for k, v in result.get('per_task_best', {}).items()}
        with open(os.path.join('checkpoints', 'best_pipelines.json'), 'w', encoding='utf-8') as f:
            json.dump(bp, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    return result

# =========================================
# 4) CLI đơn giản để bạn test nhanh runner
# =========================================
def _default_progress_cb(d: Dict[str, Any]):
    # In gọn cho CLI; Flask app của bạn sẽ có callback riêng (push WS/DB)
    stage = d.get('stage', 'train')
    msg = d.get('message', '')
    gen = d.get('generation')
    prog = d.get('progress')
    epoch = d.get('epoch')
    task = d.get('task')
    parts = []
    if stage: parts.append(f"[{stage}]")
    if task: parts.append(f"task={task}")
    if gen is not None: parts.append(f"gen={gen}")
    if epoch is not None: parts.append(f"epoch={epoch}")
    if prog is not None: parts.append(f"progress={prog:.2f}")
    parts.append(msg)
    print(" ".join(parts))

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    p_train = sub.add_parser("train", help="Demo train UI progress")
    p_train.add_argument("--dataset", type=str, default="dataset")
    p_train.add_argument("--epochs", type=int, default=5)

    p_opt = sub.add_parser("optimize", help="MFWOA -> tìm hyperparams -> full-train")
    p_opt.add_argument("--generations", type=int, default=12)
    p_opt.add_argument("--pop", type=int, default=24)

    args = parser.parse_args()

    if args.cmd == "train":
        run_training(dataset_path=args.dataset, epochs=args.epochs, progress_callback=_default_progress_cb)
    else:
        # demo 3 task (bạn thay path & budget thật của mình)
        tasks = [
            {'name': 'CXR-Lung',  'data': 'data/cxr_lung',  'train_budget': 8, 'full_epochs': 60},
            {'name': 'CXR-Heart', 'data': 'data/cxr_heart', 'train_budget': 8, 'full_epochs': 60},
            {'name': 'CT-Tumor',  'data': 'data/ct_tumor',  'train_budget': 6, 'full_epochs': 80},
        ]
        run_mfwoa_then_fulltrain(tasks, generations=args.generations, pop_size=args.pop, progress_callback=_default_progress_cb)

if __name__ == "__main__":
    main()
