# optimizer_mfwoa.py
from typing import Callable, List, Dict, Any, Tuple
import math, random, time

# -----------------------------
# 1) Unified encoding [0,1]^D
# -----------------------------
def clip01(x): 
    return max(0.0, min(1.0, x))

def encode_random(D: int):
    return [random.random() for _ in range(D)]

def decode_y_to_cfg(y: List[float], space: Dict[str, Any]) -> Dict[str, Any]:
    """
    Giải mã y in [0,1]^D -> dict hyperparams theo 'space' (liệt kê dưới).
    Kiểu: space = {
      'lr': ('log_uniform', 1e-5, 5e-3),
      'weight_decay': ('log_uniform', 1e-6, 1e-3),
      'batch_size': ('int', 4, 16),
      'embed_dim': ('int', 48, 128),
      'heads': ('int', 3, 8),
      'patch': ('choice', [16, 32]),
      'window': ('choice', [7, 8]),
      'skip_fusion': ('choice', ['concat', 'add']),
      'dice_w': ('float', 0.5, 1.5),
      'bce_w': ('float', 0.0, 1.0),
      'threshold': ('float', 0.3, 0.7),
    }
    """
    out, i = {}, 0
    for k, spec in space.items():
        typ = spec[0]
        if typ == 'log_uniform':
            lo, hi = spec[1], spec[2]
            val = math.exp(math.log(lo) + y[i] * (math.log(hi) - math.log(lo)))
            out[k] = float(val); i += 1
        elif typ == 'float':
            lo, hi = spec[1], spec[2]
            out[k] = float(lo + y[i]*(hi-lo)); i += 1
        elif typ == 'int':
            lo, hi = spec[1], spec[2]
            out[k] = int(round(lo + y[i]*(hi-lo))); i += 1
        elif typ == 'choice':
            choices = spec[1]
            idx = min(int(y[i]*len(choices)), len(choices)-1)
            out[k] = choices[idx]; i += 1
        else:
            raise ValueError(f'Unknown spec {typ}')
    return out

def space_dim(space: Dict[str, Any]) -> int:
    D = 0
    for spec in space.values():
        if spec[0] in ('log_uniform', 'float', 'int', 'choice'):
            D += 1
    return D

# --------------------------------------
# 2) WOA + liên-nhiệm vụ (MFWOA-style)
# --------------------------------------
class Individual:
    def __init__(self, y, task_id):
        self.y = y[:]               # toạ độ trong [0,1]^D (không gian thống nhất)
        self.task_id = task_id      # skill factor
        self.fitness = -1.0         # Dice (càng cao càng tốt)

def sbx_blend(p1, p2, eta=10.0):
    # SBX nhẹ nhàng trong [0,1]
    child = []
    for a, b in zip(p1, p2):
        if random.random() < 0.5:
            beta = (2*random.random())**(1.0/(eta+1))
        else:
            beta = (1/(2*(1-random.random())))**(1.0/(eta+1))
        c1 = clip01(0.5 * ((1+beta)*a + (1-beta)*b))
        child.append(c1)
    return child

def gaussian_mutation(y, sigma=0.05):
    return [clip01(v + random.gauss(0, sigma)) for v in y]

def inter_task_distance_step(y, best_other, alpha=0.2):
    # cập nhật có thêm "khoảng cách xuyên nhiệm vụ" để khai thác thông tin chéo
    return [clip01(v + alpha*(bo - v)) for v, bo in zip(y, best_other)]

def woa_update(y, y_best, a):
    # WOA basic encircling/spiral (đơn giản hoá cho [0,1]^D)
    A = [2*a*random.random() - a for _ in y]   # |A|<1 -> khai thác
    C = [2*random.random() for _ in y]
    if random.random() < 0.5:
        # encircling
        D = [abs(Ci*yb - yi) for yi, yb, Ci in zip(y, y_best, C)]
        return [clip01(yb - Ai*d) for yb, Ai, d in zip(y_best, A, D)]
    else:
        # spiral
        b, l = 1.0, (random.random()*2-1)
        return [clip01((d*math.exp(b*l)*math.cos(2*math.pi*l))+yb) 
                for d, yb in zip([abs(yb-yi) for yi, yb in zip(y, y_best)], y_best)]

# --------------------------------------
# 3) Hàm chạy MFWOA
# --------------------------------------
def run_mfwoa(
    tasks: List[Dict[str, Any]],
    search_space: Dict[str, Any],
    evaluate_fn: Callable[[Dict[str, Any], Dict[str, Any]], float],
    generations: int = 20,
    pop_size: int = 24,
    rmp_init: float = 0.3,
    progress_callback: Callable = None
) -> Dict[str, Any]:
    """
    tasks: list các task, mỗi task: {'name':..., 'data':..., 'train_budget':...}
    search_space: dict mô tả không gian hyperparams (xem decode_y_to_cfg)
    evaluate_fn(cfg, task) -> float: trả về Dice_val (0..1) sau huấn luyện ngắn hạn
    trả về: {'per_task_best': {task_name: (best_cfg, best_score)}, 'logs': ...}
    """
    if progress_callback is None:
        progress_callback = lambda d: None

    D = space_dim(search_space)
    population = []
    for i in range(pop_size):
        task_id = i % len(tasks)
        population.append(Individual(encode_random(D), task_id))

    per_task_best = {task['name']: (-1.0, None, None) for task in tasks}  # (score, cfg, y)
    rmp = rmp_init
    total_evals = generations * pop_size
    eval_count = 0

    for g in range(1, generations+1):
        a = 2 - 2*(g-1)/(generations-1 if generations>1 else 1)  # tham số WOA giảm dần

        # 1) Đánh giá
        for ind in population:
            cfg = decode_y_to_cfg(ind.y, search_space)
            score = evaluate_fn(cfg, tasks[ind.task_id])   # Dice_val
            ind.fitness = score
            # lưu best theo task
            tname = tasks[ind.task_id]['name']
            best_score, _, _ = per_task_best[tname]
            if score > best_score:
                per_task_best[tname] = (score, cfg, ind.y[:])

            eval_count += 1
            progress_callback({
                'running': True,
                'stage': 'evolve',
                'generation': g,
                'progress': eval_count/total_evals,
                'message': f'Gen {g}/{generations} - eval {eval_count}/{total_evals} - {tname}: Dice={score:.4f}'
            })

        # 2) Xác định best toàn quần thể theo từng task
        best_y_per_task = {}
        for t in tasks:
            tname = t['name']
            # lấy y tốt nhất từ population của task đó
            ys = [ind for ind in population if tasks[ind.task_id]['name']==tname]
            if ys:
                best_local = max(ys, key=lambda z: z.fitness)
                best_y_per_task[tname] = best_local.y[:]
            else:
                best_y_per_task[tname] = per_task_best[tname][2]  # y đã lưu

        # 3) Tạo thế hệ mới (WOA + chia sẻ liên-nhiệm vụ + SBX/Mutation)
        new_pop = []
        for ind in population:
            y = ind.y[:]
            tname = tasks[ind.task_id]['name']
            y_best_task = best_y_per_task[tname] if best_y_per_task[tname] is not None else y

            # Bước WOA
            y1 = woa_update(y, y_best_task, a)

            # Chia sẻ liên-nhiệm vụ có điều kiện (rmp)
            if random.random() < rmp:
                # chọn 1 task khác, kéo về best của task kia (distance term)
                others = [tn for tn in best_y_per_task.keys() if tn != tname and best_y_per_task[tn] is not None]
                if others:
                    other_t = random.choice(others)
                    y2 = inter_task_distance_step(y1, best_y_per_task[other_t], alpha=0.2)
                else:
                    y2 = y1[:]
                # SBX + Gaussian để giữ đa dạng
                y3 = sbx_blend(y2, y_best_task)
                y_new = gaussian_mutation(y3, sigma=0.03)
            else:
                y_new = y1

            child = Individual(y_new, ind.task_id)
            new_pop.append(child)

        population = new_pop

        # 4) Thích nghi rmp: nếu gen này có % cá thể cải thiện cao → tăng rmp, ngược lại giảm
        improved = sum(1 for t in tasks if per_task_best[t['name']][0] >= 0.0)  # proxy đơn giản
        ratio = improved / max(1, len(tasks))
        if ratio > 0.6: rmp = min(0.9, rmp + 0.05)
        if ratio < 0.3: rmp = max(0.05, rmp - 0.05)

    progress_callback({'running': False, 'progress': 1.0, 'message': 'MFWOA hoàn thành'})
    # Trả về best theo từng task
    return {
        'per_task_best': {k: {'dice': v[0], 'cfg': v[1]} for k, v in per_task_best.items()},
        'rmp_final': rmp
    }
