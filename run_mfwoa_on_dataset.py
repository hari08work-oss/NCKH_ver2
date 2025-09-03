"""Small runner to detect dataset_split subfolders and run MFWOA (quick).

Assumptions:
 - dataset_split/ contains subfolders, one per disease/task, each with train.csv and val.csv.
 - This script runs a short MFWOA search (generations=4,pop=8) to keep runtime small.

Outputs:
 - prints progress to stdout
 - runner will save best pipelines to checkpoints/best_pipelines.json
"""
import os
import json
from pprint import pprint

from src.train.runner import run_mfwoa_then_fulltrain

ROOT = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(ROOT, 'dataset_split')

if not os.path.exists(DATASET_DIR):
    print('No dataset_split found at', DATASET_DIR)
    print('Please put your dataset_split directory in the repo root with per-disease subfolders.')
    raise SystemExit(1)

items = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
if not items:
    # maybe dataset_split itself contains train.csv/val.csv
    if os.path.exists(os.path.join(DATASET_DIR, 'train.csv')) or os.path.exists(os.path.join(DATASET_DIR, 'manifest.csv')):
        tasks = [{'name': os.path.basename(DATASET_DIR), 'data': DATASET_DIR, 'train_budget': 4, 'full_epochs': 0}]
    else:
        print('No subfolders or train.csv found in dataset_split; aborting')
        raise SystemExit(1)
else:
    tasks = []
    for d in items:
        dpath = os.path.join(DATASET_DIR, d)
        tasks.append({'name': d, 'data': dpath, 'train_budget': 4, 'full_epochs': 0})

print('Detected tasks:')
for t in tasks:
    print(' -', t['name'], '->', t['data'])

# small run to keep it quick
GENERATIONS = 4
POP = 8


def progress_cb(d):
    stage = d.get('stage', 'run')
    gen = d.get('generation')
    prog = d.get('progress')
    task = d.get('task')
    msg = d.get('message')
    if gen is not None:
        print(f'[gen {gen}] {task} {prog:.3f} - {msg}')
    else:
        print(f'[{stage}] {task or ""} {prog or 0:.3f} - {msg}')

print('Starting MFWOA (small): gens=%d pop=%d' % (GENERATIONS, POP))
res = run_mfwoa_then_fulltrain(tasks, generations=GENERATIONS, pop_size=POP, progress_callback=progress_cb)
print('\nMFWOA finished. Result summary:')
print(json.dumps(res.get('summary_metrics', {}), indent=2, ensure_ascii=False))
print('\nBest pipelines saved to checkpoints/best_pipelines.json (if created)')

bp = os.path.join('checkpoints', 'best_pipelines.json')
if os.path.exists(bp):
    print('\nContent of best_pipelines.json:')
    with open(bp, 'r', encoding='utf-8') as f:
        print(f.read())
else:
    print('\nNo best_pipelines.json generated')
