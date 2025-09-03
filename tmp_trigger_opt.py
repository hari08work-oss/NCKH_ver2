import requests, time
r = requests.post('http://127.0.0.1:5000/train', data={'optimize':'1','generations':'4','pop':'8'})
print('start resp', r.status_code, r.text)
for _ in range(20):
    time.sleep(1)
    s = requests.get('http://127.0.0.1:5000/train/status').json()
    print('status', s.get('running'), s.get('progress'), s.get('message'))
    if not s.get('running'):
        break
