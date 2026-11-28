"""Run inside the API container; isolates the smoke registry and queue from production."""
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pika

BASE_URL = 'http://127.0.0.1:18000'
TOKEN = os.environ['RETRAIN_OPERATOR_TOKEN']


def request(path, body=None, headers=None, operator=True):
    headers = dict(headers or {})
    if operator:
        headers['X-Operator-Token'] = TOKEN
    if isinstance(body, dict):
        headers['Content-Type'] = 'application/json'
        body = json.dumps(body).encode()
    with urlopen(Request(BASE_URL + path, body, headers), timeout=20) as response:
        return response.status, json.load(response)


def wait_for(check, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(1)
    raise TimeoutError('Retraining smoke check did not complete')


def obtain_health():
    try:
        return request('/api/health', operator=False)[1]
    except (HTTPError, URLError):
        return None


def stop(process):
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def test():
    queue = 'smoke.' + secrets.token_hex(12)
    with tempfile.TemporaryDirectory(prefix='smoke-retrain-') as tmp, ExitStack() as cleanup:
        env = dict(os.environ, RETRAIN_QUEUE=queue, STORAGE_DIR=tmp,
                   DASHBOARD_PUBLIC_JSON=f'{tmp}/active_dashboard.json')
        broker = pika.BlockingConnection(pika.URLParameters(env['RABBITMQ_URL']))
        cleanup.callback(broker.close)
        channel = broker.channel()
        channel.queue_declare(queue=queue, durable=True)
        cleanup.callback(channel.queue_delete, queue=queue)
        for args in (['-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '18000'],
                     ['-m', 'backend.worker']):
            process = subprocess.Popen([sys.executable, *args], env=env)
            cleanup.callback(stop, process)
        health = wait_for(obtain_health, 30)
        baseline = health['active_version_id']
        try:
            request('/api/retrain', {'version_id': baseline}, operator=False)
        except HTTPError as error:
            assert error.code in (401, 403), error.code
        else:
            raise AssertionError('Anonymous mutation succeeded')
        category_file = Path('/app/hackathon_cashback/categories.csv').read_bytes()
        boundary = 'smoke-' + secrets.token_hex(8)
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file_type"\r\n\r\n'
                f'categories\r\n--{boundary}\r\n'
                'Content-Disposition: form-data; name="file"; filename="categories.csv"\r\n'
                'Content-Type: text/csv\r\n\r\n').encode() + category_file + f'\r\n--{boundary}--\r\n'.encode()
        _, upload = request('/api/datasets/upload', body,
                            {'Content-Type': f'multipart/form-data; boundary={boundary}'})
        version = upload['version']['version_id']
        assert upload['fast_reopt_only']
        status, queued = request('/api/retrain', {'version_id': version, 'train_mode': 'fast'})
        assert status == 202
        job = queued['job']

        def completed():
            _, state = request('/api/jobs/' + job['job_id'], operator=False)
            if state['status'] == 'failed':
                raise RuntimeError(state.get('error'))
            return state if state['status'] == 'done' else None

        result = wait_for(completed, 100)
        _, history = request('/api/versions', operator=False)
        assert history['active_version_id'] == version
        status, dashboard = request('/api/dashboard', operator=False)
        assert status == 200 and dashboard['categories'] and dashboard['segments']
        request(f'/api/versions/{baseline}/activate', {})
        _, history = request('/api/versions', operator=False)
        assert history['active_version_id'] == baseline
        print(f'SMOKE-OK: upload → RabbitMQ → worker → {result["status"]} → active dashboard → restore baseline')


if __name__ == '__main__':
    test()
