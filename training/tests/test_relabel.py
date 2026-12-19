"""Synthetic CPU tests for the text-generation client and server launcher."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELABEL = ROOT / 'relabel'
sys.path.insert(0, str(RELABEL))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, RELABEL / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLIENT = load('text_generation_client_test', 'relabel.py')
SERVER = load('text_generation_server_test', 'serve.py')


def item(sid, split=None):
    result = dict(study_id=sid, image_id=f'{sid}.png', stems=['cardiomegali'], target=['cardiomegaly'],
                  groups=[dict(kind='finding', labels=['cardiomegaly'], locs=[], diagnosis=[])])
    if split is not None:
        result.update(split=split, gold=[dict(labels=['cardiomegaly'], abnormal=True,
                                             es='Cardiomegalia.', en='Cardiomegaly.')])
    return result


def valid_content():
    return json.dumps(dict(findings=[dict(labels=['cardiomegaly'], es='Cardiomegalia.', en='Cardiomegaly.')]))


def dump(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


@pytest.fixture
def case(tmp_path):
    inputs, pool, output = tmp_path / 'items.jsonl', tmp_path / 'pool.jsonl', tmp_path / 'result.jsonl'
    dump(inputs, [item('query-1'), item('query-2')])
    dump(pool, [item(str(i), 'train') for i in range(18)] + [item('val', 'validation'), item('test', 'test')])
    argv = ['--items', str(inputs), '--fewshot-items', str(pool), '--output', str(output), '--concurrency', '1']
    return argv, inputs, pool, output


class FakeClient:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []
        self.active = self.peak = 0
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(.001)
            response = self.replies.pop(0) if self.replies else valid_content()
            if isinstance(response, Exception):
                raise response
            return NS(choices=[NS(message=NS(content=response))], usage=NS(completion_tokens=10))
        finally:
            self.active -= 1


def test_dry_run_has_no_side_effects(case, monkeypatch, capsys):
    argv, inputs, pool, output = case
    async def forbidden(*args):
        raise AssertionError('API must not be called')
    monkeypatch.setattr(CLIENT, 'call_api', forbidden)
    assert CLIENT.main(argv + ['--dry-run']) == 0
    assert 'studies=2 demonstrations=18 pending=2' in capsys.readouterr().out
    assert not output.exists() and not (output.parent / '.relabel-cache').exists()


def test_request_format_retry_seeds_and_minimal_output(case):
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv + ['--limit', '1'])
    items, examples = CLIENT.prepare(args)
    fake = FakeClient(['not JSON', valid_content()])
    with output.open('w', encoding='utf-8') as stream:
        stats = asyncio.run(CLIENT.generate(items, examples, args, fake, stream, progress=False))
    assert stats['valid'] == 1 and len(fake.calls) == 2
    for attempt, call in enumerate(fake.calls):
        assert call['seed'] == CLIENT.request_seed(items[0]['study_id'], attempt)
        assert call['temperature'] == .7 and call['top_p'] == .8 and call['max_tokens'] == 16384
        assert call['extra_body'] == dict(top_k=20, min_p=0.0, chat_template_kwargs={'enable_thinking': False})
        assert len(call['messages']) == 34 and call['messages'][0]['content'] == CLIENT.SYSTEM
        assert call['messages'] == CLIENT.messages(items[0], CLIENT.Cover(examples), 16)
    record = json.loads(output.read_text(encoding='utf-8'))
    assert set(record) == {'study_id', 'valid', 'findings'} and record['valid'] is True
    assert {p.name for p in output.parent.iterdir()} == {'items.jsonl', 'pool.jsonl', 'result.jsonl'}


def test_invalid_responses_are_rejected_after_attempts(case):
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv + ['--limit', '1'])
    items, examples = CLIENT.prepare(args)
    fake = FakeClient(['invalid'] * 3)
    with output.open('w', encoding='utf-8') as stream:
        stats = asyncio.run(CLIENT.generate(items, examples, args, fake, stream, progress=False))
    assert stats['rejected'] == 1 and len(fake.calls) == 3
    assert json.loads(output.read_text())['valid'] is False


def test_http_failures_remain_pending_and_resume(case, monkeypatch):
    argv, inputs, pool, output = case
    fake = FakeClient([valid_content(), ConnectionError('simulated unavailable server')])
    async def call_api(items, examples, args, stream):
        return await CLIENT.generate(items, examples, args, fake, stream, progress=False)
    monkeypatch.setattr(CLIENT, 'call_api', call_api)
    assert CLIENT.main(argv) == 2
    records = list(map(json.loads, output.read_text(encoding='utf-8').splitlines()))
    assert len(records) == 1
    assert CLIENT.main(argv + ['--resume', '--concurrency', '2']) == 0
    records = list(map(json.loads, output.read_text(encoding='utf-8').splitlines()))
    assert {r['study_id'] for r in records} == {'query-1', 'query-2'} and len(records) == 2
    assert len(fake.calls) == 3
    assert CLIENT.main(argv + ['--resume']) == 0 and len(fake.calls) == 3


def test_resume_rejects_changed_settings_or_inputs(case, monkeypatch):
    argv, inputs, pool, output = case
    fake = FakeClient()
    async def call_api(items, examples, args, stream):
        return await CLIENT.generate(items, examples, args, fake, stream, progress=False)
    monkeypatch.setattr(CLIENT, 'call_api', call_api)
    assert CLIENT.main(argv) == 0
    before = output.read_bytes()
    for extra in ([], ['--dry-run']):
        with pytest.raises(ValueError, match='same inputs'):
            CLIENT.main(argv + ['--resume', '--max-tokens', '100'] + extra)
    inputs.write_text(inputs.read_text().replace('cardiomegali', 'cardiomegal'), encoding='utf-8')
    with pytest.raises(ValueError, match='same inputs'):
        CLIENT.main(argv + ['--resume'])
    assert output.read_bytes() == before
    with pytest.raises(FileExistsError):
        CLIENT.main(argv)


def test_existing_results_reject_duplicates_and_foreign_studies(case):
    argv, inputs, pool, output = case
    items, examples = CLIENT.prepare(CLIENT.arguments(argv))
    record = dict(study_id='query-1', valid=False, findings=None)
    dump(output, [record, record])
    with pytest.raises(ValueError, match='duplicate'):
        CLIENT.existing_results(output, items)
    dump(output, [{**record, 'study_id': 'other'}])
    with pytest.raises(ValueError, match='outside'):
        CLIENT.existing_results(output, items)


def test_bounded_concurrency(case):
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv + ['--concurrency', '2'])
    items, examples = CLIENT.prepare(args)
    fake = FakeClient()
    with output.open('w', encoding='utf-8') as stream:
        stats = asyncio.run(CLIENT.generate(items, examples, args, fake, stream, progress=False))
    assert stats['processed'] == 2 and fake.peak == 2


def test_output_cannot_replace_input(case):
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv)
    args.output = inputs
    with pytest.raises(ValueError, match='separate'):
        CLIENT.prepare(args)


def test_exclusive_output_lock(tmp_path):
    lock = tmp_path / 'run.lock'
    with CLIENT.work_lock(lock):
        with pytest.raises(ValueError, match='another process'):
            with CLIENT.work_lock(lock):
                raise AssertionError('lock should be exclusive')
    with CLIENT.work_lock(lock):
        pass


def test_sdk_request_via_in_memory_transport(case):
    import openai
    import httpx
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv + ['--limit', '1'])
    items, examples = CLIENT.prepare(args)
    captured = []
    def respond(request):
        body = json.loads(request.content)
        captured.append(body)
        assert request.url.path == '/v1/chat/completions'
        return httpx.Response(200, json=dict(id='synthetic', object='chat.completion', created=0, model='m',
            choices=[dict(index=0, finish_reason='stop', message=dict(role='assistant', content=valid_content()))],
            usage=dict(prompt_tokens=10, completion_tokens=10, total_tokens=20)))
    async def run(stream):
        async with openai.AsyncOpenAI(base_url=args.url, api_key='none', max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))) as client:
            return await CLIENT.generate(items, examples, args, client, stream, progress=False)
    with output.open('w', encoding='utf-8') as stream:
        stats = asyncio.run(run(stream))
    assert stats['valid'] == 1 and len(captured) == 1
    assert captured[0]['chat_template_kwargs'] == {'enable_thinking': False}
    assert captured[0]['top_k'] == 20 and captured[0]['min_p'] == 0.0


def server_args(tmp_path):
    model = tmp_path / 'model'; model.mkdir(); (model / 'config.json').write_text('{}')
    return NS(model=model, gpus='0,1', port=8000, max_model_len=32768,
              gpu_memory_utilization=.9, image=SERVER.DEFAULT_IMAGE, name='synthetic-server')


def test_server_command_and_dry_run(tmp_path, monkeypatch):
    args = server_args(tmp_path)
    cmd = SERVER.command(args)
    assert cmd[cmd.index('--gpus') + 1] == '"device=0,1"'
    assert cmd[cmd.index('--publish') + 1] == '127.0.0.1:8000:8000'
    assert cmd[cmd.index('--tensor-parallel-size') + 1] == '2'
    assert cmd[cmd.index('--max-model-len') + 1] == '32768'
    def forbidden(*args, **kwargs):
        raise AssertionError('dry-run must not invoke a process')
    monkeypatch.setattr(SERVER.subprocess, 'run', forbidden)
    monkeypatch.setattr(SERVER.subprocess, 'check_output', forbidden)
    assert SERVER.main(['--model', str(args.model), '--gpus', '0,1', '--dry-run']) == 0


@pytest.mark.parametrize('gpus', ['0,0', '0,00', '-1', 'a', '0,'])
def test_server_rejects_invalid_gpu_list(tmp_path, gpus):
    args = server_args(tmp_path); args.gpus = gpus
    with pytest.raises(ValueError):
        SERVER.command(args)


def test_server_checks_selected_gpus(monkeypatch):
    monkeypatch.setattr(SERVER.subprocess, 'check_output', lambda *a, **k: '0, 0, 0\n1, 2000, 0\n')
    SERVER.check_gpus('0')
    with pytest.raises(ValueError, match='busy'):
        SERVER.check_gpus('0,1')
    with pytest.raises(ValueError, match='not found'):
        SERVER.check_gpus('2')


def test_progress_reports_counts_without_input_text(case, capsys):
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv)
    items, examples = CLIENT.prepare(args)
    with output.open('w', encoding='utf-8') as stream:
        stats = asyncio.run(CLIENT.generate(items, examples, args, FakeClient(), stream))
    log = capsys.readouterr().out
    assert stats['valid'] == 2 and 'processed=2/2' in log and 'elapsed=' in log and 'ETA=' in log
    assert 'query-1' not in log and 'cardiomegali' not in log


def test_duplicate_images_fail_before_generation(case):
    argv, inputs, pool, output = case
    rows = [item('one'), item('two')]
    rows[1]['image_id'] = rows[0]['image_id']
    dump(inputs, rows)
    with pytest.raises(ValueError, match='duplicate image'):
        CLIENT.main(argv + ['--dry-run'])
    assert not output.exists()


def test_fewshot_mixed_study_ids_exclude_query_from_both_searches(case):
    from relabel_prompts import knn_fewshot
    argv, inputs, pool, output = case
    dump(inputs, [item(1)])
    dump(pool, [item(sid, 'train') for sid in ('1', 10, '12', 2)])
    (query,), demos = CLIENT.prepare(CLIENT.arguments(argv))
    for selected in (CLIENT.Cover(demos)(query), knn_fewshot(query, demos)):
        assert [x['study_id'] for x in selected].count('1') == 0
        assert {x['study_id'] for x in selected} == {10, '12', 2}
    assert query['study_id'] == 1
    for ids in ((2, 10), ('10', '2')):
        assert [x['study_id'] for x in knn_fewshot(query, [item(k, 'train') for k in ids])] == list(ids)


@pytest.fixture
def generated_case(case, monkeypatch):
    argv, inputs, pool, output = case
    fake = FakeClient(['not JSON'] * 3)
    async def api(items, examples, args, stream):
        return await CLIENT.generate(items, examples, args, fake, stream, progress=False)
    monkeypatch.setattr(CLIENT, 'call_api', api)
    assert CLIENT.main(argv) == 0
    return argv, output, fake


@pytest.mark.parametrize('tail', [b'{"study_id": "cut', b'{"valid": fa', b'{"text":"\xc3', b''])
def test_resume_only_repairs_interrupted_last_write(generated_case, tail):
    argv, output, fake = generated_case
    first, _ = output.read_bytes().splitlines()
    assert json.loads(first)['valid'] is False
    interrupted = first + (b'\n' + tail if tail else b'')
    output.write_bytes(interrupted)
    assert CLIENT.main(argv + ['--resume', '--dry-run']) == 0
    assert output.read_bytes() == interrupted
    requests = len(fake.calls)
    assert CLIENT.main(argv + ['--resume']) == 0
    assert len(fake.calls) == requests + 1
    kept, added = output.read_bytes().splitlines()
    assert kept == first and json.loads(added)['study_id'] == 'query-2'


@pytest.mark.parametrize('corruption', ['duplicate', 'middle', 'terminated', 'invalid_tail', 'schema'])
def test_resume_refuses_corruption_without_edit(generated_case, corruption):
    argv, output, fake = generated_case
    first, last = output.read_bytes().splitlines()
    damaged = {'duplicate': first+b'\n'+first, 'middle': b'{"broken":\n'+last,
               'terminated': first+b'\n{"cut":\n', 'invalid_tail': first+b'\n{"a":oops',
               'schema': first+b'\n{}'}[corruption]
    output.write_bytes(damaged)
    for extra in ([], ['--dry-run']):
        with pytest.raises(ValueError):
            CLIENT.main(argv + ['--resume'] + extra)
        assert output.read_bytes() == damaged


def test_resume_lock_independent_of_cache(generated_case):
    import shutil
    argv, output, fake = generated_case
    cache = output.parent/'.relabel-cache'
    alternate = output.parent/'alternate'
    with pytest.raises(ValueError, match='same inputs'):
        CLIENT.main(argv + ['--resume', '--dry-run', '--work-dir', str(alternate)])
    assert not alternate.exists()
    alternate.mkdir()
    state, = cache.glob('*.json')
    shutil.copyfile(state, alternate/state.name)
    lock, = cache.glob('*.lock')
    with CLIENT.work_lock(lock):
        with pytest.raises(ValueError, match='another process'):
            CLIENT.main(argv + ['--resume', '--work-dir', str(alternate)])


@pytest.mark.parametrize('status', [400, 401, 403, 404, 422, 429, 503])
def test_api_error_diagnostics_and_queue(case, capsys, status):
    import httpx
    import openai
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv)
    items, examples = CLIENT.prepare(args)
    calls = []
    def respond(request):
        calls.append(status)
        return httpx.Response(status, json={'error': {'message': 'sensitive mock body'}})
    async def run(stream):
        async with openai.AsyncOpenAI(base_url=args.url, api_key='synthetic-key', max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))) as client:
            return await CLIENT.generate(items, examples, args, client, stream, progress=False)
    with output.open('w') as stream:
        if status in (429, 503):
            assert asyncio.run(run(stream))['failed'] == len(items)
            assert calls == [status]*len(items)
            detail = capsys.readouterr().err
        else:
            with pytest.raises(ValueError, match='API request stopped') as error:
                asyncio.run(run(stream))
            assert calls == [status]
            detail = str(error.value) + capsys.readouterr().err
    assert f'HTTP {status}' in detail
    assert not any(term in detail for term in ('synthetic-key', 'sensitive mock body', 'cardiomegali'))
    assert output.read_bytes() == b''


def test_interrupted_result_at_every_byte_boundary(tmp_path):
    row = dict(study_id=-3, valid=False, findings=[{'es': 'x\u0001\u001b ñ', 'en': '"test"'}])
    encoded = json.dumps(row, ensure_ascii=False).encode('utf-8')
    path = tmp_path/'result.jsonl'
    for i in range(1, len(encoded)):
        path.write_bytes(encoded[:i])
        assert CLIENT.existing_results(path, [item(-3)]) == (set(), 0, False)
    path.write_bytes(encoded)
    assert CLIENT.existing_results(path, [item(-3)]) == ({'-3'}, None, True)


def test_api_client_suppresses_sdk_debug_bodies(case, monkeypatch, caplog):
    import httpx
    import logging
    import openai
    argv, inputs, pool, output = case
    args = CLIENT.arguments(argv + ['--limit', '1'])
    items, examples = CLIENT.prepare(args)
    constructor = openai.AsyncOpenAI
    def mock_client(**kwargs):
        def reject(request):
            return httpx.Response(400, json={'error': {'message': 'sensitive mock body'}})
        return constructor(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject)))
    monkeypatch.setattr(openai, 'AsyncOpenAI', mock_client)
    for name in ('openai', 'httpx', 'httpcore'):
        caplog.set_level(logging.DEBUG, logger=name)
    with output.open('w') as stream, pytest.raises(ValueError, match='HTTP 400'):
        asyncio.run(CLIENT.call_api(items, examples, args, stream))
    assert 'sensitive mock body' not in caplog.text and 'cardiomegali' not in caplog.text
