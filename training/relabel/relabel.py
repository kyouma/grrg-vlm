#!/usr/bin/env python3
"""Generate PadChest text pseudo-labels through a local vLLM API."""
import argparse
import asyncio
from contextlib import contextmanager
import codecs
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlsplit

from relabel_io import parse_record, study_key, records_by_study, validate_item, validate_result
from relabel_prompts import SYSTEM, Cover, answer, parse, query, training_pool

SAMPLING = dict(temperature=0.7, top_p=0.8,
                extra_body={'top_k': 20, 'min_p': 0.0,
                            'chat_template_kwargs': {'enable_thinking': False}})


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--items', type=Path, required=True)
    p.add_argument('--fewshot-items', '--fewshot_items', type=Path, required=True)
    p.add_argument('--output', '--out', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--model', default='m', help='served model name')
    p.add_argument('--split', choices=['train', 'validation', 'test'])
    p.add_argument('--fewshot', type=int, default=16)
    p.add_argument('--attempts', type=int, default=3)
    p.add_argument('--concurrency', type=int, default=128)
    p.add_argument('--max-tokens', '--max_tokens', type=int, default=16384)
    p.add_argument('--timeout', type=float, default=3600)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--work-dir', type=Path, help='internal continuation cache')
    p.add_argument('--dry-run', action='store_true', help='validate inputs without API calls or file creation')
    args = p.parse_args(argv)
    for key in ('fewshot', 'attempts', 'concurrency', 'max_tokens'):
        if getattr(args, key) < 1:
            p.error(f'--{key.replace("_", "-")} must be positive')
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error('--timeout must be finite and positive')
    url = urlsplit(args.url)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password
            or url.query or url.fragment or not args.model.strip()):
        p.error('provide an API URL and a nonempty served model name')
    return args


def prepare(args):
    paths = (args.items.resolve(), args.fewshot_items.resolve())
    output = args.output.resolve()
    if args.output.is_symlink() or output in paths or output.suffix.lower() != '.jsonl':
        raise ValueError('output must be a separate JSONL file')
    if output.exists() and not args.resume:
        raise FileExistsError('output exists; use --resume with the same inputs and settings')
    if args.resume and not output.is_file():
        raise ValueError('--resume requires an existing result file')
    items = list(records_by_study(paths[0]).values())
    if args.split:
        items = [item for item in items if item.get('split') == args.split]
    if args.limit is not None:
        items = items[:args.limit]
    if not items:
        raise ValueError('selected input contains no studies')
    pool = training_pool(records_by_study(paths[1]).values())
    for item in items:
        validate_item(item)
    for item in pool:
        validate_item(item, demonstration=True)
    if len({item['image_id'] for item in items}) != len(items):
        raise ValueError('selected input contains duplicate image IDs')
    return items, pool


def messages(item, cover, count):
    result = [{'role': 'system', 'content': SYSTEM}]
    for example in cover(item, count):
        result += [{'role': 'user', 'content': query(example)},
                   {'role': 'assistant', 'content': answer(example)}]
    return result + [{'role': 'user', 'content': query(item)}]


def request_seed(study_id, attempt):
    return int(hashlib.md5(f'{study_id}|{attempt}'.encode()).hexdigest()[:8], 16)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_identity(args):
    here = Path(__file__).resolve().parent
    settings = {key: getattr(args, key) for key in ('url', 'model', 'split', 'fewshot', 'attempts', 'max_tokens', 'limit')}
    settings['sampling'] = SAMPLING
    settings['inputs'] = [file_digest(args.items), file_digest(args.fewshot_items)]
    settings['code'] = [file_digest(here / name) for name in ('relabel.py', 'relabel_io.py', 'relabel_prompts.py')]
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


@contextmanager
def work_lock(path):
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if stream.seek(0, 2) == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError('another process is using this output') from None
            try:
                yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise ValueError('another process is using this output') from None
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def incomplete_json_object(error):
    # Only prefixes of an object cut off at EOF are eligible for repair.
    if not error.doc.lstrip().startswith('{'):
        return False
    suffix = error.doc[error.pos:]
    if not suffix or error.msg.startswith('Unterminated string'):
        return True
    if error.msg == 'Expecting value':
        return suffix == '-' or any(word.startswith(suffix) for word in ('true', 'false', 'null'))
    if error.msg == r'Invalid \uXXXX escape':
        return suffix.startswith('u') and len(suffix) <= 5 and all(c in '0123456789abcdefABCDEF' for c in suffix[1:])
    return False


def existing_results(path, items):
    """Validate complete rows; describe any final write interrupted before its newline."""
    by_id = {str(item['study_id']): item for item in items}
    done = set()
    offset = 0
    with path.open('rb') as stream:
        for n, raw in enumerate(stream, 1):
            terminated = raw.endswith(b'\n')
            decoder = codecs.getincrementaldecoder('utf-8')()
            line = decoder.decode(raw, final=terminated)
            try:
                record = parse_record(line)
            except json.JSONDecodeError as error:
                if not terminated and incomplete_json_object(error):
                    return done, offset, False
                raise
            if decoder.getstate()[0]:
                raise ValueError(f'unexpected bytes after result at row {n}')
            sid = study_key(record, n)
            if sid in done:
                raise ValueError(f'duplicate study ID at row {n}')
            if sid not in by_id:
                raise ValueError('stored results contain studies outside the selected input')
            validate_result(record, by_id[sid])
            done.add(sid)
            offset += len(raw)
            if not terminated:
                return done, None, True
    return done, None, False


def resume_state(args, state, items):
    if not state.is_file() or json.loads(state.read_text(encoding='utf-8')) != {'identity': run_identity(args)}:
        raise ValueError('continuation requires the same inputs, code and request settings')
    return existing_results(args.output, items)


async def generate(items, pool, args, client, stream, *, progress=True):
    from openai import APIConnectionError
    cover = Cover(pool)
    queue = asyncio.Queue()
    for item in items:
        queue.put_nowait(item)
    stats = dict(processed=0, valid=0, rejected=0, failed=0, tokens=0)
    started = time.monotonic()

    def report():
        elapsed = time.monotonic() - started
        eta = (f"{elapsed / stats['processed'] * (len(items) - stats['processed']):.1f}s"
               if stats['processed'] else 'pending')
        print(f"processed={stats['processed']}/{len(items)} valid={stats['valid']} "
              f"rejected={stats['rejected']} failed={stats['failed']} "
              f"elapsed={elapsed:.1f}s ETA={eta}", flush=True)

    async def heartbeat():
        while True:
            await asyncio.sleep(15)
            report()

    stopped = False

    async def worker():
        nonlocal stopped
        while not stopped and not queue.empty():
            item = queue.get_nowait()
            prompt = messages(item, cover, args.fewshot)
            findings, errors = None, ['pending']
            failed = False
            for attempt in range(args.attempts):
                try:
                    response = await client.chat.completions.create(
                        model=args.model, messages=prompt, max_tokens=args.max_tokens,
                        seed=request_seed(item['study_id'], attempt), **SAMPLING)
                    content = response.choices[0].message.content or ''
                except Exception as exc:
                    status = getattr(exc, 'status_code', None)
                    detail = type(exc).__name__
                    if isinstance(status, int):
                        detail += f' (HTTP {status})'
                    if not (isinstance(exc, (APIConnectionError, ConnectionError, TimeoutError))
                            or status in (408, 409, 429) or isinstance(status, int) and 500 <= status < 600):
                        stopped = True
                        raise ValueError(f'API request stopped: {detail}') from None
                    print(f'Temporary API failure: {detail}', file=sys.stderr)
                    failed = True
                    break
                findings, errors = parse(content, item)
                usage = getattr(response, 'usage', None)
                stats['tokens'] += getattr(usage, 'completion_tokens', 0) or 0
                if not errors:
                    break
            if failed:
                stats['failed'] += 1
            else:
                record = dict(study_id=item['study_id'], valid=not errors, findings=findings)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                stats['valid' if record['valid'] else 'rejected'] += 1
            stats['processed'] += 1
            if progress and (stats['processed'] % 25 == 0 or stats['processed'] == len(items)):
                report()

    reporter = asyncio.create_task(heartbeat()) if progress else None
    if progress:
        report()
    tasks = [asyncio.create_task(worker()) for _ in range(min(args.concurrency, len(items)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        if reporter is not None:
            tasks.append(reporter)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return stats


async def call_api(items, pool, args, stream):
    from openai import AsyncOpenAI
    # SDK debug traces include the complete prompt and response headers.
    for name in ('openai', 'httpx', 'httpcore'):
        logging.getLogger(name).setLevel(logging.WARNING)
    async with AsyncOpenAI(base_url=args.url, api_key='none', timeout=args.timeout, max_retries=2) as client:
        return await generate(items, pool, args, client, stream)


def main(argv=None):
    args = arguments(argv)
    items, pool = prepare(args)
    output = args.output.resolve()
    lock_dir = output.parent / '.relabel-cache'
    work = (args.work_dir or lock_dir).resolve()
    key = hashlib.sha256(os.path.normcase(str(output)).encode()).hexdigest()
    state = work / (key + '.json')
    if args.dry_run:
        done = resume_state(args, state, items)[0] if args.resume else set()
        print(f'studies={len(items)} demonstrations={len(pool)} pending={len(items)-len(done)}')
        return 0
    lock_dir.mkdir(parents=True, exist_ok=True)
    with work_lock(lock_dir / (key + '.lock')):
        if args.resume:
            done, truncate_to, needs_newline = resume_state(args, state, items)
            if truncate_to is not None or needs_newline:
                with output.open('r+b') as repair:
                    if truncate_to is not None:
                        repair.truncate(truncate_to)
                    else:
                        repair.seek(0, 2)
                        repair.write(b'\n')
                    repair.flush()
                    os.fsync(repair.fileno())
        else:
            identity = run_identity(args)
            work.mkdir(parents=True, exist_ok=True)
            done = set()
        pending = [item for item in items if str(item['study_id']) not in done]
        if args.resume and not pending:
            print('All selected studies already have results.')
            return 0
        with output.open('a' if args.resume else 'x', encoding='utf-8', newline='\n') as stream:
            if not args.resume:
                temporary = state.with_suffix('.tmp')
                temporary.write_text(json.dumps({'identity': identity}), encoding='utf-8')
                temporary.replace(state)
            stats = asyncio.run(call_api(pending, pool, args, stream))
        if stats['failed']:
            print('Some requests failed; continue with --resume.', file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f'Error: {error}', file=sys.stderr)
        raise SystemExit(2)
