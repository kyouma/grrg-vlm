"""JSONL input and result validation for text relabelling."""
import json
from pathlib import Path

from relabel_prompts import parse


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate JSON key: {key}')
        out[key] = value
    return out


def invalid_number(value):
    raise ValueError('JSON numbers must be finite')


def parse_record(line):
    return json.loads(line, object_pairs_hook=unique_object, parse_constant=invalid_number)


def study_key(record, n):
    if not isinstance(record, dict):
        raise ValueError(f'expected a study object at row {n}')
    sid = record.get('study_id')
    if isinstance(sid, bool) or not isinstance(sid, (str, int)) or not str(sid).strip():
        raise ValueError(f'invalid study ID at row {n}')
    return str(sid)


def records_by_study(path):
    records = {}
    with Path(path).open(encoding='utf-8') as stream:
        for n, line in enumerate(stream, 1):
            record = parse_record(line)
            sid = study_key(record, n)
            if sid in records:
                raise ValueError(f'duplicate study ID at row {n}')
            records[sid] = record
    if not records:
        raise ValueError('study file must contain records')
    return records


def validate_item(item, *, demonstration=False):
    image_id = item.get('image_id')
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError('input requires an image ID')
    for key in ('stems', 'target'):
        values = item.get(key)
        if not isinstance(values, list) or any(not isinstance(x, str) or not x.strip() for x in values):
            raise ValueError(f'invalid input {key}')
    if not item['stems'] or len(set(item['target'])) != len(item['target']):
        raise ValueError('input requires report stems and unique target labels')
    groups = item.get('groups')
    if not isinstance(groups, list):
        raise ValueError('input requires statement groups')
    for group in groups:
        if not isinstance(group, dict) or group.get('kind') not in ('finding', 'normal', 'diagnosis'):
            raise ValueError('invalid statement group')
        for key in ('labels', 'locs', 'diagnosis'):
            values = group.get(key)
            if not isinstance(values, list) or any(not isinstance(x, str) or not x.strip() for x in values):
                raise ValueError(f'invalid statement group {key}')
    if demonstration:
        gold = item.get('gold')
        if not isinstance(gold, list) or not gold:
            raise ValueError('demonstration requires gold findings')
        validate_result({'valid': True, 'findings': gold}, item)


def validate_result(record, item):
    if not isinstance(record.get('valid'), bool):
        raise ValueError('valid must be a boolean')
    if not record['valid']:
        return record
    findings = record.get('findings')
    if not isinstance(findings, list) or not findings:
        raise ValueError('valid result must contain findings')
    for finding in findings:
        if not isinstance(finding, dict):
            raise ValueError('finding must be an object')
        labels = finding.get('labels')
        if (not isinstance(labels, list) or any(not isinstance(x, str) or not x.strip() for x in labels)
                or not isinstance(finding.get('abnormal'), bool) or finding['abnormal'] != bool(labels)
                or any(not isinstance(finding.get(k), str) or not finding[k].strip() for k in ('es', 'en'))):
            raise ValueError('invalid finding labels, abnormal flag or text')
    normalized, errors = parse(json.dumps({'findings': findings}, ensure_ascii=False), item)
    if errors:
        raise ValueError('result does not match the input labels or finding format')
    return {**record, 'findings': normalized}
