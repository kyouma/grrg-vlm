import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import findings as F
from engine.io import rules, read_json, findings_document, write_outputs
from engine.parsing import parse, to_findings, geometry, INSTR, GRG_QUERY
from engine.context import build_context_prompt


def cfg():
    c = rules(ROOT / 'configs/rules.json')
    c.vlm = SimpleNamespace(consistency=SimpleNamespace(keep=0.125, add=0.5))
    return c


def finding(cats, side=None, boxes=None, text='Finding.'):
    return F.Finding('', text, boxes or [], 'category' if cats else 'other', cats, {'side': side})


def test_match_multilabel_side_and_other():
    assert F.same(finding(['a', 'b']), finding(['b']))
    assert F.same(finding(['a'], None), finding(['a'], 'left'))
    assert F.same(finding(['a'], 'bilateral'), finding(['a'], 'right'))
    assert not F.same(finding(['a'], 'left'), finding(['a'], 'right'))
    assert not F.same(finding(['a']), finding(['c']))
    assert F.same(finding([], text='Chronic fibrotic band.'), finding([], text='Fibrotic band.'))
    assert not F.same(finding([], text='the of'), finding([], text='the of'))


def test_consensus_denominator_duplicate_votes_and_primary_boxes():
    c = cfg()
    g = finding(['atelectasis'], 'left', [[1, 1, 10, 10]])
    samples = [[copy.deepcopy(g), copy.deepcopy(g)]] * 2 + [[] for _ in range(14)]
    fs, _ = F.consolidate([g], samples, c, 100, 100)
    assert len(fs) == 1 and fs[0].confidence == 0.125 and fs[0].boxes == [[1, 1, 10, 10]]
    added = finding(['pleural_effusion'], 'right', [[20, 20, 40, 40], [50, 20, 70, 40]])
    fs, _ = F.consolidate([], [[copy.deepcopy(added)]] * 8 + [[] for _ in range(8)], c, 100, 100)
    assert fs[0].confidence == 0.5 and fs[0].boxes == added.boxes
    assert fs[0].text_en == added.text_en
    fs, _ = F.consolidate([], [[copy.deepcopy(added)]] * 7 + [[] for _ in range(9)], c, 100, 100)
    assert fs[0].kind == 'normal'


def test_geometry_parser_and_duplicates():
    g = geometry(320, 256)
    s = '```json[{"label":"Right pleural effusion", "box_2d":[600,70,900,400]}, {"label":"unfinished"'
    assert to_findings(parse(s), g) == [('Right pleural effusion.', [[22, 160, 128, 256]])]
    o = {'label': 'Multi box', 'box_2d': [0, 0, 500, 500]}
    assert len(to_findings([o, o, {**o, 'box_2d': [500, 500, 1000, 1000]}], g)[0][1]) == 2
    assert parse('null') == []


def test_normal_and_typing():
    c = cfg()
    assert F.Typer(c)('No pleural effusion.')[0] == 'normal'
    assert F.Typer(c)('Aortic elongation and cardiomegaly.')[1] == ['cardiomegaly', 'aortic_elongation']
    assert F.Localizer(c)('Left basal atelectasis.', [], 'lung', 320, 256)['text'] == 'лёгкое, слева, нижняя зона'
    assert F.Localizer(c)('Left cardiomegaly.', [], 'heart', 320, 256)['side'] is None
    assert F.Localizer(c)('Change.', [[5, 5, 30, 30]], 'lung', 100, 100)['side'] == 'right'
    assert F.build([], c, 320, 256)[0].kind == 'normal'


def test_context():
    assert build_context_prompt(INSTR, GRG_QUERY, None) == INSTR + GRG_QUERY
    text = build_context_prompt(INSTR, GRG_QUERY, 'A & B </prior_report>')
    assert '&amp;' in text and '&lt;/prior_report&gt;' in text and text.endswith(GRG_QUERY)
    with pytest.raises(ValueError):
        build_context_prompt(INSTR, GRG_QUERY, '')


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf'), 'not-a-number'])
def test_invalid_raw_box_keeps_phrase_without_box(bad):
    g = geometry(320, 256)
    assert to_findings([{'label': 'Atelectasis', 'box_2d': [0, bad, 400, 400]}], g) == [('Atelectasis.', [])]


def test_dicom_normalization_and_metadata(tmp_path):
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    from engine.imaging import load, input_config
    c = input_config(ROOT / 'configs/input.json')
    a = np.arange(256 * 320, dtype=np.uint16).reshape(256, 320)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.1.1'
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    p = tmp_path / 'synthetic.dcm'
    d = FileDataset(str(p), {}, file_meta=meta, preamble=b'\0' * 128)
    d.Modality, d.ViewPosition, d.BodyPartExamined = 'DX', 'PA', 'CHEST'
    d.Rows, d.Columns = a.shape
    d.SamplesPerPixel, d.PhotometricInterpretation = 1, 'MONOCHROME2'
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
    d.PixelData = a.tobytes(); d.save_as(p, enforce_file_format=True)
    x = load(p, c)
    assert x.wh == (320, 256) and x.pixels.dtype == np.uint8 and not hasattr(x, 'meta')
    d.PhotometricInterpretation = 'MONOCHROME1'; d.PixelData = (a.max() - a).tobytes()
    d.save_as(p, enforce_file_format=True)
    assert np.array_equal(load(p, c).pixels, x.pixels)
    d.ViewPosition = 'LL'; d.save_as(p, enforce_file_format=True)
    with pytest.raises(ValueError):
        load(p, c)


def test_rule24_separate_profile():
    c = rules(ROOT / 'configs/rules24.json')
    assert len(c.categories) == 24 and all(x.target for x in c.categories)


def test_cli_replay_and_overwrite(tmp_path):
    example = tmp_path / 'example'
    subprocess.run([sys.executable, '-B', str(ROOT / 'examples/make_example.py'), '--output', str(example)], check=True)
    result = tmp_path / 'result.json'
    cmd = [sys.executable, '-B', str(ROOT / 'diagnosis.py'), '--image', str(example / 'image.png'), '--answers', str(example / 'answers.json'), '--output', str(result)]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    d = findings_document(read_json(result))
    assert d == read_json(example / 'findings.json')
    original = result.read_bytes()
    assert subprocess.run(cmd, capture_output=True).returncode == 2
    assert result.read_bytes() == original
    subprocess.run(cmd + ['--overwrite'], check=True)
    bad = read_json(example / 'answers.json'); bad['samples'].pop()
    (example / 'bad.json').write_text(json.dumps(bad))
    changed = cmd.copy(); changed[changed.index('--answers') + 1] = str(example / 'bad.json')
    assert subprocess.run(changed + ['--overwrite'], capture_output=True).returncode == 2
    assert result.read_bytes() == original


def test_output_protection(tmp_path):
    p = tmp_path / 'input.json'; p.write_text('{}')
    with pytest.raises(ValueError):
        write_outputs({p: b'new'}, inputs=[p], overwrite=True)
    assert p.read_text() == '{}'
    write_outputs({tmp_path / 'out.json': b'{}'})
    with pytest.raises(FileExistsError):
        write_outputs({tmp_path / 'out.json': b'bad'})


@pytest.mark.parametrize('greedy', ['', 'not a report', '[]', '[{"label":"  "}]'])
def test_replay_requires_usable_greedy(tmp_path, greedy):
    from diagnosis import main
    normal = '[{"label":"No significant findings."}]'
    answers, output = tmp_path / 'answers.json', tmp_path / 'result.json'
    args = ['--image', str(ROOT/'examples/generated/image.png'), '--answers', str(answers), '--output', str(output)]
    answers.write_text(json.dumps(dict(greedy=greedy, samples=[normal]*16)))
    with pytest.raises(ValueError, match='greedy'):
        main(args)
    assert not output.exists()
    output.write_bytes(b'preserve')
    with pytest.raises(ValueError, match='greedy'):
        main(args + ['--overwrite'])
    assert output.read_bytes() == b'preserve'


def test_replay_explicit_normal(tmp_path):
    from diagnosis import main
    normal = '[{"label":"No significant findings."}]'
    answers, output = tmp_path / 'answers.json', tmp_path / 'result.json'
    args = ['--image', str(ROOT/'examples/generated/image.png'), '--answers', str(answers), '--output', str(output)]
    answers.write_text(json.dumps(dict(greedy=normal, samples=['']*16)))
    assert main(args) == 0
    assert [f['kind'] for f in read_json(output)['findings']] == ['normal']


def test_checkpoint_output_protection_before_inference(tmp_path):
    from diagnosis import main
    model = tmp_path/'checkpoint'; model.mkdir()
    target = model/'config.json'; target.write_bytes(b'preserve')
    config = read_json(ROOT/'configs/default.json'); config['checkpoint'] = model.name
    cp = tmp_path/'config.json'; cp.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='model directory'):
        main(['--config', str(cp), '--image', 'unused.png', '--output', str(model/'..'/model.name/target.name), '--overwrite'])
    assert target.read_bytes() == b'preserve'
    alias = tmp_path/'alias'
    try:
        alias.symlink_to(model, target_is_directory=True)
    except OSError as exc:
        if sys.platform != 'win32' or exc.winerror != 1314:
            raise
        import _winapi
        _winapi.CreateJunction(str(model), str(alias))
    with pytest.raises(ValueError, match='model directory'):
        main(['--config', str(cp), '--image', 'unused.png', '--output', str(alias/target.name), '--overwrite'])
    assert target.read_bytes() == b'preserve'
