#!/usr/bin/env python3
"""Generate synthetic fixtures, not a medical study or a model prediction."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=str(Path(__file__).resolve().parent / 'generated'))
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    names = ['image.png', 'answers.json', 'translations.json', 'findings.json', 'overview.jpg', 'overview.json']
    if any((root / n).exists() for n in names):
        raise SystemExit('Refusing to overwrite existing example files; choose another --output directory')
    image = Image.new('L', (320, 256))
    draw = ImageDraw.Draw(image)
    for y in range(256):
        draw.line((0, y, 319, y), fill=y)
    draw.ellipse((50, 40, 130, 210), fill=70)
    draw.ellipse((180, 40, 270, 210), fill=110)
    draw.text((8, 8), 'SYNTHETIC', fill=255)
    image.save(root / 'image.png')
    eff = {'label': 'Right pleural effusion', 'box_2d': [600, 70, 900, 400]}
    heart = {'label': 'Cardiomegaly', 'box_2d': [350, 300, 800, 800]}
    scol = {'label': 'Scoliosis'}
    other = {'label': 'Unspecified chronic change', 'box_2d': [100, 100, 300, 400]}
    aorta = {'label': 'Aortic elongation', 'box_2d': [100, 450, 350, 620]}
    enc = lambda objects: '```json' + json.dumps(objects) + '```'
    samples = [enc([eff, scol] + ([heart] if i < 2 else []) + ([other] if i < 3 else []) + ([aorta] if i < 8 else [])) for i in range(16)]
    answers = {'greedy': enc([eff, heart, scol, other]), 'samples': samples}
    def f(i, text, cats, region, side, zone, support, boxes):
        return dict(id=f'd{i}', text_en=text, kind='category' if cats else 'other', categories=cats,
                    localization=dict(region=region, side=side, zone=zone), support=support, boxes=boxes)
    fs = [f(1, 'Right pleural effusion.', ['pleural_effusion'], 'pleura', 'right', 'lower', 1.0, [[22, 160, 128, 256]]),
          f(2, 'Cardiomegaly.', ['cardiomegaly'], 'heart', None, None, 0.125, [[96, 80, 256, 224]]),
          f(3, 'Scoliosis.', ['scoliosis'], 'spine', None, None, 1.0, []),
          f(4, 'Unspecified chronic change.', [], 'chest', 'right', None, 0.188, [[32, 0, 128, 64]]),
          f(5, 'Aortic elongation.', ['aortic_elongation'], 'aorta', None, None, 0.5, [[144, 0, 198, 80]])]
    translations = dict(zip([x['text_en'] for x in fs], ['Плевральный выпот справа.', 'Кардиомегалия.', 'Сколиоз.', 'Хронические изменения.', 'Удлинение аорты.']))
    out = image.convert('RGB')
    dr = ImageDraw.Draw(out)
    for finding in (fs[0], fs[4]):
        for b in finding['boxes']:
            dr.rectangle(b, outline='red', width=2)
            dr.text((b[0] + 2, max(0, b[1] - 12)), finding['id'], fill='red')
    out.save(root / 'overview.jpg', quality=90)
    v = dict(id='overview', path='overview.jpg', image_size=[320, 256], element_ids=[x['id'] for x in fs], displayed_element_ids=['d1', 'd5'])
    for name, value in [('answers.json', answers), ('translations.json', translations), ('findings.json', {'image_size': [320, 256], 'findings': fs}), ('overview.json', v)]:
        (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(root)


if __name__ == '__main__':
    main()
