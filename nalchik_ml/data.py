from pathlib import Path
import collections
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
import numpy as np

SHEET = 'обработанное (2)'
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
FIELDS = ['Бал', 'Ком', 'Бал+', 'Ком+']
CATS = ['side', 'material']
NUMS = ['floor', 'height', 'year', 'apartments', 'relative_floor', 'h_position', 'row_index']
FEATURES = NUMS + CATS


def worksheet_path(archive, sheet_name):
    workbook = ET.fromstring(archive.read('xl/workbook.xml'))
    rels = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
    targets = {r.attrib['Id']: r.attrib['Target'] for r in rels}
    for sheet in workbook.iter(f'{NS}sheet'):
        if sheet.get('name') == sheet_name:
            target = targets[sheet.get(f'{REL}id')]
            return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl', target))
    raise ValueError(f'Worksheet not found: {sheet_name}')


def colnum(address):
    c = re.search('[A-Z]+', address).group(0)
    v = 0
    for s in c:
        v = v * 26 + ord(s) - 64
    return v - 1


def parse_sheet(path, sheet_name=SHEET):
    # Read only the chosen sheet; the source workbook is large.
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read('xl/sharedStrings.xml'))
        shared = [''.join((t.text or '' for t in entry.iter(f'{NS}t'))) for entry in root.findall(f'{NS}si')]
        with z.open(worksheet_path(z, sheet_name)) as stream:
            for _, element in ET.iterparse(stream, events=('end',)):
                if element.tag != f'{NS}row':
                    continue
                parsed = {}
                for node in element.findall(f'{NS}c'):
                    v = node.find(f'{NS}v')
                    inline = node.find(f'{NS}is')
                    if v is not None and v.text is not None:
                        val = shared[int(v.text)] if node.get('t') == 's' else v.text
                    elif inline is not None:
                        val = ''.join((t.text or '' for t in inline.iter(f'{NS}t')))
                    else:
                        continue
                    parsed[colnum(node.get('r'))] = val
                element.clear()
                if parsed:
                    yield parsed


def tofloat(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return float('nan')


def boolean(v):
    return tofloat(v) == 1.0


def normalize_material(s):
    t = str(s or '').lower()
    if 'кирп' in t and 'панел' in t:
        return 'панельно-кирпичный'
    if 'панел' in t:
        return 'панельный'
    if 'кирп' in t:
        return 'кирпичный'
    if 'блоч' in t:
        return 'блочный'
    return 'прочее/неизвестно'


def read_workbook(path, sheet_name=SHEET):
    if not Path(path).is_file():
        raise FileNotFoundError("Private XLSX is required. See data/README.md.")
    it = iter(parse_sheet(path, sheet_name))
    heading = next(it)
    colmap = {i: v.strip() for i, v in heading.items()}
    required = {'Улица', 'Дом', 'Сторона', 'Ряд_окон', 'Этаж', 'Этажность', 'Тип', 'Год постройки', 'Кол-во квартир', 'ЛК', 'К', 'Состояние', 'Без', 'Сам', 'Бок', 'Верт', *FIELDS}
    missing = required - set(colmap.values())
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    rows = []
    for rec in it:
        d = {name: rec.get(i) for i, name in colmap.items()}
        if not (d.get('Улица') and d.get('Дом') and d.get('Сторона')):
            continue
        if not (np.isfinite(tofloat(d.get('Этаж'))) and np.isfinite(tofloat(d.get('Ряд_окон')))):
            continue
        d['_group'] = str(d['Улица']).strip().lower() + '|' + str(d['Дом']).strip().lower()
        d['_facade'] = d['_group'] + '|' + str(d['Сторона']).strip().lower()
        rows.append(d)
    return rows


def audit(rows):
    n = len(rows)
    p = {t: sum((boolean(r.get(t)) for r in rows)) for t in FIELDS}
    modified = [any((boolean(r.get(t)) for t in FIELDS)) for r in rows]
    dupl = collections.Counter(((r['_group'], r['Сторона'], r['Ряд_окон'], r['Этаж']) for r in rows))
    sides = collections.Counter((r['Сторона'] for r in rows))
    bad_contact = sum((boolean(r.get('Без')) and any((boolean(r.get(t)) for t in ['Сам', 'Бок', 'Верт'])) for r in rows))
    no_contact = sum((m and (not any((boolean(r.get(t)) for t in ['Без', 'Сам', 'Бок', 'Верт']))) for m, r in zip(modified, rows)))
    return dict(n_cells=n, n_modified=sum(modified), modified_share=sum(modified) / n, form_counts=p, form_records=sum(p.values()), n_building_address_groups=len(set((r['_group'] for r in rows))), n_stair_cells=sum((boolean(r.get('ЛК')) for r in rows)), duplicated_positions_excess=sum((v - 1 for v in dupl.values())), repeated_position_keys=sum((v > 1 for v in dupl.values())), n_conflicting_contact_codes=bad_contact, n_modified_without_contact_code=no_contact, side_counts=sides, condition_counts=collections.Counter((str(r.get('Состояние')) for r in rows)), material_counts=collections.Counter((normalize_material(r.get('Тип')) for r in rows)))


def build_features(rows):
    max_row = {}
    for r in rows:
        row = tofloat(r.get('Ряд_окон'))
        if row > 0:
            max_row[r['_facade']] = max(max_row.get(r['_facade'], 0), row)
    records = []
    for r in rows:
        if boolean(r.get('ЛК')):
            continue
        height = tofloat(r.get('Этажность'))
        floor = tofloat(r.get('Этаж'))
        year = tofloat(r.get('Год постройки'))
        idx = tofloat(r.get('Ряд_окон'))
        mx = max_row.get(r['_facade'], float('nan'))
        # Horizontal position: 0 at the edge, 1 at the center.
        if np.isfinite(idx) and mx > 1 and (idx > 0):
            hp = 2 * min((idx - 1) / (mx - 1), (mx - idx) / (mx - 1))
        else:
            hp = float('nan')
        data = dict(group=r['_group'], side=str(r['Сторона']), material=normalize_material(r.get('Тип')), floor=floor, height=height, year=year, apartments=tofloat(r.get('Кол-во квартир')), relative_floor=floor / height if np.isfinite(height) and height > 0 else float('nan'), h_position=hp, row_index=idx, y=int(any((boolean(r.get(t)) for t in FIELDS))), y_room=int(boolean(r.get('Ком')) or boolean(r.get('Ком+'))))
        records.append(data)
    return records


def xmat(records, indices=None):
    if indices is None:
        indices = range(len(records))
    return [[records[i][x] for x in FEATURES] for i in indices]
