"""1단계-a: AI-Hub 원천 zip에서 초4 응답과 문항 정보를 뽑아 CSV로 저장한다.

표준 라이브러리만 사용한다.

사용법:
    py -I code/01_extract.py "<데이터 폴더>" data

출력 (data/):
    g4_items.csv        item, test, tag, semester, unit, a_prov, b_prov, c_prov
                        (_prov는 AI-Hub 제공 모수: 참고용으로만 씀)
    g4_train_resp.csv   learner, item, correct, time   (Train 학생)
    g4_valid_resp.csv   learner, item, correct, time   (Validation 학생)

원본 데이터와 이 CSV는 재배포하지 않는다(GitHub 업로드 금지).
"""
import csv
import json
import os
import sys
import zipfile


def dec(name):
    """zip 안 파일명은 cp949가 cp437로 잘못 읽힌 상태라 되돌린다."""
    try:
        return name.encode('cp437').decode('cp949')
    except Exception:
        return name


def load_units(kg_path):
    """지식체계에서 지식태그 -> (학기, 대단원)."""
    kg = json.load(open(kg_path, encoding='utf-8-sig'))
    out = {}
    for edge in kg.values():
        for key in ('fromConcept', 'toConcept'):
            c = edge[key]
            out[str(c['id'])] = (c['semester'], c['chapter']['name'].split(' > ')[0])
    return out


def scan(zip_path, grade_prefix='4'):
    """zip에서 해당 학년의 문항 IRT와 응답을 읽는다."""
    z = zipfile.ZipFile(zip_path)
    items, resp = {}, []
    for zi in z.infolist():
        p = dec(zi.filename).split('/')
        if len(p) < 4 or not p[0].startswith(grade_prefix) or not p[-1].endswith('.json'):
            continue
        kind = p[2][:2]
        if kind == '2_':
            d = json.loads(z.read(zi).decode('utf-8-sig'))
            items[d['assessmentItemID']] = d
        elif kind == '1_':
            d = json.loads(z.read(zi).decode('utf-8-sig'))
            resp.append((d['learnerID'], d['assessmentItemID'],
                         int(d['answerCode']), d['Timestamp']))
    return items, resp


def main():
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    units = load_units(os.path.join(
        data_dir, '수학지식체계 데이터셋', '[라벨]수학 지식체계 데이터 세트_210611.json'))

    tr_items, tr_resp = scan(os.path.join(data_dir, 'Training', '[원천]성취수준데이터셋_train.zip'))
    va_items, va_resp = scan(os.path.join(data_dir, 'Validation', '[원천]성취수준데이터셋_valid.zip'))

    with open(os.path.join(out_dir, 'g4_items.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['item', 'test', 'tag', 'semester', 'unit', 'a_prov', 'b_prov', 'c_prov'])
        for iid in sorted(tr_items):
            d = tr_items[iid]
            tag = str(d['knowledgeTag'])
            sem, unit = units.get(tag, ('', ''))
            w.writerow([iid, d['testID'], tag, sem, unit,
                        d['discriminationLevel'], d['difficultyLevel'], d['guessLevel']])

    for name, resp in (('g4_train_resp.csv', tr_resp), ('g4_valid_resp.csv', va_resp)):
        resp.sort()
        with open(os.path.join(out_dir, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['learner', 'item', 'correct', 'time'])
            w.writerows(resp)

    # 간단 요약
    tr_l = {r[0] for r in tr_resp}
    va_l = {r[0] for r in va_resp}
    print(f'items: train {len(tr_items)}, valid {len(va_items)}, same set {set(tr_items) == set(va_items)}')
    print(f'train: learners {len(tr_l)}, responses {len(tr_resp)}')
    print(f'valid: learners {len(va_l)}, responses {len(va_resp)}')
    print(f'learner overlap: {len(tr_l & va_l)}')


if __name__ == '__main__':
    main()
