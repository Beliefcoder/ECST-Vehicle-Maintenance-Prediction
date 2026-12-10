import argparse
import json
import pickle
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
EXCEL_EPOCH = datetime(1899, 12, 30)


def _parse_shared_strings(zf):
    strings = []
    with zf.open('xl/sharedStrings.xml') as f:
        for _, elem in ET.iterparse(f, events=('end',)):
            if elem.tag == NS + 'si':
                strings.append(''.join(t.text or '' for t in elem.iter(NS + 't')))
                elem.clear()
    return strings


def _col_to_idx(ref):
    idx = 0
    for ch in ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord('A') + 1)
        else:
            break
    return idx - 1


def _resolve_sheet_paths(zf, target_sheets):
    wb = ET.fromstring(zf.read('xl/workbook.xml'))
    rels = ET.fromstring(zf.read('xl/_rels/workbook.xml.rels'))
    rel_map = {rel.attrib['Id']: rel.attrib['Target'] for rel in rels}
    rid_attr = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    sheet_to_path = {}
    for sheet in wb.findall(f'.//{NS}sheet'):
        target = rel_map[sheet.attrib[rid_attr]]
        if not target.startswith('xl/'):
            target = 'xl/' + target.lstrip('/')
        sheet_to_path[sheet.attrib['name']] = target
    return [(name, sheet_to_path[name]) for name in target_sheets]


def _parse_datetime(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return EXCEL_EPOCH + timedelta(days=float(s))
    except ValueError:
        for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%d/%m/%Y %H:%M'):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return None


def _normalize_customer_id(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def _iter_xlsx_rows(zf, sheet_path, shared_strings):
    header = None
    with zf.open(sheet_path) as f:
        for _, elem in ET.iterparse(f, events=('end',)):
            if elem.tag == NS + 'row':
                vals = [None] * 8
                for cell in elem:
                    ci = _col_to_idx(cell.attrib.get('r', ''))
                    if ci < 8:
                        t = cell.attrib.get('t')
                        v = cell.find(NS + 'v')
                        if v is not None and v.text is not None:
                            vals[ci] = shared_strings[int(v.text)] if t == 's' else v.text
                if header is None:
                    header = vals
                else:
                    yield vals
                elem.clear()


def main():
    parser = argparse.ArgumentParser(description='Build Online Retail II dataset tensors.')
    parser.add_argument('--raw', required=True, help='Path to online_retail_II.xlsx')
    parser.add_argument('--config', default='configs/online_retail_ii_qwen25.json')
    parser.add_argument('--output', default='data/online_retail_ii')
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    prep = cfg['data_prep']
    out_root = Path(args.output)

    product_re = re.compile(prep['product_stockcode_regex'])
    exclude_prefixes = tuple(p.upper() for p in prep['exclude_invoice_prefixes'])
    explicit_non_products = {c.upper() for c in prep['explicit_non_product_codes']}
    min_baskets = int(prep['min_baskets_per_customer'])
    split_seed = int(prep['split_seed'])

    counts = OrderedDict([
        ('raw_rows_total', 0),
        ('dropped_missing_key_fields', 0),
        ('dropped_cancelled_or_adjustment_invoice', 0),
        ('dropped_non_positive_quantity', 0),
        ('dropped_non_positive_price', 0),
        ('dropped_non_product_stockcode', 0),
        ('retained_valid_rows', 0),
    ])

    basket_dates = {}
    basket_items = defaultdict(list)
    basket_item_sets = defaultdict(set)
    cust_code_descs = defaultdict(lambda: defaultdict(Counter))

    with zipfile.ZipFile(args.raw) as zf:
        shared_strings = _parse_shared_strings(zf)
        for sheet_name, sheet_path in _resolve_sheet_paths(zf, prep['sheets']):
            for row in _iter_xlsx_rows(zf, sheet_path, shared_strings):
                counts['raw_rows_total'] += 1
                inv_raw, sc_raw, desc_raw, qty_raw, dt_raw, price_raw, cid_raw, _ = row
                inv = str(inv_raw).strip() if inv_raw is not None else ''
                sc = str(sc_raw).strip().upper() if sc_raw is not None else ''
                cid = _normalize_customer_id(cid_raw)
                dt = _parse_datetime(dt_raw)

                if not inv or not sc or cid is None or dt is None or qty_raw is None or price_raw is None:
                    counts['dropped_missing_key_fields'] += 1
                    continue
                if inv.upper().startswith(exclude_prefixes):
                    counts['dropped_cancelled_or_adjustment_invoice'] += 1
                    continue
                try:
                    qty, price = float(qty_raw), float(price_raw)
                except ValueError:
                    counts['dropped_missing_key_fields'] += 1
                    continue
                if qty <= 0:
                    counts['dropped_non_positive_quantity'] += 1
                    continue
                if price <= 0:
                    counts['dropped_non_positive_price'] += 1
                    continue
                if sc in explicit_non_products or not product_re.match(sc):
                    counts['dropped_non_product_stockcode'] += 1
                    continue

                counts['retained_valid_rows'] += 1
                bkey = (cid, inv)
                if bkey not in basket_dates or dt < basket_dates[bkey]:
                    basket_dates[bkey] = dt
                if sc not in basket_item_sets[bkey]:
                    basket_item_sets[bkey].add(sc)
                    basket_items[bkey].append(sc)
                desc = ' '.join(str(desc_raw).strip().split()) if desc_raw is not None else ''
                if desc:
                    cust_code_descs[cid][sc][desc] += 1

    customer_baskets = defaultdict(list)
    for (cid, inv), dt in basket_dates.items():
        if basket_items[(cid, inv)]:
            customer_baskets[cid].append((dt, inv))

    eligible = OrderedDict()
    for cid in sorted(customer_baskets):
        baskets = sorted(customer_baskets[cid], key=lambda item: (item[0], item[1]))
        if len(baskets) >= min_baskets:
            eligible[cid] = [inv for _, inv in baskets]

    identifiers = list(eligible)
    np.random.RandomState(split_seed).shuffle(identifiers)
    n_train = int(len(identifiers) * prep['split_ratios']['train'])
    n_valid = int(len(identifiers) * prep['split_ratios']['valid'])
    splits = {
        'train': identifiers[:n_train],
        'valid': identifiers[n_train:n_train + n_valid],
        'test': identifiers[n_train + n_valid:],
    }

    code_map = OrderedDict()
    train_descs = defaultdict(Counter)
    for cid in splits['train']:
        for inv in eligible[cid]:
            for sc in basket_items[(cid, inv)]:
                if sc not in code_map:
                    code_map[sc] = len(code_map)
        for sc, dc in cust_code_descs[cid].items():
            if sc in code_map:
                train_descs[sc].update(dc)

    code_to_part = OrderedDict()
    for sc in code_map:
        dc = train_descs.get(sc)
        code_to_part[sc] = sorted(dc.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if dc else sc

    vocab_size = len(code_map)
    max_history_len = max(len(b) - 1 for b in eligible.values())

    out_root.mkdir(parents=True, exist_ok=False)
    (out_root / 'encoded').mkdir()
    with (out_root / 'encoded/code_map.pkl').open('wb') as f:
        pickle.dump(code_map, f)
    with (out_root / 'encoded/pids.pkl').open('wb') as f:
        pickle.dump({f'{k}_pids': v for k, v in splits.items()}, f)
    (out_root / 'code_description_map.json').write_text(
        json.dumps({'code_to_part': code_to_part}, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    split_stats = {}
    for split_name, cids in splits.items():
        split_dir = out_root / 'standard' / split_name
        split_dir.mkdir(parents=True)
        x_s, x_t, x_c, y_s, y_c = [], [], [], [], []
        lengths = np.zeros(len(cids), dtype=np.int64)
        raw_target, invocab_target, all_oov_targets, zero_hist = 0, 0, 0, 0

        for idx, cid in enumerate(cids):
            invs = eligible[cid]
            lengths[idx] = len(invs) - 1
            for pos, inv in enumerate(invs[:-1]):
                mapped = sorted(code_map[sc] for sc in basket_items[(cid, inv)] if sc in code_map)
                if mapped:
                    x_s.extend([idx] * len(mapped))
                    x_t.extend([pos] * len(mapped))
                    x_c.extend(mapped)
                else:
                    zero_hist += 1
            target_items = basket_items[(cid, invs[-1])]
            raw_target += len(target_items)
            mapped_y = sorted(code_map[sc] for sc in target_items if sc in code_map)
            invocab_target += len(mapped_y)
            if mapped_y:
                y_s.extend([idx] * len(mapped_y))
                y_c.extend(mapped_y)
            else:
                all_oov_targets += 1

        x_shape = (len(cids), max_history_len, vocab_size)
        y_shape = (len(cids), vocab_size)
        x_idx = np.vstack([np.asarray(x_s, np.int64), np.asarray(x_t, np.int64), np.asarray(x_c, np.int64)]) if x_s else np.zeros((3, 0), np.int64)
        y_idx = np.vstack([np.asarray(y_s, np.int64), np.asarray(y_c, np.int64)]) if y_s else np.zeros((2, 0), np.int64)

        np.savez_compressed(split_dir / 'code_x.npz', idx=x_idx, values=np.ones(x_idx.shape[1], np.uint8), shape=np.asarray(x_shape, np.int64))
        np.savez_compressed(split_dir / 'code_y.npz', idx=y_idx, values=np.ones(y_idx.shape[1], np.uint8), shape=np.asarray(y_shape, np.int64))
        np.savez_compressed(split_dir / 'visit_lens.npz', lens=lengths)

        split_stats[split_name] = {
            'customers': len(cids),
            'all_oov_targets': all_oov_targets,
            'zero_history_baskets': zero_hist,
            'target_vocab_coverage': float(invocab_target / raw_target) if raw_target else 1.0,
        }
        print(split_name, x_shape, int(y_idx.shape[1]), flush=True)

    summary = {
        'cleaning_counts': counts,
        'customers': len(eligible),
        'train_vocab_size': vocab_size,
        'max_history_len': max_history_len,
        'splits': split_stats,
    }
    (out_root / 'dataset_stats.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
