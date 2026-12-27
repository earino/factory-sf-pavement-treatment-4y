from pathlib import Path
import csv
import json
import math
from datetime import date, datetime, timezone, timedelta
from urllib.parse import urlencode, quote
from source_io import fetch

BASE_URL = 'https://data.sf.gov/resource/78va-8dhi.json'
DECISION_START = date(2010, 1, 1)
DECISION_END = date(2021, 12, 31)
TRAIN_END = date(2016, 1, 1)
EVAL_END = date(2019, 1, 1)
HOLDOUT_END = date(2022, 1, 1)
HORIZON_DAYS = 1461
ID_COL = 'segment_survey_id'
TIME_COL = 'survey_date'
TARGET = 'treated_4y'
FEATURES = ['pci_score', 'survey_year', 'survey_month', 'functional_class', 'street_accepted_for_maintenance', 'latitude', 'longitude', 'segment_length_m', 'prior_survey_count', 'prior_pci_score', 'years_since_prior_survey', 'pci_change_from_prior', 'prior_treatment_count', 'years_since_last_treatment']
OUTPUT_COLUMNS = [ID_COL, TIME_COL] + FEATURES + [TARGET]
TEMP_KEYS = set(['_date', '_window_end', '_cnn', '_positive_events', '_feature_treatment_keys'])
SF_LAT_MIN = 37.0
SF_LAT_MAX = 38.0
SF_LON_MIN = -123.0
SF_LON_MAX = -122.0


def _short(value, limit=1600):
    text = str(value)
    if len(text) > limit:
        return text[:limit - 3] + '...'
    return text


def _check(checks, name, observed, expected, passed, kind=None):
    item = {'check': name, 'observed': _short(observed), 'expected': _short(expected), 'passed': bool(passed)}
    if kind is not None:
        item['kind'] = kind
    checks.append(item)
    if not passed:
        raise AssertionError(_short('Check failed: ' + str(name) + '. Observed: ' + str(observed) + '. Expected: ' + str(expected), 4000))


def _clean_text(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if text == '' or text.lower() in ('null', 'none', 'nan'):
        return None
    return text


def _parse_datetime(value):
    text = _clean_text(value)
    if text is None:
        return None
    text = text.replace('Z', '+00:00')
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text[:10], '%Y-%m-%d')
        except ValueError:
            return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _parse_float(value):
    text = _clean_text(value)
    if text is None:
        return None
    try:
        return float(text.replace(',', ''))
    except ValueError:
        return None


def _parse_pci(value):
    parsed = _parse_float(value)
    if parsed is None or parsed < 0.0 or parsed > 100.0:
        return None
    return parsed


def _coerce_point(point):
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return None
    try:
        lon = float(point[0])
        lat = float(point[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(lon) or not math.isfinite(lat):
        return None
    if lon < -180.0 or lon > 180.0 or lat < -90.0 or lat > 90.0:
        return None
    return (lon, lat)


def _coords_parts(coords):
    if not isinstance(coords, (list, tuple)) or not coords:
        return None
    first = coords[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        parts = []
        for part in coords:
            points = []
            for point in part:
                parsed = _coerce_point(point)
                if parsed is not None:
                    points.append(parsed)
            if len(points) >= 2:
                parts.append(points)
        return parts or None
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (int, float, str)):
        points = []
        for point in coords:
            parsed = _coerce_point(point)
            if parsed is not None:
                points.append(parsed)
        return [points] if len(points) >= 2 else None
    return None


def _wkt_parts(text):
    upper = text.upper()
    groups = []
    if upper.startswith('MULTILINESTRING'):
        left = text.find('(')
        right = text.rfind(')')
        if left == -1 or right == -1 or right <= left:
            return None
        body = text[left + 1:right]
        depth = 0
        start = 0
        for index, character in enumerate(body):
            if character == '(':
                if depth == 0:
                    start = index + 1
                depth += 1
            elif character == ')':
                depth -= 1
                if depth == 0:
                    groups.append(body[start:index])
        if not groups:
            groups = [body]
    else:
        left = text.find('(')
        right = text.rfind(')')
        if left != -1 and right != -1 and right > left:
            groups = [text[left + 1:right]]
    parts = []
    for group in groups:
        points = []
        for token in group.split(','):
            bits = token.strip().split()
            if len(bits) >= 2:
                parsed = _coerce_point([bits[0], bits[1]])
                if parsed is not None:
                    points.append(parsed)
        if len(points) >= 2:
            parts.append(points)
    return parts or None


def _geometry_parts(geometry):
    obj = geometry
    if isinstance(obj, str):
        text = obj.strip()
        if not text:
            return None
        upper = text.upper()
        if upper.startswith('LINESTRING') or upper.startswith('MULTILINESTRING'):
            return _wkt_parts(text)
        try:
            obj = json.loads(text)
        except (TypeError, ValueError):
            return None
    if isinstance(obj, dict):
        geometry_type = str(obj.get('type', '')).strip().lower()
        coords = obj.get('coordinates')
        if coords is None:
            for key in ('geometry', 'line'):
                if key in obj:
                    return _geometry_parts(obj[key])
            return None
        if geometry_type and geometry_type not in ('linestring', 'multilinestring', 'geometry'):
            return None
        return _coords_parts(coords)
    if isinstance(obj, list):
        return _coords_parts(obj)
    return None


def _haversine(lon1, lat1, lon2, lat2):
    radius = 6371008.8
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    return 2.0 * radius * math.asin(min(1.0, math.sqrt(a)))


def _line_metrics(geometry):
    parts = _geometry_parts(geometry)
    if not parts:
        return (None, None, None)
    total = 0.0
    start = None
    for part in parts:
        if len(part) < 2:
            continue
        if start is None:
            start = part[0]
        for index in range(len(part) - 1):
            lon1, lat1 = part[index]
            lon2, lat2 = part[index + 1]
            total += _haversine(lon1, lat1, lon2, lat2)
    if start is None or not math.isfinite(total) or total <= 0.001:
        return (None, None, None)
    return (total, start[0], start[1])


def _normalize_yes_no(value):
    text = _clean_text(value)
    if text is None:
        return None
    lowered = text.lower()
    if lowered in ('yes', 'y', 'true'):
        return 'Yes'
    if lowered in ('no', 'n', 'false'):
        return 'No'
    return text


def _fmt(value):
    if value is None:
        return ''
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ''
        if abs(value - round(value)) < 0.000000001:
            return str(int(round(value)))
        return format(value, '.10g')
    return str(value)


def _split_for(day):
    if day < TRAIN_END:
        return 'train'
    if day < EVAL_END:
        return 'eval'
    return 'holdout'


def _load_json(url, cache, name):
    path = fetch(url, cache, name)
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            return json.load(handle)
    except (ValueError, OSError) as exc:
        raise AssertionError(_short('Unable to parse JSON from cached source member ' + str(name) + ' for URL ' + str(url) + ': ' + str(exc), 4000))


def _resolve_order(cache):
    params = {'$select': 'cnn', '$limit': '1', '$order': ':id'}
    url = BASE_URL + '?' + urlencode(params, quote_via=quote)
    try:
        payload = _load_json(url, cache, 'sf_pci_probe_order.json')
    except Exception:
        return None
    if isinstance(payload, list) and payload:
        return ':id'
    return None


def _stream_query(select_clause, where_clause, cache, prefix, handler, checks, order_by=None, page_size=20000):
    offset = 0
    pages = 0
    total = 0
    while True:
        params = {'$select': select_clause, '$where': where_clause, '$limit': str(page_size), '$offset': str(offset)}
        if order_by:
            params['$order'] = order_by
        url = BASE_URL + '?' + urlencode(params, quote_via=quote)
        name = prefix + '_' + str(offset).zfill(9) + '.json'
        payload = _load_json(url, cache, name)
        if not isinstance(payload, list):
            raise AssertionError(_short('Source query for ' + prefix + ' returned a non-array payload at offset ' + str(offset) + '. Selected source member: ' + name + '. Response head: ' + str(payload), 4000))
        if not payload:
            break
        total += len(payload)
        pages += 1
        handler(payload, pages)
        if len(payload) < page_size:
            break
        offset += page_size
        if pages >= 200:
            raise AssertionError('Pagination safety bound exceeded for ' + prefix)
    _check(checks, 'source retrieval for ' + prefix, str(total) + ' records across ' + str(pages) + ' pages', 'at least one record retrieved and pages read until a short page', total > 0)
    return total


def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    checks = []

    required = ['cnn', 'pci_score', 'pci_change_date', 'treatment_or_survey', 'functional_class', 'street_accepted_for_maintenance', 'line']
    probe_url = BASE_URL + '?' + urlencode({'$limit': '1'}, quote_via=quote)
    probe = _load_json(probe_url, cache, 'sf_pci_probe_record.json')
    if not isinstance(probe, list) or not probe or not isinstance(probe[0], dict):
        raise AssertionError(_short('DataSF resource probe did not return a JSON record. Selected source member: sf_pci_probe_record.json. Response head: ' + str(probe), 4000))
    headers = sorted(str(key) for key in probe[0].keys())
    missing = [name for name in required if name not in probe[0]]
    if missing:
        raise AssertionError(_short('Required source fields missing from the DataSF resource probe. Observed headers: ' + str(headers) + '. Missing names: ' + str(missing) + '. Selected source member: sf_pci_probe_record.json for resource 78va-8dhi.', 4000))
    checks.append({'check': 'required source fields in the DataSF resource probe', 'observed': 'all required fields present among ' + str(headers), 'expected': 'required fields present: ' + ', '.join(required), 'passed': True})

    group_url = BASE_URL + '?' + urlencode({'$select': 'treatment_or_survey,count(*) AS n', '$group': 'treatment_or_survey'}, quote_via=quote)
    groups = _load_json(group_url, cache, 'sf_pci_group_event_types.json')
    type_counts = {}
    if isinstance(groups, list):
        for group in groups:
            if not isinstance(group, dict):
                continue
            key = _clean_text(group.get('treatment_or_survey'))
            label = key if key is not None else '(null)'
            try:
                count = int(float(group.get('n')))
            except (TypeError, ValueError):
                count = 0
            type_counts[label] = type_counts.get(label, 0) + count
    _check(checks, 'source event type values', 'observed event type counts: ' + str(sorted(type_counts.items())), 'the source contains Survey and Treatment event type values; any other observed values are recorded here and excluded from construction rather than aborting the build', type_counts.get('Survey', 0) > 0 and type_counts.get('Treatment', 0) > 0)

    order_by = _resolve_order(cache)

    decision_by_key = {}
    dstat = {'records': 0, 'in_window': 0, 'invalid_pci': 0, 'invalid_geometry': 0, 'missing_cnn': 0, 'duplicate_pairs': 0}

    def handle_decision_page(page, page_number):
        for record in page:
            if not isinstance(record, dict):
                continue
            if _clean_text(record.get('treatment_or_survey')) != 'Survey':
                continue
            dstat['records'] += 1
            cnn = _clean_text(record.get('cnn'))
            if cnn is None:
                dstat['missing_cnn'] += 1
                continue
            parsed = _parse_datetime(record.get('pci_change_date'))
            if parsed is None:
                continue
            decision_day = parsed.date()
            if decision_day < DECISION_START or decision_day > DECISION_END:
                continue
            dstat['in_window'] += 1
            pci = _parse_pci(record.get('pci_score'))
            if pci is None:
                dstat['invalid_pci'] += 1
                continue
            length, lon, lat = _line_metrics(record.get('line'))
            if length is None or lon is None or lat is None:
                dstat['invalid_geometry'] += 1
                continue
            candidate = {'pci': pci, 'functional_class': _clean_text(record.get('functional_class')), 'street': _normalize_yes_no(record.get('street_accepted_for_maintenance')), 'lat': lat, 'lon': lon, 'length': length}
            candidate['sort_key'] = (pci, candidate['functional_class'] or '', candidate['street'] or '', round(lat, 9), round(lon, 9))
            key = (cnn, decision_day)
            previous = decision_by_key.get(key)
            if previous is None:
                decision_by_key[key] = candidate
            else:
                dstat['duplicate_pairs'] += 1
                if candidate['sort_key'] < previous['sort_key']:
                    decision_by_key[key] = candidate

    decision_select = 'cnn,pci_score,pci_change_date,treatment_or_survey,functional_class,street_accepted_for_maintenance,line'
    decision_where = '''treatment_or_survey = 'Survey' AND cnn IS NOT NULL AND line IS NOT NULL AND pci_change_date >= '2010-01-01T00:00:00' AND pci_change_date < '2022-01-01T00:00:00' '''
    _stream_query(decision_select, decision_where, cache, 'sf_pci_decision_surveys', handle_decision_page, checks, order_by=order_by)
    _check(checks, 'usable decision survey rows', 'usable segment-survey pairs: ' + str(len(decision_by_key)) + '; survey records seen in window: ' + str(dstat['in_window']) + '; invalid PCI values: ' + str(dstat['invalid_pci']) + '; unusable geometry: ' + str(dstat['invalid_geometry']) + '; missing CNN: ' + str(dstat['missing_cnn']) + '; repeated segment-date pairs resolved deterministically: ' + str(dstat['duplicate_pairs']), 'at least one Survey record has PCI in 0-100, a parseable Line geometry, and a date inside the frozen window', len(decision_by_key) > 0)

    events_by_cnn = {}
    seen_events = set()
    event_stats = {'rows': 0, 'used': 0, 'duplicates': 0, 'max_date': None, 'max_treatment': None}

    def handle_event_page(page, page_number):
        for record in page:
            if not isinstance(record, dict):
                continue
            event_stats['rows'] += 1
            cnn = _clean_text(record.get('cnn'))
            event_type = _clean_text(record.get('treatment_or_survey'))
            if cnn is None or event_type not in ('Survey', 'Treatment'):
                continue
            parsed = _parse_datetime(record.get('pci_change_date'))
            if parsed is None:
                continue
            event_day = parsed.date()
            pci = _parse_pci(record.get('pci_score')) if event_type == 'Survey' else None
            key = (cnn, event_day.isoformat(), event_type, None if pci is None else round(pci, 6))
            if key in seen_events:
                event_stats['duplicates'] += 1
                continue
            seen_events.add(key)
            events_by_cnn.setdefault(cnn, []).append((event_day, event_type, pci))
            event_stats['used'] += 1
            if event_stats['max_date'] is None or event_day > event_stats['max_date']:
                event_stats['max_date'] = event_day
            if event_type == 'Treatment' and (event_stats['max_treatment'] is None or event_day > event_stats['max_treatment']):
                event_stats['max_treatment'] = event_day

    event_select = 'cnn,pci_score,pci_change_date,treatment_or_survey'
    event_where = '''(treatment_or_survey = 'Survey' OR treatment_or_survey = 'Treatment') AND cnn IS NOT NULL AND pci_change_date IS NOT NULL'''
    _stream_query(event_select, event_where, cache, 'sf_pci_events', handle_event_page, checks, order_by=order_by)
    _check(checks, 'source event deduplication', str(event_stats['used']) + ' unique dated events from ' + str(event_stats['rows']) + ' source rows; exact duplicates removed: ' + str(event_stats['duplicates']), 'duplicate exact records removed and dated events remain for prior history and labeling', event_stats['used'] > 0)

    frontier = event_stats['max_date']
    frontier_text = frontier.isoformat() if frontier is not None else 'none'
    treatment_text = event_stats['max_treatment'].isoformat() if event_stats['max_treatment'] is not None else 'none'
    _check(checks, 'source event coverage frontier', 'latest dated Survey or Treatment record: ' + frontier_text + '; latest dated Treatment record: ' + treatment_text, 'the source records dated events at least through 2020-01-01 so some four-year outcome windows can be observed', frontier is not None and frontier >= date(2020, 1, 1))

    rows = []
    dropped_counts = {'train': 0, 'eval': 0, 'holdout': 0}
    causal_violations = 0
    label_offset_violations = 0
    positive_offsets = []
    missing_prior_survey = 0
    missing_prior_treatment = 0
    missing_street = 0
    missing_functional = 0
    bad_street_values = set()
    feature_treatment_stats = {'max_date': None, 'rows_with_history': 0, 'eval_holdout_rows_with_history': 0}

    for cnn, decision_day in sorted(decision_by_key.keys(), key=lambda item: (item[1], item[0])):
        base = decision_by_key[(cnn, decision_day)]
        split_name = _split_for(decision_day)
        window_end = decision_day + timedelta(days=HORIZON_DAYS)
        events = events_by_cnn.get(cnn, [])
        prior_surveys = sorted([event for event in events if event[1] == 'Survey' and event[0] < decision_day], key=lambda event: (event[0], -1.0 if event[2] is None else event[2]))
        feature_treatment_cutoff = decision_day if decision_day < TRAIN_END else TRAIN_END
        feature_treatments = sorted([event for event in events if event[1] == 'Treatment' and event[0] < feature_treatment_cutoff], key=lambda event: event[0])
        future_treatments = [event for event in events if event[1] == 'Treatment' and decision_day < event[0] <= window_end]

        for event in prior_surveys:
            if not event[0] < decision_day:
                causal_violations += 1
        for event in feature_treatments:
            if not event[0] < decision_day:
                causal_violations += 1
        for event in future_treatments:
            offset_days = (event[0] - decision_day).days
            if offset_days <= 0 or offset_days > HORIZON_DAYS:
                label_offset_violations += 1
            else:
                positive_offsets.append(offset_days)

        treated = 1 if future_treatments else 0
        if treated == 0 and window_end > frontier:
            dropped_counts[split_name] += 1
            continue

        prior_pci = None
        years_since_prior = None
        pci_change = None
        if prior_surveys:
            last_survey = prior_surveys[-1]
            years_since_prior = (decision_day - last_survey[0]).days / 365.25
            prior_pci = last_survey[2]
            if prior_pci is not None:
                pci_change = base['pci'] - prior_pci
        else:
            missing_prior_survey += 1

        years_since_treatment = None
        if feature_treatments:
            latest_feature_treatment = feature_treatments[-1][0]
            years_since_treatment = (decision_day - latest_feature_treatment).days / 365.25
            if feature_treatment_stats['max_date'] is None or latest_feature_treatment > feature_treatment_stats['max_date']:
                feature_treatment_stats['max_date'] = latest_feature_treatment
            feature_treatment_stats['rows_with_history'] += 1
            if split_name != 'train':
                feature_treatment_stats['eval_holdout_rows_with_history'] += 1
        else:
            missing_prior_treatment += 1

        if base['street'] is None:
            missing_street += 1
        elif base['street'] not in ('Yes', 'No'):
            bad_street_values.add(base['street'])
        if base['functional_class'] is None:
            missing_functional += 1

        rows.append({ID_COL: str(cnn) + '_' + decision_day.strftime('%Y%m%d'), TIME_COL: decision_day.isoformat(), 'pci_score': base['pci'], 'survey_year': decision_day.year, 'survey_month': decision_day.month, 'functional_class': base['functional_class'], 'street_accepted_for_maintenance': base['street'], 'latitude': base['lat'], 'longitude': base['lon'], 'segment_length_m': base['length'], 'prior_survey_count': len(prior_surveys), 'prior_pci_score': prior_pci, 'years_since_prior_survey': years_since_prior, 'pci_change_from_prior': pci_change, 'prior_treatment_count': len(feature_treatments), 'years_since_last_treatment': years_since_treatment, TARGET: treated, '_date': decision_day, '_window_end': window_end, '_cnn': cnn, '_positive_events': [(cnn, event[0]) for event in future_treatments], '_feature_treatment_keys': [(cnn, event[0]) for event in feature_treatments]})

    dropped_total = sum(dropped_counts.values())
    _check(checks, 'decision rows accounted for', 'built rows: ' + str(len(rows)) + '; excluded unobserved-window zero rows: ' + str(dropped_total) + ' (' + str(dropped_counts) + '); usable decision pairs: ' + str(len(decision_by_key)), 'every usable decision pair is either built with an observed outcome or excluded as an unobserved window', len(rows) + dropped_total == len(decision_by_key))

    remaining_incomplete = sum(1 for row in rows if row[TARGET] == 0 and row['_window_end'] > frontier)
    _check(checks, 'zero labels require complete outcome windows', 'shipped zero-label rows whose four-year window ends after ' + frontier_text + ': ' + str(remaining_incomplete) + '; excluded rows with unobserved windows: ' + str(dropped_total) + ' (' + str(dropped_counts) + ')', 'every shipped zero label has a four-year window that ends on or before the latest dated source event ' + frontier_text + '; unknown outcomes are excluded, never labeled 0', remaining_incomplete == 0)

    def _in_box(lat, lon):
        return SF_LAT_MIN <= lat <= SF_LAT_MAX and SF_LON_MIN <= lon <= SF_LON_MAX

    inside = sum(1 for row in rows if _in_box(row['latitude'], row['longitude']))
    share = inside / len(rows) if rows else 0.0
    swapped = False
    if share < 0.5:
        for row in rows:
            row['latitude'], row['longitude'] = row['longitude'], row['latitude']
        swapped = True
        inside = sum(1 for row in rows if _in_box(row['latitude'], row['longitude']))
        share = inside / len(rows) if rows else 0.0
    _check(checks, 'coordinate frame validation', 'share of decision segments inside the San Francisco bounding box: ' + format(share, '.4f') + '; coordinate order swapped during construction: ' + str(swapped), 'at least half of the decision segments fall inside latitude 37 to 38 and longitude -123 to -122, confirming degree units and a consistent coordinate order, swapping the two fields when the source stores latitude first', share >= 0.5, kind='unit')

    splits = {'train': [], 'eval': [], 'holdout': []}
    for row in rows:
        splits[_split_for(row['_date'])].append(row)
    for name in splits:
        splits[name].sort(key=lambda row: (row['_date'], row[ID_COL]))

    positive_event_splits = {}
    scored_positive_events = set()
    for name in ('train', 'eval', 'holdout'):
        for row in splits[name]:
            for key in row['_positive_events']:
                positive_event_splits.setdefault(key, set()).add(name)
                if name in ('eval', 'holdout'):
                    scored_positive_events.add(key)
    shared_positive_events = sum(1 for value in positive_event_splits.values() if len(value) > 1)
    feature_scored_overlap_keys = set()
    for name in ('eval', 'holdout'):
        for row in splits[name]:
            for key in row['_feature_treatment_keys']:
                if key in scored_positive_events:
                    feature_scored_overlap_keys.add(key)

    feature_treatment_max_text = feature_treatment_stats['max_date'].isoformat() if feature_treatment_stats['max_date'] is not None else 'none'
    _check(checks, 'prior treatment features exclude scored labels', 'latest Treatment event used by prior-treatment features: ' + feature_treatment_max_text + '; rows with prior-treatment history: ' + str(feature_treatment_stats['rows_with_history']) + '; eval or holdout rows with prior-treatment history: ' + str(feature_treatment_stats['eval_holdout_rows_with_history']) + '; eval or holdout prior-treatment feature events that are also scored positive labels: ' + str(len(feature_scored_overlap_keys)), 'every Treatment event used by prior_treatment_count and years_since_last_treatment is dated before the training window end ' + TRAIN_END.isoformat() + ', and no feature event for a scored row is a scored positive label', (feature_treatment_stats['max_date'] is None or feature_treatment_stats['max_date'] < TRAIN_END) and len(feature_scored_overlap_keys) == 0)

    for name in ('train', 'eval', 'holdout'):
        _check(checks, name + ' split nonempty', str(len(splits[name])) + ' rows', 'at least one row in the ' + name + ' window', len(splits[name]) > 0)
        positives = sum(1 for row in splits[name] if row[TARGET] == 1)
        negatives = sum(1 for row in splits[name] if row[TARGET] == 0)
        _check(checks, name + ' split label coverage', 'positives: ' + str(positives) + '; negatives: ' + str(negatives), 'the ' + name + ' split contains at least one positive and one negative observed outcome', positives > 0 and negatives > 0)

    total_rows = sum(len(splits[name]) for name in splits)
    unique_ids = len(set(row[ID_COL] for row in rows))
    _check(checks, 'one row per segment survey identifier', str(total_rows) + ' rows and ' + str(unique_ids) + ' unique segment survey identifiers', 'row count equals the number of distinct composite identifiers', total_rows == unique_ids)

    seen_pair = {}
    cross_duplicate = 0
    segments_seen = {}
    for name in splits:
        for row in splits[name]:
            pair = (row['_cnn'], row['_date'])
            if pair in seen_pair and seen_pair[pair] != name:
                cross_duplicate += 1
            seen_pair[pair] = name
            segments_seen.setdefault(row['_cnn'], set()).add(name)
    shared_segments = sum(1 for value in segments_seen.values() if len(value) > 1)
    _check(checks, 'no segment survey date repeated across splits', str(cross_duplicate) + ' segment-date pairs assigned to more than one split; distinct segment numbers: ' + str(len(segments_seen)) + '; segment numbers appearing at different dates in more than one split: ' + str(shared_segments), '0 duplicated segment-date pairs across the three files; repeated segment numbers are allowed at distinct survey dates and each row stays in the split of its own decision date; this is a known-segment temporal split, not an entity-isolated split', cross_duplicate == 0)

    _check(checks, 'known-segment temporal split and positive label overlap', 'distinct segment numbers: ' + str(len(segments_seen)) + '; segment numbers in more than one split: ' + str(shared_segments) + '; Treatment events used as positive labels in more than one split: ' + str(shared_positive_events) + '; scored prior-treatment feature overlaps: ' + str(len(feature_scored_overlap_keys)), 'the frozen split is chronological by decision survey date; shared segment numbers and shared positive Treatment events are permitted and disclosed, no segment-date pair is repeated across files, and no entity-isolation claim is made', cross_duplicate == 0 and len(feature_scored_overlap_keys) == 0)

    split_violations = 0
    for name in splits:
        for row in splits[name]:
            decision_day = row['_date']
            if name == 'train':
                in_window = decision_day < TRAIN_END
            elif name == 'eval':
                in_window = TRAIN_END <= decision_day < EVAL_END
            else:
                in_window = EVAL_END <= decision_day < HOLDOUT_END
            if not in_window or decision_day > DECISION_END or decision_day < DECISION_START:
                split_violations += 1
    _check(checks, 'fixed half-open split windows', str(split_violations) + ' rows outside their assigned split window', 'train before 2016-01-01; eval from 2016-01-01 up to 2019-01-01; holdout from 2019-01-01 up to 2022-01-01', split_violations == 0)

    bad_target = sum(1 for row in rows if row[TARGET] not in (0, 1))
    _check(checks, 'binary target values', str(bad_target) + ' rows with a target outside 0 or 1', 'target values are only 0 or 1', bad_target == 0)

    column_violations = 0
    for row in rows:
        if set(row.keys()) - TEMP_KEYS != set(OUTPUT_COLUMNS):
            column_violations += 1
    _check(checks, 'declared output columns', str(column_violations) + ' rows with unexpected or missing columns', 'exact columns: ' + str(OUTPUT_COLUMNS), column_violations == 0)

    for feature in FEATURES:
        nonmissing = 0
        for row in rows:
            value = row.get(feature)
            if value is None:
                continue
            if isinstance(value, str) and value.strip() == '':
                continue
            if isinstance(value, float) and math.isnan(value):
                continue
            nonmissing += 1
        _check(checks, feature + ' has non-missing values', str(nonmissing) + ' non-missing values out of ' + str(len(rows)), 'at least one non-missing value for every declared feature', nonmissing > 0)

    _check(checks, 'street accepted coverage', str(missing_street) + ' missing values out of ' + str(len(rows)), 'at least one non-missing maintenance acceptance value', missing_street < len(rows))
    _check(checks, 'street accepted field values', 'values outside Yes or No after normalization: ' + str(sorted(bad_street_values)), 'all non-missing maintenance acceptance values normalize to Yes or No', not bad_street_values)
    _check(checks, 'functional class coverage', str(missing_functional) + ' missing values out of ' + str(len(rows)), 'at least one non-missing functional class value', missing_functional < len(rows))
    _check(checks, 'prior history causal ordering', str(causal_violations) + ' prior-history events dated at or after the decision survey', '0 prior-history events used on or after the decision survey date', causal_violations == 0)
    if positive_offsets:
        label_observed = str(len(positive_offsets)) + ' positive treatment links with offsets ' + str(min(positive_offsets)) + ' to ' + str(max(positive_offsets)) + ' days'
    else:
        label_observed = '0 positive treatment links'
    _check(checks, 'label treatment window', label_observed, 'every positive treatment is strictly after the decision survey and at most 1461 days after it', label_offset_violations == 0)
    _check(checks, 'prior survey history coverage', str(missing_prior_survey) + ' rows without a prior Survey', 'at least one row has prior Survey history', missing_prior_survey < len(rows))
    _check(checks, 'prior treatment history coverage', str(missing_prior_treatment) + ' rows without an eligible prior Treatment', 'at least one row has prior eligible Treatment history', missing_prior_treatment < len(rows))

    bad_coordinates = 0
    for row in rows:
        if row['latitude'] < -90.0 or row['latitude'] > 90.0 or row['longitude'] < -180.0 or row['longitude'] > 180.0:
            bad_coordinates += 1
    _check(checks, 'latitude and longitude ranges', str(bad_coordinates) + ' rows outside valid coordinate ranges', 'latitude from -90 to 90 and longitude from -180 to 180', bad_coordinates == 0)
    bad_length = sum(1 for row in rows if row['segment_length_m'] is None or row['segment_length_m'] <= 0.0)
    _check(checks, 'segment length positive', str(bad_length) + ' rows with nonpositive segment length', 'all segment lengths are positive meters', bad_length == 0)
    bad_pci = sum(1 for row in rows if row['pci_score'] is None or row['pci_score'] < 0.0 or row['pci_score'] > 100.0)
    _check(checks, 'decision PCI range', str(bad_pci) + ' rows with PCI outside 0-100', 'all decision PCI values are from 0 to 100 on the pavement condition index scale', bad_pci == 0)

    pcis = [row['pci_score'] for row in rows]
    _check(checks, 'pavement condition index scale', 'minimum ' + format(min(pcis), '.4f') + '; maximum ' + format(max(pcis), '.4f'), 'pavement condition index values lie on the 0 to 100 point scale used by the publisher', min(pcis) >= 0.0 and max(pcis) <= 100.0, kind='unit')
    lengths = sorted(row['segment_length_m'] for row in rows)
    median_length = lengths[len(lengths) // 2]
    _check(checks, 'segment length frame', 'median segment length ' + format(median_length, '.2f') + ' meters; shortest ' + format(lengths[0], '.4f') + ' meters', 'median segment length between 5 and 5000 meters, consistent with city street segments measured in meters', 5.0 <= median_length <= 5000.0, kind='unit')

    example_records = []
    for attempt in (0, 1):
        where = 'cnn = ' + repr('1458000') if attempt == 0 else 'cnn = 1458000'
        params = {'$select': 'cnn,pci_score,pci_change_date,treatment_or_survey,functional_class', '$where': where, '$limit': '200'}
        url = BASE_URL + '?' + urlencode(params, quote_via=quote)
        try:
            payload = _load_json(url, cache, 'sf_pci_example_cnn_' + str(attempt) + '.json')
        except Exception:
            payload = None
        if isinstance(payload, list) and payload:
            example_records = payload
            break
    example_types = {}
    example_classes = set()
    for record in example_records:
        if not isinstance(record, dict):
            continue
        key = _clean_text(record.get('treatment_or_survey'))
        example_types[key] = example_types.get(key, 0) + 1
        value = _clean_text(record.get('functional_class'))
        if value is not None:
            example_classes.add(value)
    _check(checks, 'documented example CNN records', 'records for CNN 1458000: ' + str(len(example_records)) + '; event type counts: ' + str(sorted(example_types.items())) + '; functional classes: ' + str(sorted(example_classes)), 'the documented example CNN 1458000 returns both Survey and Treatment records from the source', len(example_records) > 0 and example_types.get('Survey', 0) > 0 and example_types.get('Treatment', 0) > 0)

    paths = {'train': output / 'public' / 'train.csv', 'eval': output / 'public' / 'eval.csv', 'holdout': output / 'private' / 'holdout.csv'}
    for name in ('train', 'eval', 'holdout'):
        with open(paths[name], 'w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle, lineterminator=chr(10))
            writer.writerow(OUTPUT_COLUMNS)
            for row in splits[name]:
                writer.writerow([_fmt(row.get(column)) for column in OUTPUT_COLUMNS])

    for name in ('train', 'eval', 'holdout'):
        path = paths[name]
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        _check(checks, name + ' CSV written', 'path ' + str(path) + ' exists: ' + str(exists) + '; bytes: ' + str(size), 'non-empty CSV file', exists and size > 0)
        with open(path, 'r', encoding='utf-8') as handle:
            header = handle.readline().strip().split(',')
        _check(checks, name + ' CSV header', 'header: ' + str(header), 'exact header: ' + str(OUTPUT_COLUMNS), header == OUTPUT_COLUMNS)
        with open(path, 'r', encoding='utf-8') as handle:
            data_rows = sum(1 for _ in handle) - 1
        _check(checks, name + ' CSV row count', str(data_rows) + ' data rows', str(len(splits[name])) + ' expected rows', data_rows == len(splits[name]))

    return checks
