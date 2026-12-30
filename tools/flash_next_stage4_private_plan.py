"""Research-only private A'/B/C plans for six fingerprint-verified steps.

Output contains private trace identities/hashes. This is NOT a training
manifest: augmentation RNG, replay, resume, model and scheduler semantics
remain unverified. Only aggregate statistics are printed.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import stat
from string import ascii_letters, digits
import tarfile
import tempfile

if __package__:
    from .flash_next_omp8_sanitize_evidence import FIELDS
else:
    from flash_next_omp8_sanitize_evidence import FIELDS

# Published geometry-only templates from stage4_perf_analyze/analyze_v2.
PLANS = (
    'UBNhiWr:253 0wQslVx:253 4pSaOHD:243 2tLjeYn:253 1fMygXb:253 ZumcEIJF:254 Tz3dPAo:243 5vqkGRKC:254',
    '4lQMGHE:243 5rOpe0q:253 TARnhWs:253 2tIiaYo:253 UBKjkZw:253 1uPfbVy:253 XcmdCLFD:254 3xvgSNJz:254',
    'a2boLwT:254 q0erQDEM:254 cWfxOuY:254 g4hiRBCJ:254 s3jkSzU:254 mXlnFGHK:254 d1ptPvZ:254 5ANIyV:143',
    'FwUaQp:243 HuWjOl:243 KIXfzsm:243 BASgPq:243 GxTcRh:243 MyVdJni:243 LDYeEok:243 NvZbCtr:243',
    'GuUcQp:243 AwWjOl:243 LsXfEBm:243 CySgPq:243 HxTdRh:243 MvVeFzi:243 IDYaJnk:243 NtZbKro:243',
    'FzUiQo:243 BqWcOr:243 LsXkGAl:243 HxSePm:243 CuTjRn:243 MvVaDyf:243 YgIJEwb:243 NtZdKph:243',
)

def geometry(sample):
    length, vision = sample.get('sequence_length'), sample.get('vision_tokens')
    if type(length) is not int or type(vision) is not int or not 0 <= vision <= length or length < 1:
        raise ValueError('invalid sample geometry')
    return length, vision

def assign(occurrences, plan, *, small=2048, big=3072, small_vision=730, big_vision=1024):
    if not occurrences or min(small, big, small_vision, big_vision) < 1:
        raise ValueError('invalid input or limits')
    if len(plan.split()) != 8:
        raise ValueError('template must contain eight ranks')
    ranks, seen = [], []
    for item in plan.split():
        try:
            order, cuts = item.split(':')
            if len(cuts) != 3 or not cuts.isdigit(): raise ValueError
            indices = [(ascii_letters + digits).index(char) for char in order]
            i, j, k = map(int, cuts)
            if not (0 < i < j < len(indices) and 0 < k < len(indices)): raise ValueError
        except (ValueError, TypeError) as exc:
            raise ValueError('invalid geometry template') from exc
        if any(index >= len(occurrences) for index in indices):
            raise ValueError('occurrence index out of range')
        seen.extend(indices)
        b, c = [indices[:i], indices[i:j], indices[j:]], [indices[:k], indices[k:]]
        split = next((n for n, pack in enumerate(b) if len(pack) > 1), None)
        if split is None: raise ValueError('cannot split B into four nonempty packs')
        a = b[:split] + [b[split][:1], b[split][1:]] + b[split+1:]
        for packs, budget, vmax, dmax in ((a, small, small_vision, 3), (b, small, small_vision, 3),
                                           (c, big, big_vision, 4)):
            for pack in packs:
                dims = [geometry(occurrences[index]['sample']) for index in pack]
                if (not pack or len(pack) > dmax or sum(x[0] for x in dims) > budget
                        or sum(x[1] for x in dims) > vmax):
                    raise ValueError('pack violates geometry limits')
        if [x for group in a for x in group] != indices or [x for group in c for x in group] != indices:
            raise ValueError('rank occurrence order changed')
        ranks.append({'A_prime': a, 'B': b, 'C': c})
    if sorted(seen) != list(range(len(occurrences))):
        raise ValueError('plan repeats or omits occurrences')
    return ranks


def _rows(data):
    rows = [json.loads(line) for line in data.splitlines()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError('invalid trace records')
    return rows


def _member(archive, name, limit):
    matches = [m for m in archive.getmembers() if m.name == name]
    if len(matches) != 1 or not matches[0].isfile() or matches[0].size > limit:
        raise ValueError('archive member missing, duplicated, or oversized')
    stream = archive.extractfile(matches[0])
    if stream is None:
        raise ValueError('archive member unreadable')
    with stream:
        return stream.read()


def _fingerprint(row):
    if any(key not in row for key in FIELDS):
        raise ValueError('missing fingerprint input')
    canonical = json.dumps({key: row[key] for key in FIELDS}, sort_keys=True,
                           separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(canonical).hexdigest()


def _check_pack(row, rank, slot, ga):
    if (any(type(row.get(k)) is not int for k in ('rank', 'global_id', 'iteration', 'optimizer_step'))
            or row.get('rank') != rank or row.get('global_id') != slot
            or row.get('iteration') != slot // ga + 1
            or row.get('optimizer_step') != slot // ga + 1):
        raise ValueError('rank, slot, or update mismatch')
    samples = row.get('samples')
    if not isinstance(samples, list) or not samples:
        raise ValueError('empty sample pack')
    dims = [geometry(s) for s in samples]
    if (sum(d[0] for d in dims) != row.get('sequence_length')
            or sum(d[1] for d in dims) != row.get('vision_tokens')
            or row.get('physical_sequence_length') != 2048
            or row.get('padding_tokens') != 2048 - row['sequence_length']
            or row['sequence_length'] > 2048):
        raise ValueError('invalid source pack geometry')
    if ga == 1:
        supervised = [s.get('supervised_tokens') for s in samples]
        if (any(type(x) is not int or x < 0 for x in supervised)
                or sum(supervised) != row.get('supervised_tokens')):
            raise ValueError('source supervision mismatch')


def read_inputs(trace_root, redacted_archive, *, archive_fileobj=None):
    """Read raw GA1 first 60 packs and only redacted GA4 identities as hashes.

    The 50-step archive contributes geometry only after the first 60 packs.
    Returns selected original records for six steps and six geometry keys.
    """
    root, archive_path = Path(trace_root), Path(redacted_archive)
    grouped, geometry_groups = {}, {}
    matched = 0
    if archive_fileobj is None:
        outer_context = tarfile.open(archive_path, 'r:gz')
    else:
        outer_context = tarfile.open(fileobj=archive_fileobj, mode='r:gz')
    with outer_context as outer:
        for node in (0, 1):
            nested = _member(outer, f'flash-omp8-final-redacted/node{node}.tar.gz', 256 << 20)
            with tarfile.open(fileobj=io.BytesIO(nested), mode='r:gz') as redacted:
                for rank in range(node * 8, node * 8 + 8):
                    path = root / f'node{node}' / 'training' / 'trace' / f'dp_rank_{rank:05d}.jsonl'
                    if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 << 20:
                        raise ValueError('invalid raw trace file')
                    raw = _rows(path.read_bytes())
                    clean = _rows(_member(redacted, f'trace/dp_rank_{rank:05d}.jsonl', 64 << 20))
                    if len(raw) != 60 or len(clean) != 240:
                        raise ValueError('unexpected trace length')
                    for slot, row in enumerate(clean):
                        _check_pack(row, rank, slot, 4)
                        if 36 <= slot < 236:
                            key = (slot // 4 + 1, node)
                            geometry_groups.setdefault(key, []).extend(geometry(s) for s in row['samples'])
                    for slot, (original, sanitized) in enumerate(zip(raw, clean[:60])):
                        _check_pack(original, rank, slot, 1)
                        if _fingerprint(original) != sanitized.get('input_fingerprint_sha256'):
                            raise ValueError('input fingerprint mismatch')
                        if ([geometry(s) for s in original['samples']]
                                != [geometry(s) for s in sanitized['samples']]):
                            raise ValueError('redacted geometry mismatch')
                        matched += 1
                        if 36 <= slot < 60:
                            key = (slot // 4 + 1, node)
                            grouped.setdefault(key, []).append(original)
    expected = {(step, node) for step in range(10, 16) for node in (0, 1)}
    if matched != 960 or set(grouped) != expected or set(geometry_groups) != {
            (step, node) for step in range(10, 60) for node in (0, 1)}:
        raise ValueError('insufficient trace coverage')
    templates = sorted(set(tuple(sorted(values)) for values in geometry_groups.values()))
    if len(templates) != len(PLANS):
        raise ValueError('unexpected geometry template set')
    for key, packs in grouped.items():
        if len(packs) != 32 or tuple(sorted(geometry(s) for p in packs for s in p['samples'])) != tuple(sorted(geometry_groups[key])):
            raise ValueError('selected geometry coverage mismatch')
    return grouped, templates, matched


def _validate_assignment(occurrences, ranks):
    if len(ranks) != 8:
        raise ValueError('expected eight local ranks')
    for spec, ga, max_tokens, max_vision, max_docs in (
            ('A_prime', 4, 2048, 730, 3), ('B', 3, 2048, 730, 3), ('C', 2, 3072, 1024, 4)):
        seen = []
        for rank_plan in ranks:
            packs = rank_plan[spec]
            if len(packs) != ga:
                raise ValueError('microbatch count mismatch')
            for pack in packs:
                if not isinstance(pack, list) or not 1 <= len(pack) <= max_docs:
                    raise ValueError('document capacity mismatch')
                if any(type(i) is not int or not 0 <= i < len(occurrences) for i in pack):
                    raise ValueError('occurrence index invalid')
                dims = [geometry(occurrences[i]['sample']) for i in pack]
                if sum(x[0] for x in dims) > max_tokens or sum(x[1] for x in dims) > max_vision:
                    raise ValueError('token capacity mismatch')
                seen.extend(pack)
        if Counter(seen) != Counter(range(len(occurrences))):
            raise ValueError('occurrence multiset mismatch')
    for rank_plan in ranks:
        orders = [[i for pack in rank_plan[name] for i in pack] for name in ('A_prime', 'B', 'C')]
        if orders[0] != orders[1] or orders[1] != orders[2]:
            raise ValueError('rank order mismatch')


def build(grouped, templates, matched):
    if matched != 960 or len(templates) != 6 or templates != sorted(set(templates)):
        raise ValueError('unverified inputs')
    documents = {node: [] for node in (0, 1)}
    summary = {'training_authorized': False, 'fingerprints_matched': matched,
               'covered_steps': [10, 11, 12, 13, 14, 15], 'original_slots': [36, 59],
               'seed_verified': False, 'real_replay_verified': False, 'resume_verified': False,
               'model_verified': False, 'scheduler_verified': False, 'mfu_verified': False,
               'scope': 'six steps only; no identities inferred for other steps', 'variants': {}}
    stats = {name: {'microbatches': 0, 'occurrences': 0, 'valid_tokens': 0, 'vision_tokens': 0, 'supervised_tokens': 0,
                    'physical_tokens': 0, 'max_tokens_per_pack': 0, 'max_vision_per_pack': 0,
                    'max_documents_per_pack': 0} for name in ('A_prime', 'B', 'C')}
    for step in range(10, 16):
        for node in (0, 1):
            packs = grouped[(step, node)]
            occurrences = []
            for row in packs:
                for ordinal, sample in enumerate(row['samples']):
                    occurrences.append({'origin_rank': row['rank'], 'pack_slot': row['global_id'],
                                        'sample_slot': ordinal, 'sample': sample})
            origins = [(x['origin_rank'], x['pack_slot'], x['sample_slot']) for x in occurrences]
            if len(set(origins)) != len(origins):
                raise ValueError('duplicate source occurrence')
            occurrences.sort(key=lambda x: geometry(x['sample']))
            key = tuple(geometry(x['sample']) for x in occurrences)
            try:
                template_index = templates.index(key)
            except ValueError as exc:
                raise ValueError('no reviewed template for geometry') from exc
            ranks = assign(occurrences, PLANS[template_index])
            _validate_assignment(occurrences, ranks)
            variants = {}
            for name, ga, physical in (('A_prime', 4, 2048), ('B', 3, 2048), ('C', 2, 3072)):
                variant = []
                for local_rank, rank_plan in enumerate(ranks):
                    rank_packs = []
                    for indices in rank_plan[name]:
                        batch = [occurrences[i] for i in indices]
                        dims = [geometry(x['sample']) for x in batch]
                        token_count, vision_count = sum(x[0] for x in dims), sum(x[1] for x in dims)
                        z = stats[name]
                        z['microbatches'] += 1; z['occurrences'] += len(batch)
                        z['valid_tokens'] += token_count; z['vision_tokens'] += vision_count
                        z['supervised_tokens'] += sum(x['sample']['supervised_tokens'] for x in batch)
                        z['physical_tokens'] += physical
                        z['max_tokens_per_pack'] = max(z['max_tokens_per_pack'], token_count)
                        z['max_vision_per_pack'] = max(z['max_vision_per_pack'], vision_count)
                        z['max_documents_per_pack'] = max(z['max_documents_per_pack'], len(batch))
                        rank_packs.append(batch)
                    variant.append({'target_rank': node * 8 + local_rank, 'packs': rank_packs})
                variants[name] = variant
            source_packs = [{'origin_rank': row['rank'], 'pack_slot': row['global_id'],
                             'fingerprint_fields': {field: row[field] for field in FIELDS}}
                            for row in packs]
            documents[node].append({'step': step, 'source_packs': source_packs, 'variants': variants})
    if len({(x['occurrences'], x['valid_tokens'], x['vision_tokens'], x['supervised_tokens']) for x in stats.values()}) != 1:
        raise ValueError('variant totals differ')
    for item in stats.values():
        item['padding_tokens'] = item['physical_tokens'] - item['valid_tokens']
    summary['variants'] = stats
    return {node: {'training_authorized': False, 'node': node,
                   'pack_slot_semantics': 'original per-rank global_id; selected slots 36 through 59',
                   'sample_slot_semantics': 'zero-based index in original source pack',
                   'not_verified': ['seed', 'real_replay', 'resume', 'model', 'scheduler', 'mfu'],
                   'steps': documents[node]} for node in (0, 1)}, summary


def audit_plans(plans, summary):
    """Independently check serialized origin/content, ranks, order and budgets."""
    if (set(plans) != {0, 1} or summary.get('training_authorized') is not False
            or any(summary.get(key) is not False for key in ('seed_verified', 'real_replay_verified',
                                                              'resume_verified', 'model_verified',
                                                              'scheduler_verified', 'mfu_verified'))
            or summary.get('covered_steps') != list(range(10, 16))
            or summary.get('original_slots') != [36, 59]
            or summary.get('fingerprints_matched') != 960):
        raise ValueError('invalid plan envelope')
    actual = {name: {'microbatches': 0, 'occurrences': 0, 'valid_tokens': 0, 'vision_tokens': 0,
                     'supervised_tokens': 0, 'physical_tokens': 0, 'max_tokens_per_pack': 0,
                     'max_vision_per_pack': 0, 'max_documents_per_pack': 0}
              for name in ('A_prime', 'B', 'C')}
    for node in (0, 1):
        document = plans[node]
        if document.get('node') != node or document.get('training_authorized') is not False:
            raise ValueError('invalid node envelope')
        steps = document.get('steps')
        if not isinstance(steps, list) or [x.get('step') for x in steps] != list(range(10, 16)):
            raise ValueError('invalid step coverage')
        for group in steps:
            step = group['step']; first = (step - 1) * 4
            expected_packs = {(rank, slot) for rank in range(node * 8, node * 8 + 8)
                              for slot in range(first, first + 4)}
            pack_ids = set(); originals = {}
            for source in group.get('source_packs', []):
                rank, slot = source.get('origin_rank'), source.get('pack_slot')
                if (rank, slot) not in expected_packs or (rank, slot) in pack_ids:
                    raise ValueError('invalid source pack identity')
                pack_ids.add((rank, slot))
                fields = source.get('fingerprint_fields')
                if not isinstance(fields, dict) or set(fields) != set(FIELDS):
                    raise ValueError('incomplete source fingerprint fields')
                samples = fields.get('samples')
                if not isinstance(samples, list) or not samples:
                    raise ValueError('invalid source occurrences')
                for ordinal, sample in enumerate(samples):
                    geometry(sample)
                    originals[(rank, slot, ordinal)] = sample
            if pack_ids != expected_packs:
                raise ValueError('source pack coverage mismatch')
            variants = group.get('variants')
            if not isinstance(variants, dict) or set(variants) != set(actual):
                raise ValueError('invalid variant set')
            orders = {}
            for name, ga, physical, vision_max, docs_max in (
                    ('A_prime', 4, 2048, 730, 3), ('B', 3, 2048, 730, 3), ('C', 2, 3072, 1024, 4)):
                ranked = variants[name]
                if not isinstance(ranked, list) or [x.get('target_rank') for x in ranked] != list(range(node * 8, node * 8 + 8)):
                    raise ValueError('target rank coverage mismatch')
                seen = []
                for rank_data in ranked:
                    order = []
                    packs = rank_data.get('packs')
                    if not isinstance(packs, list) or len(packs) != ga:
                        raise ValueError('invalid microbatch geometry')
                    for batch in packs:
                        if not isinstance(batch, list) or not 1 <= len(batch) <= docs_max:
                            raise ValueError('document capacity mismatch')
                        tokens = vision = supervised = 0
                        for occurrence in batch:
                            ident = (occurrence.get('origin_rank'), occurrence.get('pack_slot'), occurrence.get('sample_slot'))
                            sample = occurrence.get('sample')
                            if ident not in originals or originals[ident] != sample:
                                raise ValueError('source occurrence content mismatch')
                            length, vision_length = geometry(sample)
                            sup = sample.get('supervised_tokens')
                            if type(sup) is not int or not 0 <= sup <= length:
                                raise ValueError('invalid occurrence supervision')
                            tokens += length; vision += vision_length; supervised += sup
                            seen.append(ident); order.append(ident)
                        if tokens > physical or vision > vision_max:
                            raise ValueError('token capacity mismatch')
                        z = actual[name]
                        z['microbatches'] += 1; z['occurrences'] += len(batch)
                        z['valid_tokens'] += tokens; z['vision_tokens'] += vision
                        z['supervised_tokens'] += supervised; z['physical_tokens'] += physical
                        z['max_tokens_per_pack'] = max(z['max_tokens_per_pack'], tokens)
                        z['max_vision_per_pack'] = max(z['max_vision_per_pack'], vision)
                        z['max_documents_per_pack'] = max(z['max_documents_per_pack'], len(batch))
                    orders[(name, rank_data['target_rank'])] = order
                if Counter(seen) != Counter({ident: 1 for ident in originals}):
                    raise ValueError('source occurrence multiset mismatch')
            for rank in range(node * 8, node * 8 + 8):
                if orders[('A_prime', rank)] != orders[('B', rank)] or orders[('B', rank)] != orders[('C', rank)]:
                    raise ValueError('target rank order mismatch')
    for item in actual.values():
        item['padding_tokens'] = item['physical_tokens'] - item['valid_tokens']
    if actual != summary.get('variants'):
        raise ValueError('summary mismatch')
    return True


def write_private(plans, summary):
    audit_plans(plans, summary)
    output = Path(tempfile.mkdtemp(prefix='flash-stage4-private-', dir='/tmp'))
    os.chmod(output, 0o700)
    try:
        for name, payload in (('node0.json', plans[0]), ('node1.json', plans[1]), ('summary.json', summary)):
            fd = os.open(output / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
                stream.write('\n')
        if stat.S_IMODE(output.stat().st_mode) != 0o700 or any(
                stat.S_IMODE((output / x).stat().st_mode) != 0o600 for x in ('node0.json', 'node1.json', 'summary.json')):
            raise RuntimeError('private output permission mismatch')
        loaded = {node: json.loads((output / f'node{node}.json').read_text()) for node in (0, 1)}
        audit_plans(loaded, json.loads((output / 'summary.json').read_text()))
    except BaseException:
        for path in output.iterdir():
            path.unlink()
        output.rmdir()
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-root', type=Path, required=True)
    parser.add_argument('--redacted-archive', type=Path, required=True)
    args = parser.parse_args(argv)
    grouped, templates, matched = read_inputs(args.trace_root, args.redacted_archive)
    plans, summary = build(grouped, templates, matched)
    out = write_private(plans, summary)
    print(json.dumps({'output_directory': str(out), **summary}, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Avoid printing private identities, paths, data or fingerprints in errors.
        raise SystemExit(f'private plan failed ({type(exc).__name__}); no training authorized') from None
