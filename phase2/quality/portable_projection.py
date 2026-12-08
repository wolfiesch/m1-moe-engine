"""Public-safe, replayable projection of the UD-Q4_K_XL KL evidence (`phase2/results/udq4-kl-portable/`).

The exact run outputs and the prereg that locked the scoring contain absolute worker paths. They stay byte-identical in a
private receipts directory (`SHA256SUMS` there pins them); this module derives the committed view from it and can replay the
numbers from the view alone.

    project   private original tree  ->  portable dir. Every file is either `identical` (same bytes, same sha256, same
              name) or `projected`: absolute home paths are replaced by `$LLAMA_CPP` / `$GGUF_DIR` tokens and three JSON
              key names that secret scanners read as credentials (public digests and GGUF metadata names) are renamed,
              values untouched (`KEY_RENAMES`); the file gets a `.portable` infix and a new sha256. `MANIFEST.json` lists
              both digests for every file, the digest that locked the scoring (the ORIGINAL prereg bytes), the files left
              out and the source-provenance of the driver.
    verify    checks the manifest, cross-document digests, the reduction chain (re-derived from the per-position rows), the
              arrays against the per-position record, and re-aggregates every reported statistic from `udq4-final.npz`.
              With `--original-dir` it also re-projects the private originals and checks the raw first-position rows;
              with `--golden-dir` it recomputes those first-position KLs against the BF16 golden.

Nothing here changes a score: the aggregation functions are the ones the report used (`udq4_kl.absolute_stats`).
Run from the repository root: `PYTHONPATH=. python -m phase2.quality.portable_projection verify --portable-dir ...`.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

from phase2.quality import udq4_kl as ud

FORMAT = 'udq4-kl-portable-v1'
MANIFEST = 'MANIFEST.json'
PREREG_NAME = 'udq4-kl-prereg.json'
TEXT_SUFFIXES = {'.json', '.log', '.md', '.txt'}
HOME_RE = re.compile(rb'(?:/home|/Users)/[^/\s"\'\\]+')
# (pattern, token): longest-prefix first; any home path left after these is an error, never silently kept.
RULES = (
    (re.compile(r'(?:/home|/Users)/[^/\s"\'\\]+/m1moe/llama\.cpp'), '$LLAMA_CPP'),
    (re.compile(r'(?:/home|/Users)/[^/\s"\'\\]+/m1moe/models/[^/\s"\'\\]+/UD-Q4_K_XL'), '$GGUF_DIR'),
)
TOKENS = {
    '$LLAMA_CPP': 'root of the pinned llama.cpp checkout on the scoring worker (build tree under build/bin)',
    '$GGUF_DIR': 'directory on the scoring worker holding the two UD-Q4_K_XL GGUF shards',
}
# JSON key names (never values) whose spelling matches generic secret-scanner patterns although they hold public data: the
# sha256 of the tokenizer files and the names of GGUF metadata fields. Renamed in `.json` files only; every rename is recorded
# in the file's `redactions` and re-derived by `verify --original-dir`.
KEY_RENAMES = {
    'gguf_key': 'gguf_name',
    'tiktoken_model_sha256': 'bpe_ranks_file_sha256',
    'tokenizer_config_sha256': 'tok_config_sha256',
}
KEY_RENAME_REASON = 'public digest or GGUF metadata field name; renamed because secret scanners match the original spelling'
EXCLUDED = {
    'run/ud_logit_rows/payload.bin': 'raw fp32 logit rows (20 rows x 248320); kept private, pinned by ud_logit_rows/index.json',
}
SOURCE = ('phase2/quality/udq4_kl.py', 'phase2/quality/gguf_identity.py', 'phase2/quality/llama_logit_stream.cpp',
          'phase2/quality/tests/test_udq4_kl.py')
PRIVATE_BINARY_NOTE = ('compiled `llama_logit_stream` (not shipped): its sha256 is pinned by the prereg '
                       '(`runtime.tool_binary_sha256`) and the first-position row index')
FLOAT_REL = 1e-12


# ---- helpers ----------------------------------------------------------------------------------------------------------
def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def project_bytes(rel: str, data: bytes) -> tuple[bytes, list[dict]]:
    """Return (portable bytes, redactions). Raises if a home path would survive."""
    if Path(rel).suffix not in TEXT_SUFFIXES:
        if HOME_RE.search(data):
            raise ValueError(f'{rel}: binary file contains a home path; cannot project')
        return data, []
    text, red = data.decode('utf-8'), []
    for rx, token in RULES:
        text, n = rx.subn(token, text)
        if n:
            red.append({'token': token, 'count': n})
    if Path(rel).suffix == '.json':
        for old, new in KEY_RENAMES.items():
            text, n = re.subn(rf'"{re.escape(old)}"(?=\s*:)', f'"{new}"', text)
            if n:
                red.append({'key': old, 'renamed_to': new, 'count': n})
    out = text.encode('utf-8')
    if HOME_RE.search(out):
        raise ValueError(f'{rel}: an absolute home path remains after projection')
    return out, red


def portable_rel(rel: str, projected: bool) -> str:
    p = Path('prereg') / rel if rel == PREREG_NAME else Path(rel)
    return (p.with_name(p.stem + '.portable' + p.suffix) if projected else p).as_posix()


def read_sums(root: Path) -> dict[str, str]:
    out = {}
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        sha, name = line.split(None, 1)
        out[name.strip().removeprefix('./')] = sha
    return out


def sidecar_sha(root: Path) -> str:
    return (root / f'{PREREG_NAME}.sha256').read_text().split()[0]


def close(a, b, path='') -> list[str]:
    """Structural equality: ints/strings/bools exact, floats within FLOAT_REL. Returns the mismatching paths."""
    if isinstance(a, dict) and isinstance(b, dict):
        bad = [f'{path}/{k}' for k in set(a) ^ set(b)]
        for k in a.keys() & b.keys():
            bad += close(a[k], b[k], f'{path}/{k}')
        return bad
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f'{path}[len]']
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in close(x, y, f'{path}[{i}]')]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return [path]
        if math.isnan(a) and math.isnan(b):
            return []
        return [] if math.isclose(a, b, rel_tol=FLOAT_REL, abs_tol=1e-15) else [path]
    return [] if a == b else [path]


def replay_chain(positions: dict, lock: list[dict]) -> tuple[str, int]:
    """Re-derive the reduction chain digest from the per-position record (stream order: locked prompts, then the repeat pass)."""
    h, n = hashlib.sha256(ud.CHAIN_SEED), 0
    order = [p['name'] for p in lock] + [ud.DETERMINISM_PROMPT]   # repeat-pass rows are bitwise the main pass (checked by verify)
    for pi, name in enumerate(order):
        r = positions['prompts'][name]
        for pos, sha, kl in zip(r['position'], r['row_sha256'], r['kl']):
            h.update(ud.HDR.pack(ud.MAGIC_ROW, pi, pos, ud.N_VOCAB) + bytes.fromhex(sha) + struct.pack('<d', kl))
            n += 1
    return h.hexdigest(), n


# ---- project ----------------------------------------------------------------------------------------------------------
def source_entry(rel: str, tree_root: Path, snapshot_root: Path, prereg_code: dict) -> dict:
    tree = tree_root / rel
    snap = snapshot_root / Path(rel).relative_to('phase2/quality')
    t, s = tree.read_bytes(), snap.read_bytes()
    e = {'path': rel, 'measured_sha256': sha_bytes(s), 'tree_sha256': sha_bytes(t)}
    if t == s:
        e['relation'] = 'identical'
        return e
    tl, sl = t.decode().splitlines(), s.decode().splitlines()
    delta = []
    if len(tl) == len(sl):
        for i, (a, b) in enumerate(zip(sl, tl), 1):
            if a != b:
                delta.append({'line': i, 'measured_line_sha256': sha_bytes(a.encode()), 'tree_line_sha256': sha_bytes(b.encode()),
                              'code_part_equal': a.split('#')[0] == b.split('#')[0] and '#' in a and '#' in b})
    e['relation'] = 'comment-only-delta' if delta and all(d['code_part_equal'] for d in delta) else 'different'
    e['delta'] = delta
    e['note'] = ('the committed driver differs from the measured driver only in the listed comment line(s); it is NOT the '
                 'file whose digest the prereg froze, so `udq4_kl.py run` against that prereg refuses by design')
    return e


def cmd_project(args) -> int:
    root, out = Path(args.original_dir), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; the portable view is written once')
    sums = read_sums(root)
    for name, sha in sums.items():
        if ud.sha_file(root / name) != sha:
            raise ValueError(f'private original {name} does not match SHA256SUMS')
    pre_sha = sidecar_sha(root)
    if sums[PREREG_NAME] != pre_sha:
        raise ValueError('prereg sidecar differs from SHA256SUMS')
    prereg = ud.load_json(root / PREREG_NAME)
    meta = ud.load_json(root / 'run/udq4-run-meta.json')
    if meta['prereg_sha256'] != pre_sha:
        raise ValueError('run meta was made under a different prereg')
    files, excluded = [], []
    for name in sorted(sums):
        if name.startswith('source/') or name == f'{PREREG_NAME}.sha256':
            continue
        if name in EXCLUDED:
            excluded.append({'path': name, 'original_sha256': sums[name], 'bytes': (root / name).stat().st_size, 'reason': EXCLUDED[name]})
            continue
        raw = (root / name).read_bytes()
        data, red = project_bytes(name, raw)
        dest = portable_rel(name, bool(red))
        (out / dest).parent.mkdir(parents=True, exist_ok=True)
        (out / dest).write_bytes(data)
        e = {'path': dest, 'kind': 'projected' if red else 'identical', 'original_path': name, 'original_sha256': sums[name],
             'original_bytes': len(raw), 'portable_sha256': sha_bytes(data), 'portable_bytes': len(data)}
        if red:
            e['redactions'] = red
        files.append(e)
    tool = prereg['runtime']['tool_binary_sha256']
    excluded.append({'path': 'bin/llama_logit_stream', 'original_sha256': tool, 'reason': PRIVATE_BINARY_NOTE})
    code = prereg['code']
    pins = {'phase2/quality/udq4_kl.py': code['udq4_kl_py_sha256'], 'phase2/quality/gguf_identity.py': code['gguf_identity_py_sha256']}
    source = []
    for rel in SOURCE:
        e = source_entry(rel, Path(args.repo), root / 'source', code)
        if rel in pins and e['measured_sha256'] != pins[rel]:
            raise ValueError(f'private snapshot of {rel} is not the source the prereg froze')
        source.append(e)
    for rel, key in (('phase1/reference/metrics.py', 'phase1_metrics_sha256'), ('phase2/bitplane/quality_gate.py', 'quality_gate_sha256')):
        source.append({'path': rel, 'measured_sha256': code[key], 'tree_sha256': ud.sha_file(Path(args.repo) / rel),
                       'relation': 'identical' if ud.sha_file(Path(args.repo) / rel) == code[key] else 'different'})
    manifest = {
        'format': FORMAT,
        'statement': ('Public-safe view of the UD-Q4_K_XL absolute KL evidence. Digests named `original_*` are those of the exact '
                      'private bytes the run produced and the scoring was locked with; `portable_*` digests are those of the files '
                      'in this directory. `identical` files are byte-for-byte the originals; `projected` files differ only by the '
                      'listed home-path token substitutions and JSON key renames (values are never changed).'),
        'scoring_lock': {'prereg_original_sha256': pre_sha, 'prereg_status': prereg['status'],
                         'note': 'the run meta and the receipt embed this digest; the projected prereg has a different digest by design'},
        'tokens': {t: TOKENS[t] for t in TOKENS},
        'key_renames': {k: {'to': v, 'reason': KEY_RENAME_REASON} for k, v in KEY_RENAMES.items()},
        'headline': {'chain_digest_sha256': meta['chain_digest_sha256'], 'rows_reduced': meta['rows_reduced'],
                     'final_npz_sha256': meta['final_npz_sha256'], 'positions_json_sha256': meta['positions_json_sha256']},
        'files': files, 'excluded': excluded, 'source': source,
    }
    ud.write_json(out / MANIFEST, manifest)
    print(f'portable view written: {len(files)} files ({sum(f["kind"] == "projected" for f in files)} projected), {len(excluded)} excluded')
    return 0


# ---- verify -----------------------------------------------------------------------------------------------------------
class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail='', warn=False):
        self.rows.append({'check': name, 'status': 'pass' if ok else ('warn' if warn else 'fail'), 'detail': detail})
        return ok

    def skip(self, name, why):
        self.rows.append({'check': name, 'status': 'skip', 'detail': why})

    @property
    def failed(self):
        return [r for r in self.rows if r['status'] == 'fail']


def verify_manifest(c: Checks, d: Path, man: dict):
    c.add('manifest format', man.get('format') == FORMAT, str(man.get('format')))
    listed = {f['path'] for f in man['files']} | {MANIFEST}
    on_disk = {p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}
    extra = sorted(on_disk - listed - {'NOTES.md'})
    c.add('no unlisted files', not extra and listed - on_disk == set(), f'extra={extra} missing={sorted(listed - on_disk)}')
    bad = []
    for f in man['files']:
        p = d / f['path']
        if not p.is_file() or ud.sha_file(p) != f['portable_sha256'] or p.stat().st_size != f['portable_bytes']:
            bad.append(f['path'])
        if f['kind'] == 'identical' and f['portable_sha256'] != f['original_sha256']:
            bad.append(f['path'] + ' (identical but digests differ)')
        if f['kind'] == 'projected' and not f.get('redactions'):
            bad.append(f['path'] + ' (projected without redactions)')
    c.add('portable digests', not bad, f'{len(man["files"])} files; bad={bad}')
    leaks = [f['path'] for f in man['files'] if (d / f['path']).is_file() and HOME_RE.search((d / f['path']).read_bytes())]
    c.add('no absolute home path in any file', not leaks, str(leaks))
    old = [f['path'] for f in man['files'] if f['path'].endswith('.json') and (d / f['path']).is_file()
           and any(f'"{k}"'.encode() in (d / f['path']).read_bytes() for k in KEY_RENAMES)]
    c.add('renamed JSON keys carry only their portable spelling', not old, str(old))
    c.add('excluded files absent', not any((d / e['path']).exists() for e in man['excluded']), str([e['path'] for e in man['excluded']]))


def verify_replay(c: Checks, d: Path, man: dict, lock_path: Path, base_final: Path | None, paired_check: bool):
    by = {f['original_path']: f for f in man['files']}
    pre_sha = man['scoring_lock']['prereg_original_sha256']
    prereg = ud.load_json(d / by[PREREG_NAME]['path'])
    meta = ud.load_json(d / by['run/udq4-run-meta.json']['path'])
    rec = ud.load_json(d / by['run/udq4-receipt.json']['path'])
    pos = ud.load_json(d / by['run/udq4-positions.json']['path'])
    npz = d / by['run/udq4-final.npz']['path']
    lock_doc = ud.load_json(lock_path)
    lock = lock_doc['prompts']
    def o(n):
        return by[n]['original_sha256']
    c.add('lock file is the preregistered prompt lock', ud.sha_file(lock_path) == prereg['reference']['prompt_lock_sha256'], str(lock_path))
    c.add('run meta -> prereg/final/positions/prompts digests',
          meta['prereg_sha256'] == pre_sha and meta['final_npz_sha256'] == o('run/udq4-final.npz') and
          meta['positions_json_sha256'] == o('run/udq4-positions.json') and meta['prompts_file_sha256'] == o('run/prompts.m1p'),
          'digests embedded in the run meta equal the manifest original digests')
    rr = rec['reduction_receipt']
    c.add('receipt -> prereg/meta digests', rec['prereg_sha256'] == pre_sha and rr['chain_digest_sha256'] == meta['chain_digest_sha256'] and
          rr['final_npz_sha256'] == meta['final_npz_sha256'] and rr['positions_json_sha256'] == meta['positions_json_sha256'] and
          rr['rows_reduced'] == meta['rows_reduced'] and rec['status'] == 'measured', f'status={rec["status"]}')
    c.add('prereg pins the measured binary and rows index',
          meta['command'][0].endswith('llama_logit_stream') and
          ud.load_json(d / by['run/ud_logit_rows/index.json']['path'])['tool_binary_sha256'] == prereg['runtime']['tool_binary_sha256'],
          prereg['runtime']['tool_binary_sha256'])
    cov = meta['coverage']
    c.add('coverage complete, no non-finite rows', cov['complete'] and cov['non_finite_rows'] == 0 and cov['positions_with_rows'] == prereg['reference']['positions'],
          f'{cov["positions_with_rows"]} positions, {cov["prompts_with_rows"]} prompts')
    rp = pos['repeat_pass']['rows']
    main = pos['prompts'][ud.DETERMINISM_PROMPT]
    same = len(rp) == len(main['position']) and [r['position'] for r in rp] == main['position'] and all(r['identical'] for r in rp)
    c.add('repeat pass bitwise identical (chain replay premise)', same, f'{len(rp)} rows')
    digest, n = replay_chain(pos, lock)
    c.add('reduction chain replayed from per-position rows', digest == meta['chain_digest_sha256'] and n == meta['rows_reduced'], f'{n} rows -> {digest}')
    a = np.load(npz)
    arrays_ok, count_ok = True, True
    for p in lock:
        r = pos['prompts'][p['name']]
        k, t = np.asarray(a[f'kl_g/{ud.VARIANT}/{p["name"]}']), np.asarray(a[f'top1_g/{ud.VARIANT}/{p["name"]}'])
        arrays_ok &= bool(np.array_equal(k, np.asarray(r['kl'], dtype=np.float64)) and np.array_equal(t, np.asarray(r['top1'], dtype=bool)))
        count_ok &= len(r['position']) == p['n_eval_positions'] and k.shape == (p['n_eval_positions'],)
    c.add('final arrays equal the per-position record', arrays_ok, 'kl and top-1 per prompt')
    c.add('per-prompt eval position counts equal the lock', count_ok, f'{sum(p["n_eval_positions"] for p in lock)} positions')
    pop = ud.load_pop(npz, ud.VARIANT, lock)
    bad = close(ud.absolute_stats(pop, lock), rec['absolute'])
    c.add('absolute statistics re-aggregated from final.npz', not bad, f'mismatch={bad}')
    mass = {k: np.concatenate([np.asarray(v[f'pad_mass_{k}'], dtype=np.float64) for v in pos['prompts'].values()]) for k in ('golden', 'candidate')}
    bad = close({k: {'max': float(m.max()), 'mean': float(m.mean()), 'positions': int(m.size)} for k, m in mass.items()},
                {k: rec['padding_columns'][f'{k}_mass'] for k in mass})
    c.add('padding-column mass re-aggregated', not bad, f'mismatch={bad}')
    if base_final is None or not Path(base_final).exists():
        c.skip('base pack comparison', 'base-pack final.npz not available')
    elif ud.sha_file(base_final) != prereg['base_pack_reference']['final_npz_sha256']:
        c.add('base pack comparison', False, 'base final.npz differs from the preregistered digest')
    else:
        base = ud.load_pop(Path(base_final), 'q4', lock)
        c.add('base pack statistics re-aggregated', not close(ud.absolute_stats(base, lock), rec['base_pack']), 'informational comparison arm')
        if paired_check:
            from phase2.bitplane.quality_gate import paired
            got = paired(pop, base, lock, ud.N_BOOT, ud.BOOT_SEED)
            c.add('paired base-minus-UD bootstrap replayed', not close(got, rec['paired_basepack_minus_ud']), f'{ud.N_BOOT} resamples seed {ud.BOOT_SEED}')
    return pos


def verify_source(c: Checks, man: dict, repo: Path, private: Path | None):
    for e in man['source']:
        tree = ud.sha_file(repo / e['path']) if (repo / e['path']).exists() else None
        c.add(f'source tree {e["path"]} unchanged since packaging', tree == e['tree_sha256'], f'{e["relation"]}', warn=True)
        if e['relation'] == 'identical':
            c.add(f'source tree {e["path"]} equals the measured source', tree == e['measured_sha256'], '', warn=True)
        if private is not None and e['path'].startswith('phase2/quality/'):
            snap = private / 'source' / Path(e['path']).relative_to('phase2/quality')
            if snap.is_file():
                c.add(f'private snapshot {e["path"]} is the measured source', ud.sha_file(snap) == e['measured_sha256'], '')
                if e['relation'] == 'comment-only-delta':
                    cur = source_entry(e['path'], repo, private / 'source', {})
                    c.add(f'comment-only delta {e["path"]} re-derived', cur['relation'] == e['relation'] and cur.get('delta') == e['delta'] and cur['tree_sha256'] == e['tree_sha256'], f'lines {[x["line"] for x in e["delta"]]}', warn=True)


def verify_private(c: Checks, d: Path, man: dict, root: Path, pos: dict, golden: Path | None, prereg: dict):
    sums = read_sums(root)
    c.add('private originals match SHA256SUMS', all(ud.sha_file(root / n) == s for n, s in sums.items()), f'{len(sums)} files')
    c.add('scoring lock equals the original prereg sidecar', sidecar_sha(root) == man['scoring_lock']['prereg_original_sha256'] and
          sums[PREREG_NAME] == sidecar_sha(root), sidecar_sha(root))
    bad = []
    for f in man['files']:
        raw = (root / f['original_path']).read_bytes()
        data, red = project_bytes(f['original_path'], raw)
        if sha_bytes(raw) != f['original_sha256'] or sha_bytes(data) != f['portable_sha256'] or (red or None) != f.get('redactions') or \
                (d / f['path']).read_bytes() != data:
            bad.append(f['path'])
    c.add('portable view re-derived from the private originals', not bad, f'bad={bad}')
    idx = ud.load_json(root / 'run/ud_logit_rows/index.json')
    payload = root / 'run/ud_logit_rows/payload.bin'
    c.add('raw row payload digest', ud.sha_file(payload) == idx['payload_sha256'] == man['excluded'][0]['original_sha256'], idx['payload_sha256'])
    mm = np.memmap(payload, dtype=np.uint8, mode='r')
    slices_ok, rows = True, {}
    for case in idx['cases']:
        blob = bytes(mm[case['offset']:case['offset'] + case['bytes']])
        r = pos['prompts'][case['name']]
        slices_ok &= sha_bytes(blob) == case['sha256'] == r['row_sha256'][0] and case['eval_position'] == r['position'][0]
        rows[case['name']] = np.frombuffer(blob, dtype='<f4')
    c.add('first-position rows hash to the per-position record', slices_ok, f'{len(idx["cases"])} rows')
    if golden is None:
        c.skip('first-position KL recomputed against the BF16 golden', 'no --golden-dir')
        return
    import torch
    from safetensors import safe_open

    from phase1.reference.metrics import kl_from_logp, log_softmax64
    ref = prereg['reference']
    if ud.sha_file(golden / 'golden' / 'final.safetensors') != ref['golden_final_sha256']:
        c.add('golden is the preregistered golden', False, 'final.safetensors digest differs')
        return
    worst, top_ok = 0.0, True
    with safe_open(str(golden / 'golden' / 'final.safetensors'), 'pt') as g:
        for name, row in rows.items():
            lp_g = log_softmax64(g.get_tensor(f'{name}/logits')[0].float())
            lp_c = log_softmax64(torch.from_numpy(row.astype(np.float32, copy=True)))
            worst = max(worst, abs(float(kl_from_logp(lp_g, lp_c)) - pos['prompts'][name]['kl'][0]))
            top_ok &= (int(lp_c.argmax()) == int(lp_g.argmax())) == pos['prompts'][name]['top1'][0]
    c.add('first-position KL recomputed against the BF16 golden', worst <= 1e-9 and top_ok, f'max abs diff {worst:.3g}')


def cmd_verify(args) -> int:
    d = Path(args.portable_dir)
    man = ud.load_json(d / MANIFEST)
    c = Checks()
    verify_manifest(c, d, man)
    pos = None
    if not c.failed:
        pos = verify_replay(c, d, man, Path(args.lock), Path(args.base_final) if args.base_final else None, not args.skip_paired)
    verify_source(c, man, Path(args.repo), Path(args.original_dir) if args.original_dir else None)
    if args.original_dir and pos is not None:
        by = {f['original_path']: f for f in man['files']}
        verify_private(c, d, man, Path(args.original_dir), pos, Path(args.golden_dir) if args.golden_dir else None,
                       ud.load_json(d / by[PREREG_NAME]['path']))
    else:
        c.skip('private original checks', 'no --original-dir')
    w = max(len(r['check']) for r in c.rows)
    for r in c.rows:
        print(f'{r["status"].upper():5} {r["check"]:<{w}}  {r["detail"]}')
    summary = {s: sum(r['status'] == s for r in c.rows) for s in ('pass', 'warn', 'fail', 'skip')}
    print('summary', summary)
    if args.json:
        ud.write_json(Path(args.json), {'portable_dir': d.name, 'summary': summary, 'checks': c.rows})
    return 1 if c.failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('project', help='derive the portable view from the private original tree')
    s.add_argument('--original-dir', type=Path, required=True, help='private tree with SHA256SUMS, run/, source/ and the prereg')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--repo', type=Path, default=ud.REPO)
    s.set_defaults(fn=cmd_project)
    s = sub.add_parser('verify', help='check and replay the portable view')
    s.add_argument('--portable-dir', type=Path, required=True)
    s.add_argument('--repo', type=Path, default=ud.REPO)
    s.add_argument('--lock', type=Path, default=ud.LOCK)
    s.add_argument('--base-final', type=Path, default=ud.BASE_FINAL)
    s.add_argument('--skip-paired', action='store_true', help='skip the 10000-resample bootstrap replay')
    s.add_argument('--original-dir', type=Path, default=None, help='private originals: also re-project and check the raw first-position rows')
    s.add_argument('--golden-dir', type=Path, default=None, help='BF16 golden reference dir: also recompute the first-position KLs')
    s.add_argument('--json', type=Path, default=None)
    s.set_defaults(fn=cmd_verify)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
