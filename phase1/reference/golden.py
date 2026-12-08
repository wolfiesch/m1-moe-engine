"""Golden capture: the BF16 HF forward, streamed layer-major over the locked prompts.

Compute is the unmodified `Qwen4MoeText*` module code in BF16 (eager expert loop, sdpa attention, no KV/conv cache,
`attention_mask=None`, exact HF router with top-k taken on fp32 probabilities); only the weight lifetime differs
(`model.py`). Output tree under `<out>/golden/`:

    inputs.safetensors          {prompt}/input_ids int64 [T], {prompt}/embeddings bf16 [T, hidden]
    layers/LXX.safetensors      {prompt}/hidden bf16 [T|n_eval, hc*hidden]   stream after decoder layer XX
                                {prompt}/router_logits [T, experts], {prompt}/router_topk int16 [T, top_k]
                                layer 1 (PLE) adds {prompt}/ple_ngram_ids int64 [T, heads], {prompt}/ple_embeddings
    final.safetensors           {prompt}/mixer bf16 [T, hidden], {prompt}/eval_positions int64 [n_eval],
                                {prompt}/logits bf16 [n_eval, vocab]
    progress.json               resume ledger (per file sha256), removed from the contract once manifest.json exists
    manifest.json               complete record: identities, shapes, dtypes, hashes, omissions, timings, peak RSS
"""
from __future__ import annotations

import json
import shutil
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import model as M
from .common import (
    Run,
    file_record,
    identity_key,
    prompts_digest,
    save_tensors,
    versions,
    write_json,
)

FORMAT = 'm1-golden-v1'
DTYPE = torch.bfloat16
LOGIT_CHUNK = 64


def golden_key(run: Run) -> dict:
    a = run.args
    return {'format': FORMAT, 'dtype': 'bfloat16', 'hidden_positions': a.hidden_positions,
            'hash_tensors': bool(a.hash_tensors), 'prompts': prompts_digest(run.prompts),
            'source': identity_key(run.identity), 'tokenizer_sha256': run.tokenizer_sha256}


def write_prompts(run: Run) -> dict:
    """`<out>/prompts.json`: the exact token ids and eval positions every stage works from."""
    path = run.out / 'prompts.json'
    doc = {'version': run.prompt_lock.get('version'), 'lock_verified': run.prompt_lock_verified,
           'tokenizer_sha256': run.tokenizer_sha256, 'prompts': run.prompts}
    if path.exists():
        old = json.loads(path.read_text())
        if old['prompts'] != json.loads(json.dumps(run.prompts)):
            raise ValueError(f'{path} holds a different prompt set than this run; use a fresh --out')
    else:
        write_json(path, doc)
    return file_record(path)


def load_progress(run: Run, gdir, key: dict) -> dict:
    path = gdir / 'progress.json'
    if path.exists():
        prog = json.loads(path.read_text())
        if prog['key'] != key:
            raise ValueError(f'{path} was written for a different configuration (prompt set, source, '
                             f'--hidden-positions or --hash-tensors); use a fresh --out')
        return prog
    return {'key': key, 'inputs': None, 'layers': {}, 'state': None, 'tensor_sha256': {}, 'layer_seconds': {},
            'files': {}}


def _verify_resume(gdir, prog: dict):
    done = sorted(int(k) for k in prog['layers'])
    if done != list(range(len(done))):
        raise ValueError('progress.json layers are not contiguous from 0')
    for k, rec in prog['layers'].items():
        p = gdir / 'layers' / f'L{int(k):02d}.safetensors'
        if not p.exists() or p.stat().st_size != rec['bytes']:
            raise ValueError(f'resume: {p} missing or truncated; delete {gdir} to restart')
    if prog['inputs'] is not None and (gdir / 'inputs.safetensors').stat().st_size != prog['inputs']['bytes']:
        raise ValueError('resume: inputs.safetensors truncated')


def run_golden(run: Run) -> dict:
    args, cfg, src = run.args, run.cfg, run.src
    gdir = run.out / 'golden'
    key = golden_key(run)
    manifest_path = gdir / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get('complete') and old['key'] == key:
            run.log('golden: complete manifest present, nothing to do')
            return old
        raise ValueError(f'{manifest_path} exists for a different configuration; use a fresh --out')
    gdir.mkdir(parents=True, exist_ok=True)
    prompts_record = write_prompts(run)
    prog = load_progress(run, gdir, key)
    _verify_resume(gdir, prog)
    t_start = time.time()
    prog.setdefault('started_unix', t_start)
    names = [p['name'] for p in run.prompts]
    by_name = run.prompts_by_name
    ids = {n: torch.tensor([by_name[n]['ids']]) for n in names}
    pos = {n: torch.tensor(by_name[n]['eval_positions'], dtype=torch.long) for n in names}
    run.log(f'golden: {len(names)} prompts, {sum(len(by_name[n]["ids"]) for n in names)} tokens, '
            f'{cfg.num_hidden_layers} layers, resume from layer {len(prog["layers"])}')

    audit = M.audit_checkpoint(src, cfg)
    if audit['problems'] or audit['unclassified_tensors']:
        raise ValueError(f'checkpoint audit failed: {audit["problems"][:5]} {audit["unclassified_tensors"][:5]}')

    embeds = {n: M.embed_tokens(src, ids[n], DTYPE) for n in names}
    if prog['inputs'] is None:
        tensors = {}
        for n in names:
            tensors[f'{n}/input_ids'] = ids[n][0]
            tensors[f'{n}/embeddings'] = embeds[n][0]
        prog['inputs'] = save_tensors(gdir / 'inputs.safetensors', tensors, {'format': FORMAT})
        write_json(gdir / 'progress.json', prog)
    rotary = M.make_rotary(cfg)
    ctx = {n: M.build_context(cfg, rotary, ids[n], embeds[n]) for n in names}

    start = len(prog['layers'])
    if start == 0:
        h = {n: M.initial_stream(embeds[n], cfg.hc_count) for n in names}
    else:
        state = prog['state']
        sp = gdir / 'state' / 'stream.safetensors'
        if state is None or state['layer'] != start - 1 or file_record(sp)['sha256'] != state['sha256']:
            raise ValueError('resume: rolling state does not match the last completed layer; delete golden/ to restart')
        loaded = load_file(str(sp))
        h = {n: loaded[n].unsqueeze(0) for n in names}
        del loaded

    for idx in range(start, cfg.num_hidden_layers):
        t0 = time.time()
        ll = M.load_layer(src, cfg, idx, DTYPE, hash_tensors=args.hash_tensors)
        layer = ll.layer
        caps: dict = {}
        hooks = [layer.mlp.gate.register_forward_hook(lambda m, a, o: caps.update(router=(o[0].detach(), o[2].detach())))]  # noqa: B023
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding.record = True
            hooks.append(layer.ple.ple_embedding.register_forward_hook(lambda m, a, o: caps.update(ple=o.detach())))  # noqa: B023
        rec: dict[str, torch.Tensor] = {}
        for n in names:
            caps.clear()
            h[n] = M.run_layer(layer, h[n], ctx[n])
            rec[f'{n}/hidden'] = h[n][0] if args.hidden_positions == 'all' else h[n][0][pos[n]]
            logits, topk = caps['router']
            rec[f'{n}/router_logits'] = logits.reshape(-1, cfg.num_experts)
            rec[f'{n}/router_topk'] = topk.reshape(-1, cfg.num_experts_per_tok).to(torch.int16)
            if layer.ple is not None:
                t = ids[n].shape[1]
                rec[f'{n}/ple_ngram_ids'] = layer.ple.ple_embedding.ngram_embedding.last_ids.reshape(t, -1)
                rec[f'{n}/ple_embeddings'] = caps['ple'][0]
            run.guard.check(f'golden layer {idx} prompt {n}')
        for hk in hooks:
            hk.remove()
        layer_rec = save_tensors(gdir / 'layers' / f'L{idx:02d}.safetensors', rec,
                                 {'format': FORMAT, 'layer': str(idx), 'hidden_positions': args.hidden_positions,
                                  'dtype': 'bfloat16'})
        state_rec = save_tensors(gdir / 'state' / 'stream.safetensors', {n: h[n][0] for n in names},
                                 {'format': FORMAT, 'after_layer': str(idx)})
        prog['layers'][str(idx)] = layer_rec
        prog['state'] = {'layer': idx, 'sha256': state_rec['sha256']}
        prog['tensor_sha256'].update(ll.tensor_sha256)
        prog['layer_seconds'][str(idx)] = round(time.time() - t0, 3)
        prog['peak_rss_gib'] = max(prog.get('peak_rss_gib', 0.0), run.guard.peak)
        write_json(gdir / 'progress.json', prog)
        del layer, ll, rec
        run.log(f'golden: layer {idx} done in {prog["layer_seconds"][str(idx)]:.1f}s')

    # ---- final: hyper-connection mixer and logits at the eval positions --------------------------------------------
    mixer = M.load_mixer(src, cfg, DTYPE)
    head = M.load_lm_head(src, DTYPE)
    final: dict[str, torch.Tensor] = {}
    for n in names:
        m = M.run_mixer(mixer, h[n])[0]
        final[f'{n}/mixer'] = m
        final[f'{n}/eval_positions'] = pos[n]
        rows = m[pos[n]]
        final[f'{n}/logits'] = torch.cat([F.linear(rows[i:i + LOGIT_CHUNK], head)
                                          for i in range(0, rows.shape[0], LOGIT_CHUNK)])
        run.guard.check(f'golden final {n}')
    final_rec = save_tensors(gdir / 'final.safetensors', final, {'format': FORMAT, 'dtype': 'bfloat16'})
    if args.hash_tensors:
        import hashlib
        for name in [f'{M.LM_PREFIX}hyper_connection_mixer.{k}' for k in mixer.state_dict()] + ['lm_head.weight']:
            hh = hashlib.sha256()
            M._hash_tensor(hh, src.read(name))
            prog['tensor_sha256'][name] = hh.hexdigest()

    files = {'inputs.safetensors': prog['inputs'], 'final.safetensors': final_rec,
             **{f'layers/L{int(k):02d}.safetensors': v for k, v in prog['layers'].items()}}
    files['../prompts.json'] = prompts_record
    manifest = {
        'format': FORMAT, 'complete': True, 'key': key,
        'prompt_set': {'version': run.prompt_lock.get('version'), 'lock_verified': run.prompt_lock_verified,
                       'prompts': prompts_digest(run.prompts), 'prompts_file': '../prompts.json',
                       'eval_position_rule': 'position t is evaluated when token t+1 is trainable assistant output; '
                                             'thinned to at most 192 evenly spaced positions per prompt'},
        'compute': {'dtype': 'bfloat16', 'attention': 'sdpa', 'experts': 'eager (HF reference loop)',
                    'router': 'exact HF Qwen4MoeTextTopKRouter (fp32 softmax, top-k on probabilities)',
                    'kv_cache': None, 'attention_mask': None, 'hidden_positions': args.hidden_positions,
                    'logits': 'F.linear(mixer rows, lm_head) in bf16 at the eval positions, chunks of 64',
                    'stream_layout': 'hc_count * hidden contiguous per position'},
        'model': {'hidden_size': cfg.hidden_size, 'layers': cfg.num_hidden_layers, 'hc_count': cfg.hc_count,
                  'vocab_size': cfg.vocab_size, 'experts': cfg.num_experts, 'top_k': cfg.num_experts_per_tok},
        'source': run.identity, 'tokenizer_sha256': run.tokenizer_sha256, 'audit': audit,
        'files': files, 'tensor_sha256': prog['tensor_sha256'],
        'omissions': [
            {'what': 'mtp.* (multi-token-prediction head)', 'tensors': audit['unloaded_prefix_counts']['mtp'],
             'why': 'not executed by the HF text forward (ignored on load); no golden logits exist for it'},
            {'what': 'model.visual.* (vision tower)', 'tensors': audit['unloaded_prefix_counts']['visual'],
             'why': 'text-only prompts'},
            {'what': 'KV / convolution caches, padding masks, batching',
             'why': 'single-sequence prefill, attention_mask=None (HF default for unpadded input)'},
        ],
        'peak_rss_gib': round(prog.get('peak_rss_gib', 0.0), 3), 'layer_seconds': prog['layer_seconds'],
        'elapsed_s': round(time.time() - t_start, 1), 'versions': versions(),
    }
    write_json(manifest_path, manifest)
    shutil.rmtree(gdir / 'state', ignore_errors=True)
    run.log('golden: complete')
    return manifest
