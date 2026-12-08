"""Run offline on M5: python -m phase2.oracle.build DEST, using the checked native slices."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path

import torch

from phase1.reference import model as ref
from phase2.oracle.forward import capture
from phase2.oracle.store import emit
from phase2.oracle.weights import affine, make_layer, raw

FIX = Path(__file__).resolve().parents[1] / 'fixtures'


def build_layer(i, out):
    root = FIX/f'L{i:02d}'
    index = json.loads((root/'index.json').read_bytes())
    ts = index['tensors']
    cfg = ref.load_text_config(FIX/'common')
    with (root/'payload.bin').open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
        if hashlib.sha256(mm).hexdigest() != index['payload']['sha256']:
            raise ValueError('fixture does not match its manifest')
        def b(k):
            t = ts[k]; return memoryview(mm)[t['offset']:t['offset']+t['bytes']]
        def tensor(k):
            t = ts[k]; return raw(b(k), t['dtype'], t['shape'])
        resident, experts, ple = {}, {}, {}
        prefix = f'layers.{i}.'
        for k,t in ts.items():
            if not k.startswith(prefix): continue
            if t['role'] == 'raw_param':
                resident[k[len(prefix):]] = tensor(k)
            elif t.get('plane') == 'q' and 'affine' in t:
                a = t['affine']; name = a['base'][len(prefix):]
                w = affine(*(b(a['planes'][j]) for j in ('q','scale','bias')),a['rows'],a['cols'],a['bits'])
                if name.startswith('experts.'):
                    _,n,projection = name.split('.'); experts.setdefault(int(n), {})[projection] = w
                elif 'row_ids' in a:
                    ple.update(zip(tensor(a['row_ids']).tolist(), w.unbind(), strict=True))
                else:
                    resident[name] = w.reshape(t['orig_shape'])
        hidden = tensor('in.hidden')[None]; ids = tensor('in.input_ids')[None]
        golden_y, golden_k = tensor('ref.hidden'), tensor('ref.router_topk')
    layer = make_layer(cfg,i,resident,{j:(w['gate_up'],w['down']) for j,w in experts.items()},ple)
    vals = capture(cfg,layer,hidden,ids)
    pred = vals['layer.out'].squeeze(0); err = pred - golden_y
    picks = vals['moe.router.out.2']; identical = picks.sort(-1).values.eq(golden_k.sort(-1).values).all(-1)
    metrics = dict(bf16_layer_output_max_abs=float(err.abs().max()),
                   bf16_layer_output_relative_l2=float(err.norm()/golden_y.norm()),
                   exact_top8_sets=int(identical.sum()), tokens=ids.numel(),
                   bf16_comparison='Native quantization plus fp32 compute drift, not GPU implementation error')
    emit(out/root.name,index,vals,metrics)
    return metrics


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--layers',type=int,nargs='+',default=[0,1,2,3])
    a = ap.parse_args(); torch.set_num_threads(2)
    failures = []
    for i in a.layers:
        try: print(i,build_layer(i,a.dest),flush=True)
        except ValueError as e: failures.append(f'L{i:02d}: {e}')
    if failures: raise SystemExit('\n'.join(failures))
