"""Take one full-vocabulary BF16 logit row from each of the locked Phase 1 prompts."""
import hashlib
import json
from pathlib import Path

from phase2.slice_fixtures import Golden, Remote, load_meta


def main():
    base = Path(__file__).resolve().parents[1]
    out = base/'oracle/results/logits'
    pm, gm, _, provenance = load_meta()
    prompts = json.loads((base/'fixtures/common/prompts.json').read_bytes())
    if not gm['complete'] or not prompts['lock_verified'] or len(prompts['prompts']) != 20:
        raise ValueError('golden or prompt lock incomplete')
    remote = Remote(); model = Golden(remote,'final.safetensors'); before = remote.stat([model.path])
    manifest = gm['files']['final.safetensors']
    ranges, cases = [], []
    for p in prompts['prompts']:
        name = p['name']; key = name+'/logits'; n = len(p['eval_positions']); h = model.header[key]
        if h['dtype'] != 'BF16' or h['shape'] != manifest['tensors'][key]['shape'] or h['shape'] != [n,pm['model']['vocab']]:
            raise ValueError(f'incompatible logit tensor {key}')
        a,_,_ = model.row_ranges(key,[0]); ranges.extend(a)
        posrange,_,_ = model.row_ranges(name+'/eval_positions',[0]); ranges.extend(posrange)
        cases.append(dict(name=name,eval_position=p['eval_positions'][0],prefix_token_count=p['eval_positions'][0]+1,
                          source_tensor=key,source_offset=a[0][1],vocab=h['shape'][1],dtype='BF16'))
    blocks = remote.pread(ranges)
    if remote.stat([model.path])!=before: raise RuntimeError('source changed during bounded reads')
    out.mkdir(parents=True,exist_ok=False)
    with (out/'payload.bin').open('xb') as f:
        for c,logits,pos in zip(cases,blocks[::2],blocks[1::2],strict=True):
            if int.from_bytes(pos,'little',signed=True)!=c['eval_position']:raise ValueError('position mismatch')
            c.update(offset=f.tell(),bytes=len(logits),sha256=hashlib.sha256(logits).hexdigest());f.write(logits)
    result = dict(format='q4-golden-logit-rows-v1',pack_id=pm['pack_id'],source_file='final.safetensors',
                  source_file_sha256_at_capture=manifest['sha256'],source_digest_scope='original complete capture; sliced via pread, full file not rehashed',
                  provenance=provenance,selection='first recorded logit position per prompt, includes every vocabulary entry',cases=cases)
    (out/'index.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'{len(cases)} prompts, {(out/"payload.bin").stat().st_size} BF16 bytes, source stat unchanged')


if __name__=='__main__':main()
