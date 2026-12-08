"""Write sublayer oracle tensors in the same native fixture ABI as the source slices."""
import hashlib
import json
from pathlib import Path

import torch
from phase1.reference.st_reader import DTYPES


@torch.inference_mode()
def emit(dest: Path, source, tensors, metrics):
    dest.mkdir(parents=True, exist_ok=False)
    types = {v:k for k,v in DTYPES.items()}
    index = {'format':'m1moe-fixture','version':1,'pack_id':source['pack_id'],'layer':source['layer'],
             'reference':'transformers 5.27.0 eager experts, SDPA, CPU FP32 decoded native weights; unforced top-8',
             'alignment':64,'source_payload_sha256':source['payload']['sha256'],'metrics':metrics,'tensors':{}}
    digest = hashlib.sha256()
    with (dest/'payload.bin').open('xb') as fp:
        for name,t in sorted(tensors.items()):
            t = t.detach().cpu().contiguous()
            b = memoryview(t.reshape(-1).view(torch.uint8).numpy())
            pad = bytes((-fp.tell()) % 64)
            fp.write(pad); digest.update(pad)
            index['tensors'][name] = dict(dtype=types[t.dtype],shape=list(t.shape),offset=fp.tell(),
                                           bytes=b.nbytes,sha256=hashlib.sha256(b).hexdigest())
            fp.write(b); digest.update(b)
        index['payload'] = {'file':'payload.bin','bytes':fp.tell(),'sha256':digest.hexdigest()}
    (dest/'index.json').write_text(json.dumps(index,indent=2)+'\n')
