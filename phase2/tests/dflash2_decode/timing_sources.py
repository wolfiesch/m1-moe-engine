#!/usr/bin/env python3
"""Materialize instrumented copies of the three engine sources in a private build dir.

Use the native availability boundaries from archived M4 phase-k4-full: first
DFlash2 ID after prefill/context ingest; subsequent batches after ledger resolve
and copy to the host output; plain after writing each ID. No model work changes.
"""
import argparse
from pathlib import Path

HOOKS = {
    'src/runtime/mtp_decode.m': (
        ('        out[n++] = tok;\n', '        dflash2_timing_ready(n);\n'),
    ),
    'src/runtime/dflash2_decode.m': (
        ('    stats->prefill_s = now_s() - t0;\n', '    dflash2_timing_ready(1);\n'),
    ),
    'src/draft/spec_loop.c': (
        ('        out[v->emitted++] = next;\n', '        dflash2_timing_ready(prog->generated + v->emitted);\n'),
        ('        prog.generated += v.emitted;\n', '        if (!causal) dflash2_timing_ready(prog.generated);\n'),
    ),
    'src/runtime/self_spec_decode.m': (
        ('    stats->prefill_s = now_s() - t0;\n', '    dflash2_timing_ready(1);\n'),
        ('            out[n++] = tok;\n', '            dflash2_timing_ready(n);\n'),
        ('            n += v.emitted;\n', '            dflash2_timing_ready((uint64_t)n);\n'),
    ),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source_root', type=Path)
    ap.add_argument('output_root', type=Path, help='new private build subdirectory')
    args = ap.parse_args()
    source, output = args.source_root.resolve(), args.output_root.resolve()
    if (output == source or (output.is_relative_to(source) and
            output.relative_to(source).parts[0] in {'src', 'phase2', 'include'})):
        ap.error('output must be separate from source directories')
    generated = {}
    for name, hooks in HOOKS.items():
        text = (source / name).read_text()
        for anchor, hook in hooks:
            if text.count(anchor) != 1 or hook in text:
                ap.error(f'timing hook anchor changed in {name}: {anchor.strip()}')
            text = text.replace(anchor, anchor + hook, 1)
        generated[name] = '#include <stdint.h>\nextern void dflash2_timing_ready(uint64_t);\n\n' + text
    output.mkdir(parents=True)
    for name, text in generated.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x') as f:
            f.write(text)


if __name__ == '__main__':
    main()
