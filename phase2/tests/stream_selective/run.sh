#!/bin/sh
# Window planning of the selective streaming-prefill read-ahead: header-only, no GPU, cache files or model.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/q4-stream-selective.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
xcrun clang -std=c11 -D_DARWIN_C_SOURCE -Wall -Wextra -Werror -O1 -fsanitize=address,undefined \
    "$here/test_stream_selective.c" -o "$tmp/test_stream_selective"
"$tmp/test_stream_selective"
