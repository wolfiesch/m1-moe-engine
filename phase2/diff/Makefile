CC := clang
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror
OUT ?= layer-diff
ROWS_OUT ?= fixture-row-check
CORE = ../../src/packfmt/internal.c
HEADERS = fixture.h diff.h ../../src/packfmt/internal.h ../../src/packfmt/packfmt.h ../../include/q4_contract.h

.PHONY: all test
all: $(OUT)

$(OUT): main.c diff.c fixture.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ main.c diff.c fixture.c $(CORE) -lm

$(ROWS_OUT): test_fixture_rows.c diff.c fixture.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ test_fixture_rows.c diff.c fixture.c $(CORE) -lm

test:
	python3 test_contract.py
