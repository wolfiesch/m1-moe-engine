CC := clang
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror
TMPDIR ?= /tmp
BUILD ?= $(TMPDIR)/m1moe-draft-tests
SRC := ../../../src/draft
LIB := $(SRC)/spec_verify.c $(SRC)/spec_state.c $(SRC)/spec_loop.c
HEADERS := $(wildcard $(SRC)/*.h) toy_model.h check.h
TESTS := test_verify test_state test_loop test_real_logits test_mtp_quant

.PHONY: all test clean
all: $(addprefix $(BUILD)/,$(TESTS))

$(BUILD):
	mkdir -p $@

$(BUILD)/%: %.c $(LIB) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -I$(SRC) -o $@ $< $(LIB) -lm -lpthread

# MTP weight quantizer: host checksums against phase1/pack/quant.py (SKIP when the MTP shard is absent).
$(BUILD)/test_mtp_quant: test_mtp_quant.c $(SRC)/mtp_weights.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -I$(SRC) -o $@ $< $(SRC)/mtp_weights.c -lm -lz

# test_real_logits needs the pinned oracle payload; run_real_logits.py checks it
# against the index digests and reports SKIP when it is absent.
test: all
	$(BUILD)/test_verify
	$(BUILD)/test_state
	$(BUILD)/test_loop
	python3 run_real_logits.py $(BUILD)/test_real_logits
	python3 test_mtp_inventory.py
	uv run --no-project --with numpy python3 test_mtp_quant.py $(BUILD)/test_mtp_quant

# The Metal witness (GPU, ~45 s, builds its own library in a temp directory): bash run_mtp.sh [PACK [MTP]]
clean:
	rm -rf $(BUILD)
