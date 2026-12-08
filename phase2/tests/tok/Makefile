# Standalone build of the m1moe tokenizer / ChatML / golden-runner / budget CLI. No shared build files are touched:
# objects and the binary live in ./build. `make test` runs the whole suite (see run.sh).
CC      ?= clang
ROOT    := $(abspath ../../..)
BUILD   := $(abspath build)
CFLAGS  ?= -std=c11 -O2 -Wall -Wextra -Werror -D_DARWIN_C_SOURCE -I$(ROOT)/include -I$(ROOT)/src/tok
# ENGINE_SRC: object providing m1_engine_open/name/last_logits/close (src/tok/engine.h). Defaults to the stub that
# reports "model forward unavailable"; Main points this at a real engine to make `golden --engine` execute a model.
ENGINE_SRC ?= $(ROOT)/src/tok/engine_stub.c
TOK_SRC := $(addsuffix .c,$(addprefix $(ROOT)/src/tok/,util sha256 utf8 ucd json bpe chat prompts golden goldrun))
SRC     := $(ROOT)/src/main.c $(TOK_SRC) $(ENGINE_SRC) $(ROOT)/src/cache/budget.c
HDRS    := $(wildcard $(ROOT)/src/tok/*.h $(ROOT)/src/tok/*.inc $(ROOT)/src/cache/*.h $(ROOT)/include/*.h)

all: $(BUILD)/m1moe

$(BUILD)/m1moe: $(SRC) $(HDRS)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SRC) -lm -o $@

test: all
	./run.sh

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
