CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -pthread -Icpp/include

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHARED_EXT := dylib
    SHARED_FLAGS := -dynamiclib -fPIC
else
    SHARED_EXT := so
    SHARED_FLAGS := -shared -fPIC
endif

BUILD_DIR := build
CORE_SRCS := cpp/src/kv_block_manager.cpp cpp/src/paged_attention.cpp cpp/src/scheduler.cpp cpp/src/moe_router.cpp cpp/src/qwen_model.cpp
LIB_TARGET := $(BUILD_DIR)/libpaged_infer.$(SHARED_EXT)
TEST_TARGET := $(BUILD_DIR)/test_core
BENCH_TARGET := $(BUILD_DIR)/bench_engine

.PHONY: all lib test bench clean

all: lib test bench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

lib: $(LIB_TARGET)

$(LIB_TARGET): $(CORE_SRCS) cpp/src/c_api.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(CORE_SRCS) cpp/src/c_api.cpp -o $@

$(TEST_TARGET): $(CORE_SRCS) cpp/tests/test_core.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_SRCS) cpp/tests/test_core.cpp -o $@

$(BENCH_TARGET): $(CORE_SRCS) cpp/benchmarks/bench_engine.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_SRCS) cpp/benchmarks/bench_engine.cpp -o $@

test: $(TEST_TARGET)
	./$(TEST_TARGET)

bench: $(BENCH_TARGET)
	./$(BENCH_TARGET)

clean:
	rm -rf $(BUILD_DIR)
