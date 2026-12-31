CXX      := clang++
CXXFLAGS := -O3 -std=c++17 -arch arm64 -fobjc-arc -Wall -Wextra
# Apple asks command-line tools to link CoreGraphics so that macOS gives them a default GPU.
LDFLAGS  := -framework Metal -framework Foundation -framework CoreGraphics

BINS := build/01_vector_add build/02_bandwidth build/03_llm_matvec

# "Darwin-1" on Apple silicon, also in a Rosetta terminal. Anything else cannot run this.
PLATFORM := $(shell uname -s)-$(shell /usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null)

.PHONY: all build run charts test clean check-platform

all: build

build: $(BINS)

check-platform:
	@if [ "$(PLATFORM)" != "Darwin-1" ]; then \
		echo "ERROR: m4-metal-lab needs a Mac with Apple silicon (M1 or later)." >&2; \
		echo "It uses Apple's Metal, so it does not run on Intel Macs, Linux or Windows." >&2; \
		exit 1; \
	fi

build/%: src/%.mm src/metal_utils.h | check-platform
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

run: build
	./build/01_vector_add kernels/01_vector_add.metal
	python3 scripts/py_vector_add_bench.py
	@echo ""
	./build/02_bandwidth kernels/02_bandwidth.metal
	@echo ""
	./build/03_llm_matvec kernels/03_llm_matvec.metal

charts: build
	python3 scripts/make_charts.py

test: build
	python3 tests/verify_all.py

clean:
	rm -rf build
