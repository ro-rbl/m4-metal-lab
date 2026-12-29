CXX      := clang++
CXXFLAGS := -O3 -std=c++17 -fobjc-arc -Wall -Wextra
LDFLAGS  := -framework Metal -framework Foundation

BINS := build/01_vector_add build/02_bandwidth build/03_llm_matvec

.PHONY: all build run charts test clean

all: build

build: $(BINS)

build/%: src/%.mm src/metal_utils.h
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
