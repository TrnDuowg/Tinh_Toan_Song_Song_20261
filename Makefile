# Build system for TTSS Project 20261 (C++17 / OpenMP / MS-MPI / Linux CI)

ifeq ($(OS),Windows_NT)
    EXE := .exe
    CXX := g++
    MPICXX := g++
    LDFLAGS_OS := -lpsapi
    LDFLAGS_MPI := -lmsmpi $(LDFLAGS_OS)
    IS_CMD := $(findstring Windows_NT,$(shell echo %OS%))
else
    EXE :=
    CXX := g++
    MPICXX := mpicxx
    LDFLAGS_OS :=
    LDFLAGS_MPI :=
    IS_CMD :=
endif

ifneq ($(IS_CMD),)
    MKDIR_P = if not exist "$(subst /,\,$(1))" mkdir "$(subst /,\,$(1))"
    RM_RF   = if exist "$(subst /,\,$(1))" rmdir /s /q "$(subst /,\,$(1))"
    RUN_BIN = $(subst /,\,$(1))
else
    MKDIR_P = mkdir -p $(1)
    RM_RF   = rm -rf $(1)
    RUN_BIN = ./$(1)
endif

COMMON_CXXFLAGS := -std=c++17 -Wall -Wextra -Werror -Isrc -MMD -MP

CXXFLAGS_SEQ      := $(COMMON_CXXFLAGS) -O3 -fno-tree-vectorize -DTARGET_SEQ
CXXFLAGS_SEQ_SIMD := $(COMMON_CXXFLAGS) -O3 -march=native -fopenmp-simd -D_OPENMP_SIMD -DTARGET_SEQ_SIMD
CXXFLAGS_OMP      := $(COMMON_CXXFLAGS) -O3 -march=native -fopenmp -DTARGET_OMP
CXXFLAGS_MPI      := $(COMMON_CXXFLAGS) -O3 -march=native -DTARGET_MPI
CXXFLAGS_DEBUG    := $(COMMON_CXXFLAGS) -O0 -g -D_GLIBCXX_DEBUG -fopenmp -DTARGET_DEBUG
CXXFLAGS_ASAN     := $(COMMON_CXXFLAGS) -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fopenmp -DTARGET_ASAN

LDFLAGS_SEQ       := $(LDFLAGS_OS)
LDFLAGS_SEQ_SIMD  := $(LDFLAGS_OS)
LDFLAGS_OMP       := -fopenmp $(LDFLAGS_OS)
LDFLAGS_DEBUG     := -fopenmp $(LDFLAGS_OS)
LDFLAGS_ASAN      := -fsanitize=address,undefined -fopenmp $(LDFLAGS_OS)

# Source presence guards (allow Milestone 1/2 to build cleanly before A1/A2 sources exist)
TEST_COMMON_SRC     := $(wildcard tests/test_common.cpp)
TEST_COMMON_MPI_SRC := $(wildcard tests/test_common_mpi.cpp)

DOT_CLI_SRCS     := src/dot/main_dot.cpp src/dot/dot_seq.cpp src/dot/dot_seq_simd.cpp src/dot/dot_omp.cpp
DOT_CLI_READY    := $(if $(filter 4,$(words $(wildcard $(DOT_CLI_SRCS)))),1,)

DOT_MPI_SRCS     := src/dot/main_dot_mpi.cpp src/dot/dot_mpi.cpp
DOT_MPI_READY    := $(if $(filter 2,$(words $(wildcard $(DOT_MPI_SRCS)))),1,)

KMEANS_CLI_SRCS  := src/kmeans/main_kmeans.cpp src/kmeans/kmeans_init.cpp src/kmeans/kmeans_seq.cpp src/kmeans/kmeans_seq_simd.cpp src/kmeans/kmeans_omp.cpp
KMEANS_CLI_READY := $(if $(filter 5,$(words $(wildcard $(KMEANS_CLI_SRCS)))),1,)

KMEANS_MPI_SRCS  := src/kmeans/main_kmeans_mpi.cpp src/kmeans/kmeans_mpi.cpp src/kmeans/kmeans_init.cpp
KMEANS_MPI_READY := $(if $(filter 3,$(words $(wildcard $(KMEANS_MPI_SRCS)))),1,)

TEST_DOT_SRCS    := tests/test_dot.cpp src/dot/dot_seq.cpp src/dot/dot_seq_simd.cpp src/dot/dot_omp.cpp
TEST_DOT_READY   := $(if $(filter 4,$(words $(wildcard $(TEST_DOT_SRCS)))),1,)

TEST_KMEANS_BASE_SRCS  := tests/test_kmeans_base.cpp src/kmeans/kmeans_init.cpp src/kmeans/kmeans_seq.cpp src/kmeans/kmeans_seq_simd.cpp
TEST_KMEANS_BASE_READY := $(if $(filter 4,$(words $(wildcard $(TEST_KMEANS_BASE_SRCS)))),1,)

TEST_KMEANS_SRCS  := tests/test_kmeans.cpp src/kmeans/kmeans_init.cpp src/kmeans/kmeans_seq.cpp src/kmeans/kmeans_seq_simd.cpp src/kmeans/kmeans_omp.cpp
TEST_KMEANS_READY := $(if $(filter 5,$(words $(wildcard $(TEST_KMEANS_SRCS)))),1,)

TEST_KMEANS_MPI_SRCS  := tests/test_mpi.cpp src/kmeans/kmeans_mpi.cpp src/kmeans/kmeans_init.cpp src/kmeans/kmeans_seq.cpp
TEST_KMEANS_MPI_READY := $(if $(filter 4,$(words $(wildcard $(TEST_KMEANS_MPI_SRCS)))),1,)
TEST_MPI_READY        := $(TEST_KMEANS_MPI_READY)
TEST_MPI_MAIN_OBJ     := $(if $(DOT_MPI_READY),build/test_mpi/tests/test_mpi_all.o,build/test_mpi/tests/test_mpi_kmeans.o)
TEST_MPI_OBJS         := $(TEST_MPI_MAIN_OBJ) build/test_mpi/src/kmeans/kmeans_mpi.o build/test_mpi/src/kmeans/kmeans_init.o build/test/kmeans/kmeans_seq.o $(if $(DOT_MPI_READY),build/mpi/src/dot/dot_mpi.o,)

SEQ_TARGETS := \
    $(if $(DOT_CLI_READY),bin/seq/dot_cli$(EXE),) \
    $(if $(KMEANS_CLI_READY),bin/seq/kmeans_cli$(EXE),) \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_seq$(EXE),)

SEQ_SIMD_TARGETS := \
    $(if $(DOT_CLI_READY),bin/seq_simd/dot_cli$(EXE),) \
    $(if $(KMEANS_CLI_READY),bin/seq_simd/kmeans_cli$(EXE),) \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_seq_simd$(EXE),)

OMP_TARGETS := \
    $(if $(DOT_CLI_READY),bin/omp/dot_cli$(EXE),) \
    $(if $(KMEANS_CLI_READY),bin/omp/kmeans_cli$(EXE),) \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_omp$(EXE),)

MPI_TARGETS := \
    $(if $(DOT_MPI_READY),bin/mpi/dot_mpi_cli$(EXE),) \
    $(if $(KMEANS_MPI_READY),bin/mpi/kmeans_mpi_cli$(EXE),) \
    $(if $(TEST_COMMON_MPI_SRC),bin/test/test_common_mpi$(EXE),)

DEBUG_TARGETS := \
    $(if $(DOT_CLI_READY),bin/debug/dot_cli$(EXE),) \
    $(if $(KMEANS_CLI_READY),bin/debug/kmeans_cli$(EXE),) \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_debug$(EXE),)

ASAN_TARGETS := \
    $(if $(DOT_CLI_READY),bin/asan/dot_cli$(EXE),) \
    $(if $(KMEANS_CLI_READY),bin/asan/kmeans_cli$(EXE),) \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_asan$(EXE),) \
    $(if $(TEST_DOT_READY),bin/test/test_dot_asan$(EXE),) \
    $(if $(TEST_KMEANS_BASE_READY),bin/test/test_kmeans_base_asan$(EXE),) \
    $(if $(TEST_KMEANS_READY),bin/test/test_kmeans_asan$(EXE),)

TEST_PREREQS := \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_seq$(EXE) bin/test/test_common_seq_simd$(EXE) bin/test/test_common_omp$(EXE) bin/test/test_common_debug$(EXE),) \
    $(if $(TEST_KMEANS_BASE_READY),bin/test/test_kmeans_base$(EXE) bin/test/test_kmeans_base_debug$(EXE),) \
    $(if $(TEST_DOT_READY),bin/test/test_dot$(EXE) bin/test/test_dot_debug$(EXE),) \
    $(if $(TEST_KMEANS_READY),bin/test/test_kmeans$(EXE) bin/test/test_kmeans_debug$(EXE),)

TEST_ASAN_PREREQS := \
    $(if $(TEST_COMMON_SRC),bin/test/test_common_asan$(EXE),) \
    $(if $(TEST_DOT_READY),bin/test/test_dot_asan$(EXE),) \
    $(if $(TEST_KMEANS_BASE_READY),bin/test/test_kmeans_base_asan$(EXE),) \
    $(if $(TEST_KMEANS_READY),bin/test/test_kmeans_asan$(EXE),)

TEST_MPI_PREREQS := \
    $(if $(DOT_MPI_READY),bin/mpi/dot_mpi_cli$(EXE),) \
    $(if $(TEST_COMMON_MPI_SRC),bin/test/test_common_mpi$(EXE),) \
    $(if $(TEST_MPI_READY),bin/test/test_mpi$(EXE),)

.PHONY: all seq seq_simd omp mpi debug asan test test_asan test_mpi clean

all: seq seq_simd omp mpi debug

seq: $(SEQ_TARGETS)
	@echo [OK] seq target build complete

seq_simd: $(SEQ_SIMD_TARGETS)
	@echo [OK] seq_simd target build complete

omp: $(OMP_TARGETS)
	@echo [OK] omp target build complete

mpi: $(MPI_TARGETS)
	@echo [OK] mpi target build complete

debug: $(DEBUG_TARGETS)
	@echo [OK] debug target build complete

asan: $(ASAN_TARGETS)
	@echo [OK] asan target build complete

define STD_TARGET_RULES
build/$(1)/%.o: %.cpp
	@$$(call MKDIR_P,$$(@D))
	$$(CXX) $$(CXXFLAGS_$(2)) -c $$< -o $$@

bin/$(1)/dot_cli$$(EXE): $$(patsubst %.cpp,build/$(1)/%.o,$$(DOT_CLI_SRCS))
	@$$(call MKDIR_P,$$(@D))
	$$(CXX) $$^ -o $$@ $$(LDFLAGS_$(2))

bin/$(1)/kmeans_cli$$(EXE): $$(patsubst %.cpp,build/$(1)/%.o,$$(KMEANS_CLI_SRCS))
	@$$(call MKDIR_P,$$(@D))
	$$(CXX) $$^ -o $$@ $$(LDFLAGS_$(2))

bin/test/test_common_$(1)$$(EXE): build/$(1)/tests/test_common.o
	@$$(call MKDIR_P,$$(@D))
	$$(CXX) $$^ -o $$@ $$(LDFLAGS_$(2))
endef

$(eval $(call STD_TARGET_RULES,seq,SEQ))
$(eval $(call STD_TARGET_RULES,seq_simd,SEQ_SIMD))
$(eval $(call STD_TARGET_RULES,omp,OMP))
$(eval $(call STD_TARGET_RULES,debug,DEBUG))
$(eval $(call STD_TARGET_RULES,asan,ASAN))

# MPI compilation & linking rules
build/mpi/%.o: %.cpp
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $(CXXFLAGS_MPI) -c $< -o $@

bin/mpi/dot_mpi_cli$(EXE): $(patsubst %.cpp,build/mpi/%.o,$(DOT_MPI_SRCS))
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $^ -o $@ $(LDFLAGS_MPI)

bin/mpi/kmeans_mpi_cli$(EXE): $(patsubst %.cpp,build/mpi/%.o,$(KMEANS_MPI_SRCS))
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $^ -o $@ $(LDFLAGS_MPI)

bin/test/test_common_mpi$(EXE): build/mpi/tests/test_common_mpi.o
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $^ -o $@ $(LDFLAGS_MPI)

build/test_mpi/tests/test_mpi_kmeans.o: tests/test_mpi.cpp
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $(CXXFLAGS_MPI) -c $< -o $@

build/test_mpi/tests/test_mpi_all.o: tests/test_mpi.cpp
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $(CXXFLAGS_MPI) -DHAS_DOT_MPI -c $< -o $@

build/test_mpi/%.o: %.cpp
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $(CXXFLAGS_MPI) -c $< -o $@

bin/test/test_mpi$(EXE): $(TEST_MPI_OBJS)
	@$(call MKDIR_P,$(@D))
	$(MPICXX) $^ -o $@ $(LDFLAGS_MPI)

# Per-file flag isolation for test_dot and test_kmeans
build/test/dot/dot_seq.o: src/dot/dot_seq.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_SEQ) -c $< -o $@

build/test/dot/dot_seq_simd.o: src/dot/dot_seq_simd.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_SEQ_SIMD) -c $< -o $@

build/test/dot/dot_omp.o: src/dot/dot_omp.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_OMP) -c $< -o $@

build/test/dot/test_dot.o: tests/test_dot.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_OMP) -c $< -o $@

bin/test/test_dot$(EXE): build/test/dot/test_dot.o build/test/dot/dot_seq.o build/test/dot/dot_seq_simd.o build/test/dot/dot_omp.o
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_OMP)

bin/test/test_dot_debug$(EXE): $(patsubst %.cpp,build/debug/%.o,$(TEST_DOT_SRCS))
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_DEBUG)

bin/test/test_dot_asan$(EXE): $(patsubst %.cpp,build/asan/%.o,$(TEST_DOT_SRCS))
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_ASAN)

build/test/kmeans/kmeans_seq.o: src/kmeans/kmeans_seq.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_SEQ) -c $< -o $@

build/test/kmeans/kmeans_seq_simd.o: src/kmeans/kmeans_seq_simd.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_SEQ_SIMD) -c $< -o $@

build/test/kmeans/kmeans_omp.o: src/kmeans/kmeans_omp.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_OMP) -c $< -o $@

build/test/kmeans/kmeans_init.o: src/kmeans/kmeans_init.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_OMP) -c $< -o $@

build/test/kmeans/test_kmeans_base.o: tests/test_kmeans_base.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_OMP) -c $< -o $@

bin/test/test_kmeans_base$(EXE): build/test/kmeans/test_kmeans_base.o build/test/kmeans/kmeans_init.o build/test/kmeans/kmeans_seq.o build/test/kmeans/kmeans_seq_simd.o
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_OMP)

bin/test/test_kmeans_base_debug$(EXE): $(patsubst %.cpp,build/debug/%.o,$(TEST_KMEANS_BASE_SRCS))
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_DEBUG)

bin/test/test_kmeans_base_asan$(EXE): $(patsubst %.cpp,build/asan/%.o,$(TEST_KMEANS_BASE_SRCS))
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_ASAN)

build/test/kmeans/test_kmeans.o: tests/test_kmeans.cpp
	@$(call MKDIR_P,$(@D))
	$(CXX) $(CXXFLAGS_OMP) -c $< -o $@

bin/test/test_kmeans$(EXE): build/test/kmeans/test_kmeans.o build/test/kmeans/kmeans_init.o build/test/kmeans/kmeans_seq.o build/test/kmeans/kmeans_seq_simd.o build/test/kmeans/kmeans_omp.o
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_OMP)

bin/test/test_kmeans_debug$(EXE): $(patsubst %.cpp,build/debug/%.o,$(TEST_KMEANS_SRCS))
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_DEBUG)

bin/test/test_kmeans_asan$(EXE): $(patsubst %.cpp,build/asan/%.o,$(TEST_KMEANS_SRCS))
	@$(call MKDIR_P,$(@D))
	$(CXX) $^ -o $@ $(LDFLAGS_ASAN)

test: $(TEST_PREREQS)
ifneq ($(TEST_COMMON_SRC),)
	$(call RUN_BIN,bin/test/test_common_seq$(EXE))
	$(call RUN_BIN,bin/test/test_common_seq_simd$(EXE))
	$(call RUN_BIN,bin/test/test_common_omp$(EXE))
	$(call RUN_BIN,bin/test/test_common_debug$(EXE))
else
	@echo [INFO] tests/test_common.cpp not present yet - skipping common unit tests
endif
ifneq ($(TEST_DOT_READY),)
	$(call RUN_BIN,bin/test/test_dot$(EXE))
	$(call RUN_BIN,bin/test/test_dot_debug$(EXE))
else
	@echo [INFO] tests/test_dot.cpp or A1 sources not present yet - skipping test_dot
endif
ifneq ($(TEST_KMEANS_BASE_READY),)
	$(call RUN_BIN,bin/test/test_kmeans_base$(EXE))
	$(call RUN_BIN,bin/test/test_kmeans_base_debug$(EXE))
else
	@echo [INFO] tests/test_kmeans_base.cpp or T15 sources not present yet - skipping test_kmeans_base
endif
ifneq ($(TEST_KMEANS_READY),)
	$(call RUN_BIN,bin/test/test_kmeans$(EXE))
	$(call RUN_BIN,bin/test/test_kmeans_debug$(EXE))
else
	@echo [INFO] tests/test_kmeans.cpp or A2 sources not present yet - skipping test_kmeans
endif

test_asan: $(TEST_ASAN_PREREQS)
ifneq ($(TEST_COMMON_SRC),)
	$(call RUN_BIN,bin/test/test_common_asan$(EXE))
else
	@echo [INFO] tests/test_common.cpp not present yet - skipping test_common_asan
endif
ifneq ($(TEST_DOT_READY),)
	$(call RUN_BIN,bin/test/test_dot_asan$(EXE))
else
	@echo [INFO] tests/test_dot.cpp or A1 sources not present yet - skipping test_dot_asan
endif
ifneq ($(TEST_KMEANS_BASE_READY),)
	$(call RUN_BIN,bin/test/test_kmeans_base_asan$(EXE))
else
	@echo [INFO] tests/test_kmeans_base.cpp or T15 sources not present yet - skipping test_kmeans_base_asan
endif
ifneq ($(TEST_KMEANS_READY),)
	$(call RUN_BIN,bin/test/test_kmeans_asan$(EXE))
else
	@echo [INFO] tests/test_kmeans.cpp or A2 sources not present yet - skipping test_kmeans_asan
endif

ifneq ($(IS_CMD),)
define RUN_MPI_BIN
	setlocal & (if exist "C:\msys64\ucrt64\bin" set "PATH=C:\msys64\ucrt64\bin;%PATH%") & where mpiexec >nul 2>&1 & if not errorlevel 1 ( mpiexec -n 1 $(subst /,\,$(1)) && mpiexec -n 2 $(subst /,\,$(1)) && mpiexec -n 4 $(subst /,\,$(1)) ) else ( if exist "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" ( call "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 1 $(subst /,\,$(1)) && call "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 2 $(subst /,\,$(1)) && call "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 $(subst /,\,$(1)) ) else ( echo [SKIP] mpiexec not found - skipping runtime execution ) )
endef
else
define RUN_MPI_BIN
	MPIEXEC_BIN="$$(command -v mpiexec 2>/dev/null || true)"; \
	if [ -z "$$MPIEXEC_BIN" ] && [ "$(OS)" = "Windows_NT" ] && [ -x "C:/Program Files/Microsoft MPI/Bin/mpiexec.exe" ]; then \
		MPIEXEC_BIN="C:/Program Files/Microsoft MPI/Bin/mpiexec.exe"; \
	fi; \
	if [ -n "$$MPIEXEC_BIN" ]; then \
		if [ "$(OS)" = "Windows_NT" ] && [ -d "/c/msys64/ucrt64/bin" ]; then \
			PATH="/c/msys64/ucrt64/bin:$$PATH" "$$MPIEXEC_BIN" -n 1 ./$(1) && PATH="/c/msys64/ucrt64/bin:$$PATH" "$$MPIEXEC_BIN" -n 2 ./$(1) && PATH="/c/msys64/ucrt64/bin:$$PATH" "$$MPIEXEC_BIN" -n 4 ./$(1); \
		else \
			"$$MPIEXEC_BIN" -n 1 ./$(1) && "$$MPIEXEC_BIN" -n 2 ./$(1) && "$$MPIEXEC_BIN" -n 4 ./$(1); \
		fi; \
	else \
		echo "[SKIP] mpiexec not found; skipping runtime execution"; \
	fi
endef
endif

test_mpi: $(TEST_MPI_PREREQS)
ifneq ($(TEST_COMMON_MPI_SRC),)
	$(call RUN_MPI_BIN,bin/test/test_common_mpi$(EXE))
else
	@echo [INFO] tests/test_common_mpi.cpp not present yet - skipping common MPI tests
endif
ifneq ($(TEST_MPI_READY),)
	$(call RUN_MPI_BIN,bin/test/test_mpi$(EXE))
else
	@echo [INFO] tests/test_mpi.cpp or MPI A1/A2 sources not present yet - skipping test_mpi
endif

clean:
	@$(call RM_RF,build)
	@$(call RM_RF,bin)

ALL_DEPS := $(wildcard build/*.d build/*/*.d build/*/*/*.d build/*/*/*/*.d)
-include $(ALL_DEPS)
