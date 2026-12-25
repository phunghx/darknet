GPU=0
CUDNN=0
OPENCV=0
OPENMP=0
DEBUG=0

ARCH= -gencode arch=compute_80,code=sm_80

VPATH=./src/:./examples
SLIB=libdarknet.so
ALIB=libdarknet.a
EXEC=darknet
OBJDIR=./obj/

CC=gcc
CPP=g++
NVCC=nvcc 
AR=ar
ARFLAGS=rcs
OPTS=-Ofast
LDFLAGS= -lm -pthread 
COMMON= -Iinclude/ -Isrc/
CFLAGS=-Wall -Wno-unused-result -Wno-unknown-pragmas -Wfatal-errors -fPIC

ifeq ($(OPENMP), 1) 
CFLAGS+= -fopenmp
endif

ifeq ($(DEBUG), 1) 
OPTS=-O0 -g
endif

CFLAGS+=$(OPTS)

ifeq ($(OPENCV), 1) 
COMMON+= -DOPENCV
CFLAGS+= -DOPENCV
LDFLAGS+= `pkg-config --libs opencv` -lstdc++
COMMON+= `pkg-config --cflags opencv` 
endif

ifeq ($(GPU), 1) 
COMMON+= -DGPU -I/usr/local/cuda/include/
CFLAGS+= -DGPU
LDFLAGS+= -L/usr/local/cuda/lib64 -lcudart -lcublas -lcurand
endif

ifeq ($(CUDNN), 1) 
COMMON+= -DCUDNN 
CFLAGS+= -DCUDNN
LDFLAGS+= -lcudnn
endif

OBJ=gemm.o utils.o cuda.o deconvolutional_layer.o convolutional_layer.o list.o image.o activations.o im2col.o col2im.o blas.o crop_layer.o dropout_layer.o maxpool_layer.o softmax_layer.o data.o matrix.o network.o connected_layer.o cost_layer.o parser.o option_list.o detection_layer.o route_layer.o upsample_layer.o box.o normalization_layer.o avgpool_layer.o layer.o local_layer.o shortcut_layer.o logistic_layer.o activation_layer.o rnn_layer.o gru_layer.o crnn_layer.o demo.o batchnorm_layer.o region_layer.o reorg_layer.o tree.o  lstm_layer.o l2norm_layer.o yolo_layer.o detect_layer.o proto_layer.o iseg_layer.o layernorm_layer.o optimizer.o rle.o map.o ayolo_data.o ayolo_train.o image_opencv.o embedding_layer.o attention_layer.o xent_layer.o tokenizer.o
EXECOBJA=captcha.o lsd.o super.o art.o tag.o cifar.o go.o rnn.o segmenter.o regressor.o classifier.o coco.o yolo.o detector.o nightmare.o instance-segmenter.o lm.o darknet.o
ifeq ($(GPU), 1) 
LDFLAGS+= -lstdc++ 
OBJ+=convolutional_kernels.o deconvolutional_kernels.o activation_kernels.o im2col_kernels.o col2im_kernels.o blas_kernels.o crop_layer_kernels.o dropout_layer_kernels.o maxpool_layer_kernels.o avgpool_layer_kernels.o layernorm_kernels.o optimizer_kernels.o attention_kernels.o
endif

EXECOBJ = $(addprefix $(OBJDIR), $(EXECOBJA))
OBJS = $(addprefix $(OBJDIR), $(OBJ))
DEPS = $(wildcard src/*.h) Makefile include/darknet.h

all: obj backup results $(SLIB) $(ALIB) $(EXEC)
#all: obj  results $(SLIB) $(ALIB) $(EXEC)


$(EXEC): $(EXECOBJ) $(ALIB)
	$(CC) $(COMMON) $(CFLAGS) $^ -o $@ $(LDFLAGS) $(ALIB)

$(ALIB): $(OBJS)
	$(AR) $(ARFLAGS) $@ $^

$(SLIB): $(OBJS)
	$(CC) $(CFLAGS) -shared $^ -o $@ $(LDFLAGS)

$(OBJDIR)%.o: %.cpp $(DEPS)
	$(CPP) $(COMMON) $(CFLAGS) -c $< -o $@

$(OBJDIR)%.o: %.c $(DEPS)
	$(CC) $(COMMON) $(CFLAGS) -c $< -o $@

$(OBJDIR)%.o: %.cu $(DEPS)
	$(NVCC) $(ARCH) $(COMMON) --compiler-options "$(CFLAGS)" -c $< -o $@

# src/map.c is compiled without fast-math: under -Ofast tp/npig may become tp*(1/npig) and move a
# searchsorted result against the recall thresholds (spec D7); no FMA contraction either.
# -Wno-overriding-option: clang warns that -fno-fast-math overrides the -Ofast before it.
$(OBJDIR)map.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
# src/rle.c too (spec D8): under -Ofast (xd+.5)/scale becomes *0.2 and xd != floor(xd) breaks, (ye-ys)/dx loses its
# rounding, and the compiler may fuse a product somewhere other than the three fma() sites of rleFrPoly.
$(OBJDIR)rle.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
# src/ayolo_data.c too (M2d1 spec D1, D32): finiteness tests and divisions on values that are later used in arithmetic are unsafe
# under -Ofast, and the tile sizes, the affine and the bilinear taps are specified to the rounding. data.c stays -Ofast (every old
# loader would change), so the new code has its own file.
$(OBJDIR)ayolo_data.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
# src/ayolo_train.c too (M2d2 spec section 2): its finiteness tests on the loss and its parts, the schedule echo and the numbers of the log
# are specified to the rounding, and Apple clang folds isfinite under -Ofast. detect_layer.o, parser.o and cuda.o stay -Ofast: they only
# add sums, a multiply and a call.
$(OBJDIR)ayolo_train.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
# The three M3a sequence layers (spec D11): under -Ofast on Apple clang the token-ID cast check and
# the isfinite fold of [xent] misbehave (the M2d2 precedent); no FMA contraction either.
$(OBJDIR)embedding_layer.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
$(OBJDIR)attention_layer.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
$(OBJDIR)xent_layer.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option
# src/tokenizer.c (M3b spec D13): the float id casts of the packer and the generation core, and the byte-offset
# arithmetic of the readers, follow the M3a D11 precedent. examples/lm.o stays -Ofast (its numbers are compared with tolerances).
$(OBJDIR)tokenizer.o: CFLAGS += -fno-fast-math -ffp-contract=off -Wno-overriding-option

obj:
	mkdir -p obj
backup:
	mkdir -p backup
results:
	mkdir -p results

.PHONY: test

# Compile each tests/*.c against $(ALIB), run it, stop on the first failure.
# The floating-point flags of map.o, rle.o, ayolo_data.o, ayolo_train.o, the three M3a sequence layers and tokenizer.o are part of what the tests rely on
# (spec D7, D8, M2d1 D32, M2d2, M3a D11, M3b D13): a Makefile that drops them still builds, and passes on some compilers.
# So check the command make would run for each of them first.
test: obj $(EXEC)
	@set -e; \
	for o in map rle ayolo_data ayolo_train embedding_layer attention_layer xent_layer tokenizer; do \
		n=$$($(MAKE) -n -B $(OBJDIR)$$o.o | grep -c -e '-fno-fast-math -ffp-contract=off' || true); \
		if [ "$$n" != 1 ]; then echo "FAIL: $(OBJDIR)$$o.o is not compiled with -fno-fast-math -ffp-contract=off"; exit 1; fi; \
	done; \
	set -- tests/*.c; \
	if [ ! -e "$$1" ]; then echo "no tests"; exit 0; fi; \
	for t in "$$@"; do \
		n=$$(basename "$$t" .c); \
		echo "CC  $$t"; \
		$(CC) $(COMMON) $(CFLAGS) "$$t" -o "$(OBJDIR)$$n.out" $(ALIB) $(LDFLAGS); \
		echo "RUN $$n"; \
		"$(OBJDIR)$$n.out"; \
	done

.PHONY: clean

clean:
	rm -rf $(OBJS) $(SLIB) $(ALIB) $(EXEC) $(EXECOBJ) $(OBJDIR)/*

