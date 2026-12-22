# Regenerate results and figures. Stages needing a large download or network fetch are separate
# targets that `all` does NOT trigger -- see the fetch-* targets.
.PHONY: all test gate figures clean

all: figures            ## everything regenerable from versioned data

test:                   ## unit tests, including the label-permutation null
	pixi run test

gate:                   ## the end-to-end positive-control gate (needs db/ and work/)
	./gate.sh
	./gate_vwa.sh

figures:                ## every figure, from versioned data in figures/data and data/sets
	$(MAKE) -C figures all

clean:
	$(MAKE) -C figures clean
