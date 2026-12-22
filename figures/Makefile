# Regenerate every figure. Each script fails loudly if an input is missing.
PY := pixi run --manifest-path ../pixi.toml python
FIGS := fig1_forest.py fig2_positive_controls.py fig3_matching.py fig4_coverage.py fig5_ppi_models.py

.PHONY: all clean
all: $(FIGS:%.py=out/%.stamp)   ## every figure

out/%.stamp: %.py _common.py
	@mkdir -p out
	cd $(dir $<) && $(PY) $(notdir $<)
	@touch $@

clean:
	rm -rf out
