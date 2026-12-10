# Build both language editions into _build/html/{en,zh} plus a language landing page.
#   make html-en | html-zh | html | clean
SPHINXBUILD ?= sphinx-build
SPHINXOPTS  ?= -W --keep-going
BUILD       := _build/html
DOCTREES    := _build/doctrees

.PHONY: html html-en html-zh landing clean

html: html-en html-zh landing

html-en:
	$(SPHINXBUILD) $(SPHINXOPTS) -b html -d $(DOCTREES)/en en $(BUILD)/en

html-zh:
	$(SPHINXBUILD) $(SPHINXOPTS) -b html -d $(DOCTREES)/zh zh $(BUILD)/zh

landing:
	mkdir -p $(BUILD)
	cp landing/index.html $(BUILD)/index.html

clean:
	rm -rf _build
