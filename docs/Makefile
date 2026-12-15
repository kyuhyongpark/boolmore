# Makefile for Sphinx documentation (CANA-style: apidoc then html)

SPHINXOPTS    =
SPHINXBUILD   = sphinx-build
SPHINXAPIDOC  = sphinx-apidoc
BUILDDIR      = build
APIDIR        = source/reference/api
PACKAGEDIR    = ../src/boolmore

ifeq ($(shell which $(SPHINXBUILD) >/dev/null 2>&1; echo $$?), 1)
$(error The '$(SPHINXBUILD)' command was not found. Make sure you have Sphinx installed, then set the SPHINXBUILD environment variable to point to the full path of the '$(SPHINXBUILD)' executable. Alternatively you can add the directory with the executable to your PATH. If you don't have Sphinx installed, grab it from http://sphinx-doc.org/)
endif

ALLSPHINXOPTS = -d $(BUILDDIR)/doctrees $(SPHINXOPTS) source

.PHONY: help clean apidoc html

help:
	@echo "Please use \`make <target>' where <target> is one of"
	@echo "  html    to make standalone HTML files (runs apidoc first)"
	@echo "  apidoc  to regenerate package-scanned API RST under $(APIDIR)"
	@echo "  clean   to remove build products and generated API RST"

clean:
	rm -rf $(BUILDDIR)/* $(APIDIR)

# Scan src/boolmore and write one RST page per module under source/reference/api/.
apidoc:
	rm -rf $(APIDIR)
	@mkdir -p $(APIDIR)
	$(SPHINXAPIDOC) -o $(APIDIR) -f -e -M -T $(PACKAGEDIR)
	@echo "API RST written to $(APIDIR)/"

html: apidoc
	$(SPHINXBUILD) -b html $(ALLSPHINXOPTS) $(BUILDDIR)/html
	@echo
	@echo "Build finished. The HTML pages are in $(BUILDDIR)/html."
