PYTHON ?= python3
.PHONY: check demo demo-multi bench bench-multi
check:
	$(PYTHON) -m compileall -q survival tests benchmarks
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) -m survival data/demo.jsonl --workers 2 --checkpoint /tmp/adc020-demo.json
demo-multi:
	$(PYTHON) -m survival.multistate data/reviews.jsonl --states 6 --terminal 2 \
		--ends 1,2,4,8 --changes 4 --steps 3 --workers 2 --cutoff 6 \
		--checkpoint /tmp/adc020-multi.json
bench:
	$(PYTHON) benchmarks/baseline.py
bench-multi:
	$(PYTHON) -m benchmarks.multistate_bench
