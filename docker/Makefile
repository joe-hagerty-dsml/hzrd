# hzrd container ops.
#
#   make build           # build the image
#   make run STATE=RI    # run a state end-to-end (cache + output volumes)
#   make shell           # interactive shell in the container
#   make teardown        # remove image + named volumes

IMAGE       ?= hzrd:latest
CACHE_VOL   ?= hzrd-cache
OUT_VOL     ?= hzrd-out
STATE       ?= RI
DAYS        ?= 365
END_DATE    ?= 2020-12-31
HOST_OUT    ?= $(PWD)/out

.PHONY: build run run-multi shell teardown clean-out

build:
	docker build -t $(IMAGE) -f docker/Dockerfile .

run:
	@mkdir -p $(HOST_OUT)
	docker run --rm \
		-v $(CACHE_VOL):/cache \
		-v $(HOST_OUT):/out \
		$(IMAGE) --state $(STATE) --days $(DAYS) --end-date $(END_DATE)

run-multi:
	@mkdir -p $(HOST_OUT)
	docker run --rm \
		-v $(CACHE_VOL):/cache \
		-v $(HOST_OUT):/out \
		$(IMAGE) --states $(STATES) --days $(DAYS) --end-date $(END_DATE)

shell:
	docker run --rm -it \
		-v $(CACHE_VOL):/cache \
		-v $(HOST_OUT):/out \
		--entrypoint /bin/bash \
		$(IMAGE)

teardown:
	-docker rmi $(IMAGE)
	-docker volume rm $(CACHE_VOL) $(OUT_VOL)

clean-out:
	rm -rf $(HOST_OUT)
