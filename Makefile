CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror
DPDK_CFLAGS = $(shell pkg-config --cflags libdpdk)
DPDK_LIBS = $(shell pkg-config --static --libs libdpdk)

all: build/model_check

build/r_socket_relay: src/r_socket_relay.c src/r_socket_wire.h src/pipeline_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/r_socket_relay.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(RELAY_OUTPUT),$@)

build/dpu_pair_smoke: src/dpu_pair_smoke.c src/r_socket_wire.h src/scorer_family.c src/scorer_family.h src/pipeline_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/scorer_family.c src/dpu_pair_smoke.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(PAIR_OUTPUT),$@)

build/scorer_family.so: src/scorer_family.c src/scorer_family.h src/scorer_family_api.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -fPIC -shared src/scorer_family.c src/scorer_family_api.c -lm -o $@

build/scorer_family_event: src/scorer_family.c src/scorer_family.h src/scorer_family_event.c src/pipeline_dispatch.h
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/scorer_family.c src/scorer_family_event.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(FAMILY_EVENT_OUTPUT),$@)

build/family_selection_dpdk: src/review_selection_dpdk.c src/scorer_family.c src/scorer_family.h
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API -DSCORER_FAMILIES $(DPDK_CFLAGS) src/sv1_model.c src/scorer_compact.c src/scorer_family.c src/review_selection_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(FAMILY_OUTPUT),$@)

build/scorer_compact_check: src/scorer_compact_check.c src/scorer_compact.c src/scorer_compact.h src/sv1_model.c src/sv1_model.h
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off src/sv1_model.c src/scorer_compact.c src/scorer_compact_check.c -lm -o $@

build/selection_dpdk build/selection_sort_dpdk: src/selection_dpdk.c src/sv1_model.c src/sv1_model.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/selection_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(SELECTION_OUTPUT),$@)

build/selection_compact_dpdk: src/selection_dpdk.c src/scorer_compact.c src/scorer_compact.h src/sv1_model.c src/sv1_model.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API -DSCORER_COMPACT_SCREEN $(DPDK_CFLAGS) src/sv1_model.c src/scorer_compact.c src/selection_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(SELECTION_COMPACT_OUTPUT),$@)

build/scorer_event_short: src/scorer_event_short.c src/scorer_compact.c src/scorer_compact.h src/sv1_model.c src/sv1_model.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/scorer_compact.c src/scorer_event_short.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(SCORER_EVENT_OUTPUT),$@)

build/bnn_capacity: src/bnn_capacity.c src/sv1_model.c src/sv1_model.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/bnn_capacity.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(CAPACITY_OUTPUT),$@)

build/sustain_dpdk: src/sustain_dpdk.c src/sv1_model.c src/sv1_model.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/sustain_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(SUSTAIN_OUTPUT),$@)

build/vehicular_dpdk: src/sv1_dpdk.c src/sv1_model.c src/decoder_screen.c src/vehicular_frame_codec.c src/tile_dispatch.h src/otx2_legacy_msix.c
	test -f "$(JPEG_ROOT)/libjpeg.a"
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API -DVEHICULAR_FRAME_CODEC -I"$(JPEG_ROOT)" $(DPDK_CFLAGS) src/sv1_model.c src/decoder_screen.c src/vehicular_frame_codec.c src/sv1_dpdk.c src/otx2_legacy_msix.c "$(JPEG_ROOT)/libjpeg.a" $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(VEHICULAR_OUTPUT),$@)

build/decoder_screen_bench: src/decoder_screen.c src/decoder_screen.h src/decoder_screen_bench.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off src/decoder_screen.c src/decoder_screen_bench.c -lm -pthread -o $@

build/sv1_check: src/sv1_model.c src/sv1_model.h src/sv1_check.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off src/sv1_model.c src/sv1_check.c -lm -o $@

build/sv1_dpdk: src/sv1_dpdk.c src/sv1_model.c src/sv1_model.h src/decoder_screen.c src/decoder_screen.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/decoder_screen.c src/sv1_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $@

build/semantic_check: src/semantic_check.c src/semantic_model.c src/semantic_model.h src/tile_model.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) src/semantic_check.c src/semantic_model.c src/tile_model.c -lm -o $@

build/mapping_bench: src/mapping_bench.c src/tile_model.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) src/mapping_bench.c -lm -pthread -o $@

build/event_model_bench: src/tile_model.c src/event_model_bench.c src/tile_model.h src/tile_dispatch.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -D_GNU_SOURCE $(DPDK_CFLAGS) src/tile_model.c src/event_model_bench.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $@

build/frame_bench: src/frame_bench.c src/tile_model.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) src/frame_bench.c src/tile_model.c -lm -pthread -o $@

build/pipeline_bench: src/pipeline_bench.c src/tile_model.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) src/pipeline_bench.c -lm -pthread -o $@

build/event_probe: src/event_probe.c
	mkdir -p build
	$(CC) $(CFLAGS) -D_GNU_SOURCE $(DPDK_CFLAGS) src/event_probe.c $(DPDK_LIBS) -o $@

build/model_bench: src/tile_model.c src/model_bench.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -DTILE_PROFILE src/tile_model.c src/model_bench.c -lm -o $@

build/model_components: src/tile_model.c src/model_bench.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -DTILE_PROFILE -DTILE_COMPONENT_PROFILE src/tile_model.c src/model_bench.c -lm -o $@

build/model_check: src/tile_model.c src/model_check.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) src/tile_model.c src/model_check.c -lm -o $@

build/tile_dpdk: src/tile_model.c src/tile_dpdk.c src/tile_model.h src/tile_wire.h src/tile_dispatch.h src/otx2_legacy_msix.c src/semantic_model.c src/semantic_model.h
	mkdir -p build
	$(CC) $(CFLAGS) -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/tile_model.c src/semantic_model.c src/tile_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $@

build/video_stage: src/video_stage.c src/tile_model.c src/tile_model.h
	mkdir -p build
	$(CC) $(CFLAGS) src/video_stage.c src/tile_model.c -lm -pthread -o $@

build/scorer_pipeline_bench: src/scorer_pipeline_bench.c src/pipeline_dispatch.h src/scorer_compact.c src/scorer_compact.h src/sv1_model.c src/sv1_model.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/scorer_compact.c src/scorer_pipeline_bench.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(PIPELINE_OUTPUT),$@)

build/pipeline_selection_dpdk: src/pipeline_selection_dpdk.c src/pipeline_dispatch.h src/scorer_compact.c src/scorer_compact.h src/sv1_model.c src/sv1_model.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/scorer_compact.c src/pipeline_selection_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(PIPELINE_SELECTION_OUTPUT),$@)

# Bounded review controls; original pipeline application remains unchanged.
build/review_selection_dpdk: src/review_selection_dpdk.c src/review_service.h src/pipeline_dispatch.h src/scorer_compact.c src/scorer_compact.h src/sv1_model.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/sv1_model.c src/scorer_compact.c src/review_selection_dpdk.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $(or $(REVIEW_OUTPUT),$@)

build/review_host_scorer.so: src/review_host_scorer.c src/scorer_compact.c src/sv1_model.c
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -Werror -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -fPIC -shared src/review_host_scorer.c src/scorer_compact.c src/sv1_model.c -pthread -lm -o $@

build/tilenic_redesign: src/tilenic_redesign.c src/tilenic_wire_service.h src/tilenic_schedule.h src/tilenic_model_identity.h src/scorer_family.c src/scorer_family.h src/pipeline_dispatch.h src/r_socket_wire.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/scorer_family.c src/tilenic_redesign.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $@

build/tilenic_redesign_relay: src/tilenic_redesign_relay.c src/pipeline_dispatch.h src/r_socket_wire.h src/otx2_legacy_msix.c
	mkdir -p build
	$(CC) $(CFLAGS) -Wno-misleading-indentation -ffp-contract=off -D_GNU_SOURCE -DALLOW_EXPERIMENTAL_API $(DPDK_CFLAGS) src/tilenic_redesign_relay.c src/otx2_legacy_msix.c $(DPDK_LIBS) -Wl,--wrap=otx2_mbox_get_rsp -lm -o $@
