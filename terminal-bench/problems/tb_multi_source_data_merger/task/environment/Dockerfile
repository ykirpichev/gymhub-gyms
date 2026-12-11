# multi-source-data-merger from https://github.com/laude-institute/terminal-bench-2/tree/2fd12b88aafdd04a52c298e3940bcb189f9766d6 (Apache-2.0): the upstream image, plus the verifier's
# dependencies installed at build time (GymHub verifies with no network).
FROM alexgshaw/multi-source-data-merger:20251031
COPY gymhub-prewarm.sh /tmp/gymhub-prewarm.sh
RUN bash /tmp/gymhub-prewarm.sh && rm /tmp/gymhub-prewarm.sh
ENV UV_OFFLINE=1 PIP_NO_INDEX=1
WORKDIR /app
