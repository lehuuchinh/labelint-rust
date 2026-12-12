# syntax=docker/dockerfile:1

# The release binaries are built on Ubuntu 24.04, so they want glibc 2.39.
# Debian bookworm (2.36) still starts them but prints a warning on every run;
# trixie has glibc 2.41.
FROM debian:trixie-slim AS download

ARG VERSION
ARG TARGETARCH

RUN test -n "$VERSION"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
        amd64) target=x86_64-unknown-linux-gnu ;; \
        arm64) target=aarch64-unknown-linux-gnu ;; \
        *) echo "unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && curl -fsSL --retry 3 -o /tmp/labelint.tar.gz \
        "https://github.com/lehuuchinh/labelint-rust/releases/download/v${VERSION}/labelint-${target}.tar.gz" \
    && tar xzf /tmp/labelint.tar.gz -C /usr/local/bin --strip-components=1 "labelint-${target}/labelint" \
    && rm /tmp/labelint.tar.gz \
    && labelint --version

FROM debian:trixie-slim

LABEL org.opencontainers.image.source="https://github.com/lehuuchinh/labelint-rust" \
      org.opencontainers.image.description="A fast linter for computer-vision datasets" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

RUN groupadd --gid 10001 labelint \
    && useradd --uid 10001 --gid 10001 --no-create-home \
        --home-dir /data --shell /usr/sbin/nologin labelint

COPY --from=download /usr/local/bin/labelint /usr/local/bin/labelint

USER 10001:10001
WORKDIR /data
ENTRYPOINT ["labelint"]
CMD ["--help"]
