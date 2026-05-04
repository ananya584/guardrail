# Internal secrets vault — AES-256-GCM + SQLite (bundled via rusqlite).

FROM rust:1-bookworm AS build
WORKDIR /build
COPY services/rust-vault/Cargo.toml services/rust-vault/Cargo.lock ./
COPY services/rust-vault/src ./src
RUN cargo build --release --locked

FROM debian:bookworm-slim
RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates \
  && rm -rf /var/lib/apt/lists/* \
  && useradd -r -u 65532 -s /usr/sbin/nologin vault
USER vault
WORKDIR /data
COPY --from=build /build/target/release/quamin-rust-vault /usr/local/bin/quamin-rust-vault
EXPOSE 8091
ENTRYPOINT ["/usr/local/bin/quamin-rust-vault"]
