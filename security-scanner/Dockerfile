# Production-oriented scanner image (multi-stage, non-root capable).

FROM golang:1.22-alpine AS build
RUN apk add --no-cache git ca-certificates
WORKDIR /src
COPY services/security-scanner/go.mod ./
COPY services/security-scanner/*.go ./
RUN --mount=type=cache,target=/go/pkg/mod \
    CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /scanner .

FROM alpine:3.20
RUN apk add --no-cache ca-certificates && adduser -D -H -u 65532 scanner
USER scanner
COPY --from=build /scanner /scanner
EXPOSE 8085
ENTRYPOINT ["/scanner"]
