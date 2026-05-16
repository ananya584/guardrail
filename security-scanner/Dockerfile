# Production-oriented scanner image (multi-stage, non-root capable).

FROM golang:1.22-alpine AS build
RUN apk add --no-cache git ca-certificates
WORKDIR /src
COPY services/security-scanner/go.mod ./
COPY services/security-scanner/*.go services/security-scanner/patterns.json ./
RUN --mount=type=cache,target=/go/pkg/mod \
    CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /scanner .

FROM alpine:3.20
RUN apk add --no-cache ca-certificates tesseract-ocr tesseract-ocr-eng poppler-utils && \
    adduser -D -H -u 65532 scanner
USER scanner
COPY --from=build /scanner /scanner
COPY --from=build /src/patterns.json /app/patterns.json
EXPOSE 8085
ENV SCANNER_PATTERNS_FILE=/app/patterns.json
ENTRYPOINT ["/scanner"]
