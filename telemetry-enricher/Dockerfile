FROM golang:1.22-alpine AS builder
RUN apk add --no-cache git ca-certificates
WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY pricing/ ./pricing/
COPY enricher/ ./enricher/
COPY api/ ./api/
COPY main.go ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /app/enricher-bin .

FROM alpine:3.19
RUN apk add --no-cache ca-certificates \
  && adduser -D -H -u 65532 enricher
USER enricher
COPY --from=builder /app/enricher-bin /usr/local/bin/enricher
EXPOSE 8090
ENTRYPOINT ["enricher"]
