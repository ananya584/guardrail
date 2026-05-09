FROM golang:1.22-alpine AS builder
WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -o /app/enricher-bin .

FROM alpine:3.19
RUN apk add --no-cache ca-certificates
COPY --from=builder /app/enricher-bin /usr/local/bin/enricher
EXPOSE 8090
CMD ["enricher"]
