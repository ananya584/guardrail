package main

import (
	"log"
	"net/http"
	"os"
	"strconv"

	"github.com/quamin/telemetry-enricher/api"
)

func main() {
	port := 8090
	if p := os.Getenv("ENRICHER_PORT"); p != "" {
		if n, err := strconv.Atoi(p); err == nil && n > 0 && n < 65536 {
			port = n
		}
	}

	handler := api.Router()

	addr := ":" + strconv.Itoa(port)
	log.Printf("telemetry-enricher starting on %s", addr)

	if err := http.ListenAndServe(addr, handler); err != nil {
		log.Fatalf("server error: %v", err)
	}
}
