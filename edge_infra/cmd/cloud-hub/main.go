// Command cloud-hub runs the centralized MQTT broker, CRAWDAD CSV writer, and HTTP status API.
package main

import (
	"flag"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/hub"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/mqttlite"
)

func main() {
	mqttListen := flag.String("mqtt-listen", "127.0.0.1:1883", "MQTT TCP listen address")
	httpListen := flag.String("http-listen", "127.0.0.1:8080", "HTTP API listen address")
	outDir := flag.String("out-dir", "", "Optional directory to write CRAWDAD-compatible CSVs")
	flag.Parse()

	collector, err := hub.New(*outDir, 200)
	if err != nil {
		log.Fatalf("init hub: %v", err)
	}
	defer collector.Close()

	broker := mqttlite.NewBroker()
	broker.OnPublish(collector.Ingest)

	ln, err := net.Listen("tcp", *mqttListen)
	if err != nil {
		log.Fatalf("listen mqtt %s: %v", *mqttListen, err)
	}
	go func() {
		log.Printf("MQTT broker listening on %s", *mqttListen)
		if err := broker.Serve(ln); err != nil {
			log.Printf("mqtt serve ended: %v", err)
		}
	}()

	srv := &http.Server{Addr: *httpListen, Handler: collector.Handler(90 * time.Second)}
	go func() {
		log.Printf("HTTP status API listening on http://%s", *httpListen)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Printf("http error: %v", err)
		}
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	<-sigCh
	_ = broker.Close()
	_ = srv.Close()
}
