// Command edge-scanner runs the BLE iBeacon edge forwarding node for a Raspberry Pi scanner.
package main

import (
	"flag"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/ibeacon"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/mqttlite"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/scanner"
)

func main() {
	scannerID := flag.String("scanner-id", envOr("SCANNER_ID", "rpi-00"), "Edge scanner ID")
	broker := flag.String("broker", envOr("MQTT_BROKER", "127.0.0.1:1883"), "MQTT broker host:port")
	uuidFilter := flag.String("uuid-filter", os.Getenv("BEACON_UUID"), "Optional 32-hex iBeacon UUID filter")
	exitTimeout := flag.Duration("exit-timeout", scanner.DefaultExitTimeout, "Proximity exit timeout")
	hbInterval := flag.Duration("heartbeat", 60*time.Second, "Heartbeat interval")
	simulate := flag.Bool("simulate", false, "Emit synthetic 1 Hz iBeacon frames and exit")
	flag.Parse()

	client, err := mqttlite.Dial(*broker, *scannerID, os.Getenv("MQTT_USER"), os.Getenv("MQTT_PASS"))
	if err != nil {
		log.Fatalf("connect MQTT broker %s: %v", *broker, err)
	}
	defer client.Close()

	node := scanner.NewNode(*scannerID, *uuidFilter, *exitTimeout, client)
	_ = node.SendHeartbeat(time.Now().UTC())

	if *simulate {
		uuid := *uuidFilter
		if uuid == "" {
			uuid = "00112233445566778899aabbccddeeff"
		}
		for _, bid := range []uint16{5, 15} {
			adv, err := ibeacon.WrapADStructure(ibeacon.Frame{UUID: uuid, Major: 0, Minor: bid, TxPower: -59})
			if err != nil {
				log.Fatal(err)
			}
			t0 := time.Now().UTC()
			if _, err := node.HandleAdv(adv, -72, t0); err != nil {
				log.Fatal(err)
			}
			// Simulate exit after timeout
			if _, err := node.FlushPresence(t0.Add(*exitTimeout + time.Second)); err != nil {
				log.Fatal(err)
			}
		}
		log.Printf("[%s] simulated packets published to %s", *scannerID, *broker)
		return
	}

	stop := make(chan struct{})
	go func() {
		flushTk := time.NewTicker(10 * time.Second)
		hbTk := time.NewTicker(*hbInterval)
		defer flushTk.Stop()
		defer hbTk.Stop()
		for {
			select {
			case <-flushTk.C:
				_, _ = node.FlushPresence(time.Now().UTC())
			case <-hbTk.C:
				_ = node.SendHeartbeat(time.Now().UTC())
			case <-stop:
				return
			}
		}
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sigCh
		close(stop)
		os.Exit(0)
	}()

	n, err := node.ReadHexStream(os.Stdin)
	close(stop)
	log.Printf("[%s] processed %d iBeacon frames (err=%v)", *scannerID, n, err)
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
