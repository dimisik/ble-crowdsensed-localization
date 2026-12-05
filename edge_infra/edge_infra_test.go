package edge_infra_test

import (
	"encoding/json"
	"net"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/hub"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/ibeacon"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/mqttlite"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/scanner"
)

func TestIBeaconADRoundTrip(t *testing.T) {
	want := ibeacon.Frame{
		UUID:    "00112233445566778899aabbccddeeff",
		Major:   12,
		Minor:   46,
		TxPower: -59,
	}
	ad, err := ibeacon.WrapADStructure(want)
	if err != nil {
		t.Fatalf("WrapADStructure: %v", err)
	}
	got, ok := ibeacon.ParseADStructures(ad)
	if !ok {
		t.Fatalf("ParseADStructures failed to decode frame")
	}
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

func TestPresenceTrackerConcurrentExits(t *testing.T) {
	tr := scanner.NewPresenceTracker("rpi-01", 30*time.Second)
	t0 := time.Date(2016, 10, 17, 12, 0, 0, 0, time.UTC)

	for _, id := range []uint16{5, 10, 15, 20} {
		tr.Observe(id, t0)
	}
	tr.Observe(15, t0.Add(25*time.Second))

	exits := tr.FlushExpired(t0.Add(35 * time.Second))
	if len(exits) != 3 {
		t.Fatalf("expected 3 expired exits, got %d (%+v)", len(exits), exits)
	}
	if tr.ActiveCount() != 1 {
		t.Fatalf("expected 1 remaining active beacon, got %d", tr.ActiveCount())
	}
}

func TestEndToEndMQTTPipelineAndCSVSink(t *testing.T) {
	tmp := t.TempDir()
	collector, err := hub.New(tmp, 50)
	if err != nil {
		t.Fatalf("hub.New: %v", err)
	}
	defer collector.Close()

	broker := mqttlite.NewBroker()
	broker.OnPublish(collector.Ingest)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	go func() { _ = broker.Serve(ln) }()
	defer broker.Close()

	cl, err := mqttlite.Dial(ln.Addr().String(), "rpi-27", "", "")
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer cl.Close()

	node := scanner.NewNode("rpi-27", "00112233445566778899aabbccddeeff", 30*time.Second, cl)
	now := time.Now().UTC()
	if err := node.SendHeartbeat(now); err != nil {
		t.Fatalf("SendHeartbeat: %v", err)
	}

	ad, _ := ibeacon.WrapADStructure(ibeacon.Frame{
		UUID: "00112233445566778899aabbccddeeff", Major: 1, Minor: 46, TxPower: -60,
	})
	if ok, err := node.HandleAdv(ad, -71, now); !ok || err != nil {
		t.Fatalf("HandleAdv: ok=%v err=%v", ok, err)
	}
	if n, err := node.FlushPresence(now.Add(31 * time.Second)); n != 1 || err != nil {
		t.Fatalf("FlushPresence: n=%d err=%v", n, err)
	}

	// Verify HTTP status endpoints
	handler := collector.Handler(90 * time.Second)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest("GET", "/api/v1/scanners", nil))
	var scResp struct {
		Online int `json:"online"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &scResp); err != nil || scResp.Online != 1 {
		t.Fatalf("unexpected /api/v1/scanners body: %s (err=%v)", rec.Body.String(), err)
	}

	rec2 := httptest.NewRecorder()
	handler.ServeHTTP(rec2, httptest.NewRequest("GET", "/api/v1/rssi", nil))
	var rssiResp struct {
		TotalRSSI uint64 `json:"total_rssi"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &rssiResp); err != nil || rssiResp.TotalRSSI != 1 {
		t.Fatalf("unexpected /api/v1/rssi body: %s (err=%v)", rec2.Body.String(), err)
	}

	// Verify CRAWDAD-compatible CSV output
	rssiCSV, err := os.ReadFile(filepath.Join(tmp, "RSSI Report.csv"))
	if err != nil {
		t.Fatalf("read RSSI Report.csv: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(rssiCSV)), "\n")
	if len(lines) != 2 || strings.TrimSpace(lines[0]) != "entry_id,beacon_id,rssi,time_seen,rpi_id" {
		t.Fatalf("unexpected CSV content:\n%s", string(rssiCSV))
	}
}
