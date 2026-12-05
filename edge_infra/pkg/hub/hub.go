// Package hub implements the cloud MQTT collector, CRAWDAD-compatible CSV sink, and HTTP API.
package hub

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"sync"
	"time"

	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/protocol"
)

const tsFormat = "2006-01-02 15:04:05"

// Hub ingests RSSI, Presence, and Heartbeat MQTT messages, retains recent history,
// optionally writes CRAWDAD-compatible CSV files, and serves a REST status API.
type Hub struct {
	mu           sync.Mutex
	maxRecent    int
	rssiCount    uint64
	presCount    uint64
	recentRSSI   []protocol.RSSIMessage
	recentPres   []protocol.PresenceMessage
	scanners     map[string]protocol.HeartbeatMessage
	rssiCSV      *csv.Writer
	rssiFile     *os.File
	presCSV      *csv.Writer
	presFile     *os.File
}

// New creates a Hub. If outDir is non-empty, creates RSSI Report.csv and
// Check-In Check-Out Report.csv matching the CRAWDAD unm/blebeacon schema.
func New(outDir string, maxRecent int) (*Hub, error) {
	if maxRecent <= 0 {
		maxRecent = 100
	}
	h := &Hub{
		maxRecent: maxRecent,
		scanners:  make(map[string]protocol.HeartbeatMessage),
	}
	if outDir != "" {
		if err := os.MkdirAll(outDir, 0755); err != nil {
			return nil, err
		}
		rf, err := os.Create(filepath.Join(outDir, "RSSI Report.csv"))
		if err != nil {
			return nil, err
		}
		rw := csv.NewWriter(rf)
		_ = rw.Write([]string{"entry_id", "beacon_id", "rssi", "time_seen", "rpi_id"})
		rw.Flush()

		pf, err := os.Create(filepath.Join(outDir, "Check-In Check-Out Report.csv"))
		if err != nil {
			_ = rf.Close()
			return nil, err
		}
		pw := csv.NewWriter(pf)
		_ = pw.Write([]string{"entry_id", "beacon_id", "in_time", "out_time", "rpi_id"})
		pw.Flush()

		h.rssiFile, h.rssiCSV = rf, rw
		h.presFile, h.presCSV = pf, pw
	}
	return h, nil
}

// Close flushes and closes any open CSV sinks.
func (h *Hub) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.rssiCSV != nil {
		h.rssiCSV.Flush()
		_ = h.rssiFile.Close()
	}
	if h.presCSV != nil {
		h.presCSV.Flush()
		_ = h.presFile.Close()
	}
	return nil
}

// Ingest handles one MQTT message delivered on any telemetry topic.
func (h *Hub) Ingest(topic string, payload []byte) {
	switch topic {
	case protocol.TopicRSSI:
		var m protocol.RSSIMessage
		if json.Unmarshal(payload, &m) != nil {
			return
		}
		h.mu.Lock()
		h.rssiCount++
		h.recentRSSI = append(h.recentRSSI, m)
		if len(h.recentRSSI) > h.maxRecent {
			h.recentRSSI = append([]protocol.RSSIMessage{}, h.recentRSSI[len(h.recentRSSI)-h.maxRecent:]...)
		}
		if h.rssiCSV != nil {
			_ = h.rssiCSV.Write([]string{
				strconv.FormatUint(h.rssiCount, 10),
				strconv.Itoa(int(m.BeaconID)),
				strconv.Itoa(m.RSSI),
				m.SeenAt.UTC().Format(tsFormat),
				m.ScannerID,
			})
			h.rssiCSV.Flush()
		}
		h.mu.Unlock()

	case protocol.TopicPresence:
		var m protocol.PresenceMessage
		if json.Unmarshal(payload, &m) != nil {
			return
		}
		h.mu.Lock()
		h.presCount++
		h.recentPres = append(h.recentPres, m)
		if len(h.recentPres) > h.maxRecent {
			h.recentPres = append([]protocol.PresenceMessage{}, h.recentPres[len(h.recentPres)-h.maxRecent:]...)
		}
		if h.presCSV != nil {
			_ = h.presCSV.Write([]string{
				strconv.FormatUint(h.presCount, 10),
				strconv.Itoa(int(m.BeaconID)),
				m.InTime.UTC().Format(tsFormat),
				m.OutTime.UTC().Format(tsFormat),
				m.ScannerID,
			})
			h.presCSV.Flush()
		}
		h.mu.Unlock()

	case protocol.TopicHeartbeat:
		var m protocol.HeartbeatMessage
		if json.Unmarshal(payload, &m) != nil {
			return
		}
		h.mu.Lock()
		h.scanners[m.ScannerID] = m
		h.mu.Unlock()
	}
}

type scannerStatus struct {
	ScannerID string    `json:"scanner_id"`
	LastSeen  time.Time `json:"last_seen"`
	Addr      string    `json:"addr"`
	Online    bool      `json:"online"`
}

// Handler returns an http.Handler exposing / and /api/v1/{scanners,rssi,presence}.
func (h *Hub) Handler(aliveWindow time.Duration) http.Handler {
	if aliveWindow <= 0 {
		aliveWindow = 90 * time.Second
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/scanners", func(w http.ResponseWriter, r *http.Request) {
		cutoff := time.Now().UTC().Add(-aliveWindow)
		h.mu.Lock()
		list := make([]scannerStatus, 0, len(h.scanners))
		online := 0
		for _, hb := range h.scanners {
			up := !hb.SentAt.Before(cutoff)
			if up {
				online++
			}
			list = append(list, scannerStatus{
				ScannerID: hb.ScannerID,
				LastSeen:  hb.SentAt,
				Addr:      hb.Addr,
				Online:    up,
			})
		}
		h.mu.Unlock()
		sort.Slice(list, func(i, j int) bool { return list[i].ScannerID < list[j].ScannerID })
		writeJSON(w, map[string]interface{}{"scanners": list, "online": online})
	})

	mux.HandleFunc("/api/v1/rssi", func(w http.ResponseWriter, r *http.Request) {
		h.mu.Lock()
		cnt := h.rssiCount
		items := append([]protocol.RSSIMessage{}, h.recentRSSI...)
		h.mu.Unlock()
		writeJSON(w, map[string]interface{}{"total_rssi": cnt, "recent": items})
	})

	mux.HandleFunc("/api/v1/presence", func(w http.ResponseWriter, r *http.Request) {
		h.mu.Lock()
		cnt := h.presCount
		items := append([]protocol.PresenceMessage{}, h.recentPres...)
		h.mu.Unlock()
		writeJSON(w, map[string]interface{}{"total_presence": cnt, "recent": items})
	})

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		h.mu.Lock()
		rc, pc, ns := h.rssiCount, h.presCount, len(h.scanners)
		h.mu.Unlock()
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = fmt.Fprintf(w,
			"<!doctype html><html><body><h1>BLEBeacon Cloud Hub</h1>"+
				"<p>Scanners: %d | RSSI packets: %d | Check-In/Out events: %d</p>"+
				"<ul><li><a href='/api/v1/scanners'>/api/v1/scanners</a></li>"+
				"<li><a href='/api/v1/rssi'>/api/v1/rssi</a></li>"+
				"<li><a href='/api/v1/presence'>/api/v1/presence</a></li></ul></body></html>",
			ns, rc, pc)
	})
	return mux
}

func writeJSON(w http.ResponseWriter, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}
