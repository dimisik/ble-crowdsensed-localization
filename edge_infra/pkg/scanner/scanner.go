// Package scanner implements the Raspberry Pi edge BLE scanner node (arXiv:1802.08782 Sec. III-C).
package scanner

import (
	"bufio"
	"encoding/hex"
	"encoding/json"
	"io"
	"net"
	"strings"
	"sync"
	"time"

	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/ibeacon"
	"github.com/dimisik/ble-crowdsensed-localization/edge_infra/pkg/protocol"
)

// DefaultExitTimeout matches the 30-second proximity exit threshold described in the paper.
const DefaultExitTimeout = 30 * time.Second

type session struct {
	inTime   time.Time
	lastSeen time.Time
}

// PresenceTracker maintains per-beacon proximity intervals using a map (O(1) lookup).
type PresenceTracker struct {
	mu          sync.Mutex
	scannerID   string
	exitTimeout time.Duration
	active      map[uint16]*session
}

func NewPresenceTracker(scannerID string, exitTimeout time.Duration) *PresenceTracker {
	if exitTimeout <= 0 {
		exitTimeout = DefaultExitTimeout
	}
	return &PresenceTracker{
		scannerID:   scannerID,
		exitTimeout: exitTimeout,
		active:      make(map[uint16]*session),
	}
}

// Observe records a packet reception for beaconID at timestamp now.
func (p *PresenceTracker) Observe(beaconID uint16, now time.Time) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if s, ok := p.active[beaconID]; ok {
		s.lastSeen = now
		return
	}
	p.active[beaconID] = &session{inTime: now, lastSeen: now}
}

// FlushExpired returns Check-In/Check-Out intervals for beacons silent longer than exitTimeout.
func (p *PresenceTracker) FlushExpired(now time.Time) []protocol.PresenceMessage {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []protocol.PresenceMessage
	for bid, s := range p.active {
		if now.Sub(s.lastSeen) > p.exitTimeout {
			out = append(out, protocol.PresenceMessage{
				BeaconID:  bid,
				InTime:    s.inTime,
				OutTime:   s.lastSeen,
				ScannerID: p.scannerID,
			})
			delete(p.active, bid)
		}
	}
	return out
}

// ActiveCount reports how many beacons are currently checked in at this scanner.
func (p *PresenceTracker) ActiveCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.active)
}

// Publisher abstracts MQTT publication for unit testing or live mqttlite/external brokers.
type Publisher interface {
	Publish(topic string, payload []byte) error
}

// Node coordinates RSSI forwarding, Check-In/Out tracking, and liveness heartbeats.
type Node struct {
	ScannerID  string
	UUIDFilter string
	Pub        Publisher
	Tracker    *PresenceTracker
}

func NewNode(scannerID, uuidFilter string, exitTimeout time.Duration, pub Publisher) *Node {
	return &Node{
		ScannerID:  scannerID,
		UUIDFilter: strings.ReplaceAll(strings.ToLower(strings.TrimSpace(uuidFilter)), "-", ""),
		Pub:        pub,
		Tracker:    NewPresenceTracker(scannerID, exitTimeout),
	}
}

// HandleAdv parses raw BLE advertising LTV structures and publishes matching iBeacon RSSI events.
func (n *Node) HandleAdv(advPayload []byte, rssi int, now time.Time) (bool, error) {
	frame, ok := ibeacon.ParseADStructures(advPayload)
	if !ok {
		return false, nil
	}
	if n.UUIDFilter != "" && frame.UUID != n.UUIDFilter {
		return false, nil
	}
	n.Tracker.Observe(frame.Minor, now)
	msg, err := json.Marshal(protocol.RSSIMessage{
		BeaconID:  frame.Minor,
		RSSI:      rssi,
		SeenAt:    now.UTC(),
		ScannerID: n.ScannerID,
	})
	if err != nil {
		return false, err
	}
	if err := n.Pub.Publish(protocol.TopicRSSI, msg); err != nil {
		return false, err
	}
	return true, nil
}

// FlushPresence publishes any expired Check-In/Check-Out intervals.
func (n *Node) FlushPresence(now time.Time) (int, error) {
	evts := n.Tracker.FlushExpired(now)
	for _, ev := range evts {
		ev.InTime = ev.InTime.UTC()
		ev.OutTime = ev.OutTime.UTC()
		b, err := json.Marshal(ev)
		if err != nil {
			return 0, err
		}
		if err := n.Pub.Publish(protocol.TopicPresence, b); err != nil {
			return 0, err
		}
	}
	return len(evts), nil
}

// SendHeartbeat emits a node liveness message.
func (n *Node) SendHeartbeat(now time.Time) error {
	b, err := json.Marshal(protocol.HeartbeatMessage{
		ScannerID: n.ScannerID,
		SentAt:    now.UTC(),
		Addr:      localIPv4(),
	})
	if err != nil {
		return err
	}
	return n.Pub.Publish(protocol.TopicHeartbeat, b)
}

// ReadHexStream reads `<hex_ad_payload> <rssi_dbm>` lines (e.g., piped from BlueZ capture)
// until EOF and forwards every matching iBeacon packet.
func (n *Node) ReadHexStream(r io.Reader) (int, error) {
	sc := bufio.NewScanner(r)
	count := 0
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 1 {
			continue
		}
		raw, err := hex.DecodeString(fields[0])
		if err != nil {
			continue
		}
		rssi := -70
		if len(fields) >= 2 {
			// simple parse without extra imports beyond strconv
			rssi = parseIntDefault(fields[1], -70)
		}
		ok, err := n.HandleAdv(raw, rssi, time.Now().UTC())
		if err != nil {
			return count, err
		}
		if ok {
			count++
		}
	}
	return count, sc.Err()
}

func parseIntDefault(s string, fallback int) int {
	neg := false
	if strings.HasPrefix(s, "-") {
		neg = true
		s = s[1:]
	}
	if s == "" {
		return fallback
	}
	v := 0
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return fallback
		}
		v = v*10 + int(s[i]-'0')
	}
	if neg {
		return -v
	}
	return v
}

func localIPv4() string {
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return "127.0.0.1"
	}
	for _, a := range addrs {
		if ipnet, ok := a.(*net.IPNet); ok && !ipnet.IP.IsLoopback() {
			if v4 := ipnet.IP.To4(); v4 != nil {
				return v4.String()
			}
		}
	}
	return "127.0.0.1"
}
