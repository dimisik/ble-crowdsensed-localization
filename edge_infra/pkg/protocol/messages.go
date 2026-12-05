// Package protocol defines clean JSON telemetry messages for the 3-tier BLE sensing architecture.
package protocol

import "time"

const (
	TopicRSSI      = "ble/rssi"
	TopicPresence  = "ble/presence"
	TopicHeartbeat = "ble/heartbeat"
)

// RSSIMessage represents a single intercepted BLE advertisement forwarded to the cloud hub.
type RSSIMessage struct {
	BeaconID  uint16    `json:"beacon_id"`
	RSSI      int       `json:"rssi"`
	SeenAt    time.Time `json:"seen_at"`
	ScannerID string    `json:"scanner_id"`
}

// PresenceMessage represents a completed proximity interval emitted when a beacon leaves
// a scanner's range for longer than the exit timeout (Sec. III-C-2).
type PresenceMessage struct {
	BeaconID  uint16    `json:"beacon_id"`
	InTime    time.Time `json:"in_time"`
	OutTime   time.Time `json:"out_time"`
	ScannerID string    `json:"scanner_id"`
}

// HeartbeatMessage reports edge scanner liveness to the cloud collector.
type HeartbeatMessage struct {
	ScannerID string    `json:"scanner_id"`
	SentAt    time.Time `json:"sent_at"`
	Addr      string    `json:"addr"`
}
