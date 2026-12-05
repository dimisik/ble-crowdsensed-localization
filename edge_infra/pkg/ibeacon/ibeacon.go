// Package ibeacon decodes and encodes Apple iBeacon frames from BLE advertising payloads.
package ibeacon

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
)

// Frame represents a decoded iBeacon manufacturer advertisement payload.
type Frame struct {
	UUID    string // 32-char lowercase hex UUID
	Major   uint16
	Minor   uint16
	TxPower int8
}

// ParseManufacturerData decodes a 25-byte Apple iBeacon Manufacturer Specific Data payload
// ([0x4c 0x00 0x02 0x15 <16B UUID> <2B Major> <2B Minor> <1B TxPower>]).
func ParseManufacturerData(b []byte) (Frame, bool) {
	if len(b) != 25 || b[0] != 0x4c || b[1] != 0x00 || b[2] != 0x02 || b[3] != 0x15 {
		return Frame{}, false
	}
	return Frame{
		UUID:    hex.EncodeToString(b[4:20]),
		Major:   binary.BigEndian.Uint16(b[20:22]),
		Minor:   binary.BigEndian.Uint16(b[22:24]),
		TxPower: int8(b[24]),
	}, true
}

// ParseADStructures walks Bluetooth Core Spec LTV (length, type, value) AD structures
// and extracts the first iBeacon frame inside a Manufacturer Specific Data (0xFF) field.
func ParseADStructures(advPayload []byte) (Frame, bool) {
	for i := 0; i < len(advPayload); {
		length := int(advPayload[i])
		if length == 0 {
			break
		}
		end := i + 1 + length
		if end > len(advPayload) || length < 2 {
			return Frame{}, false
		}
		adType := advPayload[i+1]
		adData := advPayload[i+2 : end]
		if adType == 0xff {
			if f, ok := ParseManufacturerData(adData); ok {
				return f, true
			}
		}
		i = end
	}
	return Frame{}, false
}

// EncodeManufacturerData encodes a Frame as a 25-byte Apple iBeacon manufacturer payload.
func EncodeManufacturerData(f Frame) ([]byte, error) {
	clean := strings.ReplaceAll(strings.ToLower(strings.TrimSpace(f.UUID)), "-", "")
	uuidBytes, err := hex.DecodeString(clean)
	if err != nil || len(uuidBytes) != 16 {
		return nil, errors.New("ibeacon: UUID must be 16 bytes (32 hex chars)")
	}
	out := make([]byte, 25)
	out[0], out[1], out[2], out[3] = 0x4c, 0x00, 0x02, 0x15
	copy(out[4:20], uuidBytes)
	binary.BigEndian.PutUint16(out[20:22], f.Major)
	binary.BigEndian.PutUint16(out[22:24], f.Minor)
	out[24] = byte(f.TxPower)
	return out, nil
}

// WrapADStructure wraps a 25-byte Manufacturer Specific Data payload inside a standard
// BLE 0xFF LTV AD structure (prepended by Flags 0x01=0x06).
func WrapADStructure(f Frame) ([]byte, error) {
	mfg, err := EncodeManufacturerData(f)
	if err != nil {
		return nil, fmt.Errorf("wrap AD: %w", err)
	}
	out := make([]byte, 0, 3+2+len(mfg))
	out = append(out, 0x02, 0x01, 0x06) // Flags: LE General Discoverable + BR/EDR Not Supported
	out = append(out, byte(1+len(mfg)), 0xff)
	out = append(out, mfg...)
	return out, nil
}
