// Package mqttlite implements a minimal OASIS MQTT v3.1.1 QoS-0/QoS-1 broker and client
// using only the Go standard library.
package mqttlite

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
)

const (
	pktConnect    = 1
	pktConnAck    = 2
	pktPublish    = 3
	pktPubAck     = 4
	pktSubscribe  = 8
	pktSubAck     = 9
	pktPingReq    = 12
	pktPingResp   = 13
	pktDisconnect = 14
)

func encodeVarInt(n int) []byte {
	var out []byte
	for {
		b := byte(n % 128)
		n /= 128
		if n > 0 {
			b |= 0x80
		}
		out = append(out, b)
		if n == 0 {
			break
		}
	}
	return out
}

func writeString(buf []byte, s string) []byte {
	var hdr [2]byte
	binary.BigEndian.PutUint16(hdr[:], uint16(len(s)))
	buf = append(buf, hdr[:]...)
	return append(buf, s...)
}

func readString(b []byte) (string, int, error) {
	if len(b) < 2 {
		return "", 0, io.ErrUnexpectedEOF
	}
	n := int(binary.BigEndian.Uint16(b[:2]))
	if len(b) < 2+n {
		return "", 0, io.ErrUnexpectedEOF
	}
	return string(b[2 : 2+n]), 2 + n, nil
}

func writePacket(w io.Writer, pktType byte, flags byte, body []byte) error {
	hdr := append([]byte{(pktType << 4) | (flags & 0x0f)}, encodeVarInt(len(body))...)
	if _, err := w.Write(hdr); err != nil {
		return err
	}
	if len(body) > 0 {
		_, err := w.Write(body)
		return err
	}
	return nil
}

func readPacket(r *bufio.Reader) (pktType byte, flags byte, body []byte, err error) {
	fb, err := r.ReadByte()
	if err != nil {
		return 0, 0, nil, err
	}
	pktType = fb >> 4
	flags = fb & 0x0f
	mult := 1
	rem := 0
	for i := 0; i < 4; i++ {
		digit, err := r.ReadByte()
		if err != nil {
			return 0, 0, nil, err
		}
		rem += int(digit&0x7f) * mult
		if digit&0x80 == 0 {
			break
		}
		mult *= 128
	}
	body = make([]byte, rem)
	if _, err := io.ReadFull(r, body); err != nil {
		return 0, 0, nil, err
	}
	return pktType, flags, body, nil
}

// Broker is a lightweight in-process MQTT v3.1.1 broker supporting multiple concurrent clients.
type Broker struct {
	mu      sync.RWMutex
	subs    map[string]map[*brokerConn]struct{}
	conns   map[*brokerConn]struct{}
	hooks   []func(topic string, payload []byte)
	ln      net.Listener
	closed  bool
	onClose chan struct{}
}

type brokerConn struct {
	conn net.Conn
	wmu  sync.Mutex
}

func NewBroker() *Broker {
	return &Broker{
		subs:    make(map[string]map[*brokerConn]struct{}),
		conns:   make(map[*brokerConn]struct{}),
		onClose: make(chan struct{}),
	}
}

// OnPublish registers an in-process callback invoked for every message published to the broker.
func (b *Broker) OnPublish(fn func(topic string, payload []byte)) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.hooks = append(b.hooks, fn)
}

func (b *Broker) Serve(ln net.Listener) error {
	b.mu.Lock()
	b.ln = ln
	b.mu.Unlock()

	for {
		c, err := ln.Accept()
		if err != nil {
			select {
			case <-b.onClose:
				return nil
			default:
				return err
			}
		}
		bc := &brokerConn{conn: c}
		b.mu.Lock()
		b.conns[bc] = struct{}{}
		b.mu.Unlock()
		go b.handleConn(bc)
	}
}

func (b *Broker) Close() error {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return nil
	}
	b.closed = true
	close(b.onClose)
	ln := b.ln
	for bc := range b.conns {
		_ = bc.conn.Close()
	}
	b.mu.Unlock()
	if ln != nil {
		return ln.Close()
	}
	return nil
}

func (b *Broker) removeConn(bc *brokerConn) {
	b.mu.Lock()
	delete(b.conns, bc)
	for _, m := range b.subs {
		delete(m, bc)
	}
	b.mu.Unlock()
	_ = bc.conn.Close()
}

func (b *Broker) fanout(topic string, payload []byte) {
	b.mu.RLock()
	var targets []*brokerConn
	for bc := range b.subs[topic] {
		targets = append(targets, bc)
	}
	hooks := append([]func(string, []byte){}, b.hooks...)
	b.mu.RUnlock()

	for _, h := range hooks {
		h(topic, payload)
	}

	var body []byte
	body = writeString(body, topic)
	body = append(body, payload...)
	for _, bc := range targets {
		bc.wmu.Lock()
		_ = writePacket(bc.conn, pktPublish, 0, body)
		bc.wmu.Unlock()
	}
}

func (b *Broker) handleConn(bc *brokerConn) {
	defer b.removeConn(bc)
	r := bufio.NewReader(bc.conn)
	for {
		pt, flags, body, err := readPacket(r)
		if err != nil {
			return
		}
		switch pt {
		case pktConnect:
			bc.wmu.Lock()
			_ = writePacket(bc.conn, pktConnAck, 0, []byte{0x00, 0x00})
			bc.wmu.Unlock()
		case pktPublish:
			qos := (flags >> 1) & 0x03
			topic, off, err := readString(body)
			if err != nil {
				return
			}
			if qos == 1 {
				if len(body) < off+2 {
					return
				}
				pktID := body[off : off+2]
				off += 2
				bc.wmu.Lock()
				_ = writePacket(bc.conn, pktPubAck, 0, pktID)
				bc.wmu.Unlock()
			}
			payload := make([]byte, len(body)-off)
			copy(payload, body[off:])
			b.fanout(topic, payload)
		case pktSubscribe:
			if len(body) < 2 {
				return
			}
			pktID := body[:2]
			pos := 2
			var granted []byte
			for pos < len(body) {
				topic, n, err := readString(body[pos:])
				if err != nil || pos+n >= len(body) {
					return
				}
				pos += n + 1
				b.mu.Lock()
				if b.subs[topic] == nil {
					b.subs[topic] = make(map[*brokerConn]struct{})
				}
				b.subs[topic][bc] = struct{}{}
				b.mu.Unlock()
				granted = append(granted, 0x01)
			}
			ack := append([]byte{pktID[0], pktID[1]}, granted...)
			bc.wmu.Lock()
			_ = writePacket(bc.conn, pktSubAck, 0, ack)
			bc.wmu.Unlock()
		case pktPingReq:
			bc.wmu.Lock()
			_ = writePacket(bc.conn, pktPingResp, 0, nil)
			bc.wmu.Unlock()
		case pktDisconnect:
			return
		}
	}
}

// Client is a minimal MQTT v3.1.1 QoS-0/QoS-1 publisher/subscriber.
type Client struct {
	conn   net.Conn
	wmu    sync.Mutex
	mu     sync.Mutex
	nextID uint16
	acks   map[uint16]chan struct{}
	subs   map[string][]func(string, []byte)
	done   chan struct{}
}

// Dial connects and sends an MQTT v3.1.1 CONNECT packet.
func Dial(addr, clientID, username, password string) (*Client, error) {
	conn, err := net.Dial("tcp", addr)
	if err != nil {
		return nil, err
	}
	var cFlags byte = 0x02 // clean session
	if username != "" {
		cFlags |= 0x80
		if password != "" {
			cFlags |= 0x40
		}
	}
	var body []byte
	body = writeString(body, "MQTT")
	body = append(body, 0x04, cFlags, 0x00, 60)
	body = writeString(body, clientID)
	if username != "" {
		body = writeString(body, username)
		if password != "" {
			body = writeString(body, password)
		}
	}
	if err := writePacket(conn, pktConnect, 0, body); err != nil {
		_ = conn.Close()
		return nil, err
	}
	r := bufio.NewReader(conn)
	pt, _, resp, err := readPacket(r)
	if err != nil || pt != pktConnAck || len(resp) < 2 || resp[1] != 0x00 {
		_ = conn.Close()
		return nil, fmt.Errorf("mqtt connect rejected (pt=%d err=%v)", pt, err)
	}
	cl := &Client{
		conn:   conn,
		nextID: 1,
		acks:   make(map[uint16]chan struct{}),
		subs:   make(map[string][]func(string, []byte)),
		done:   make(chan struct{}),
	}
	go cl.readLoop(r)
	return cl, nil
}

func (c *Client) readLoop(r *bufio.Reader) {
	defer close(c.done)
	for {
		pt, flags, body, err := readPacket(r)
		if err != nil {
			return
		}
		switch pt {
		case pktPublish:
			qos := (flags >> 1) & 0x03
			topic, off, err := readString(body)
			if err != nil {
				return
			}
			if qos == 1 && len(body) >= off+2 {
				pktID := body[off : off+2]
				off += 2
				c.wmu.Lock()
				_ = writePacket(c.conn, pktPubAck, 0, pktID)
				c.wmu.Unlock()
			}
			payload := body[off:]
			c.mu.Lock()
			fns := append([]func(string, []byte){}, c.subs[topic]...)
			c.mu.Unlock()
			for _, fn := range fns {
				fn(topic, payload)
			}
		case pktPubAck, pktSubAck:
			if len(body) >= 2 {
				id := binary.BigEndian.Uint16(body[:2])
				c.mu.Lock()
				ch := c.acks[id]
				delete(c.acks, id)
				c.mu.Unlock()
				if ch != nil {
					close(ch)
				}
			}
		}
	}
}

func (c *Client) allocID() (uint16, chan struct{}) {
	c.mu.Lock()
	defer c.mu.Unlock()
	id := c.nextID
	c.nextID++
	if c.nextID == 0 {
		c.nextID = 1
	}
	ch := make(chan struct{})
	c.acks[id] = ch
	return id, ch
}

// Publish sends a QoS-1 message and awaits PUBACK.
func (c *Client) Publish(topic string, payload []byte) error {
	id, ch := c.allocID()
	var body []byte
	body = writeString(body, topic)
	var idBytes [2]byte
	binary.BigEndian.PutUint16(idBytes[:], id)
	body = append(body, idBytes[:]...)
	body = append(body, payload...)

	c.wmu.Lock()
	err := writePacket(c.conn, pktPublish, 0x02, body)
	c.wmu.Unlock()
	if err != nil {
		return err
	}
	select {
	case <-ch:
		return nil
	case <-c.done:
		return errors.New("mqttlite: connection closed awaiting PUBACK")
	}
}

// Subscribe registers a handler for topic at QoS 1.
func (c *Client) Subscribe(topic string, fn func(topic string, payload []byte)) error {
	c.mu.Lock()
	c.subs[topic] = append(c.subs[topic], fn)
	c.mu.Unlock()

	id, ch := c.allocID()
	var body []byte
	var idBytes [2]byte
	binary.BigEndian.PutUint16(idBytes[:], id)
	body = append(body, idBytes[:]...)
	body = writeString(body, topic)
	body = append(body, 0x01)

	c.wmu.Lock()
	err := writePacket(c.conn, pktSubscribe, 0x02, body)
	c.wmu.Unlock()
	if err != nil {
		return err
	}
	select {
	case <-ch:
		return nil
	case <-c.done:
		return errors.New("mqttlite: connection closed awaiting SUBACK")
	}
}

func (c *Client) Close() error {
	c.wmu.Lock()
	_ = writePacket(c.conn, pktDisconnect, 0, nil)
	c.wmu.Unlock()
	return c.conn.Close()
}
