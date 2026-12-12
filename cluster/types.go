// Package cluster implements LAN autodiscovery and workload sharing between
// ollama-cluster instances: when a model doesn't fit local VRAM (or the user
// explicitly asks), it spills onto another instance's spare GPU via
// llama.cpp RPC (api.Runner.RPCServers, see llm/llama_server.go's
// appendRPCArgs). Hub-shaped per request, like the rest of llama.cpp RPC
// (no worker-to-worker traffic, the head is the hub) -- any
// instance can be the transient head for one request while discoverable as
// a worker for someone else's, at the same time.
package cluster

import (
	"fmt"
	"net"
	"strconv"
	"time"

	"github.com/borism/ollama-cluster/ml"
)

// Peer is one other ollama-cluster instance seen on the LAN.
type Peer struct {
	// ID is a random per-process identifier so a node can ignore its own
	// broadcasts (it will see them via the same UDP broadcast it sent).
	ID string

	// Addr is our current best address for this peer: of Addrs, the one
	// probeLoop last measured the lowest RPC-port latency over, or, among
	// addresses whose latency is about the same, the one with the most
	// measured bandwidth (see chooseAddr). Until the
	// first probe completes it's provisionally the source IP the beacon
	// was seen from.
	Addr string

	// Addrs is every address this peer self-reported owning (one per
	// non-loopback interface), plus the beacon's own source IP. A
	// multi-homed peer (e.g. a laptop with both Ethernet and Wi-Fi up)
	// lists more than one; probeLoop dials each and Addr tracks whichever
	// is fastest, rather than whichever happened to carry a given beacon.
	Addrs []string

	// RPCPort is the ggml-rpc-server port on Addr, or 0 if this peer is
	// not currently willing to share (OLLAMA_CLUSTER_SHARE=0).
	RPCPort int

	// Devices is this peer's self-reported local devices (same shape
	// discover.GPUDevices returns locally).
	Devices []ml.DeviceInfo

	// ProtoMajor/ProtoMinor is the RPC_PROTO_MAJOR_VERSION/minor this
	// peer's ggml-rpc-server speaks (ggml/include/ggml-rpc.h). A head must
	// only use peers whose major matches its own and whose minor is <=
	// its own (enforced at handshake).
	ProtoMajor int
	ProtoMinor int

	// Version is the peer's ollama-cluster build version, for telling the
	// user what to install when ProtoIncompatibility is set. Empty for
	// builds that predate the field.
	Version string

	// Load is a coarse 0..1 self-reported utilization, a secondary signal
	// alongside Devices[].FreeMemory to avoid preferring a peer that is
	// technically not full but is busy.
	Load float64

	// Latency is our own last-measured round trip to this peer's RPC port
	// (a timed TCP dial, see discovery.go's probeLoop) -- zero until the
	// first successful probe. Unlike Load and Devices, this is not
	// self-reported: it depends on the path from *this* node, which the
	// peer can't know.
	Latency time.Duration

	// BandwidthMbps is our own last-measured one-way throughput to this
	// peer's Addr, in megabits/sec (a timed payload push, see
	// bandwidth.go's bandwidthLoop) -- zero until the first successful
	// measurement. Like Latency, this is not self-reported: it's specific
	// to the path from *this* node.
	BandwidthMbps float64

	// Relays is what this peer offers to forward to: the other peers it
	// reaches over a good link, each on an extra port of this peer. Empty
	// unless it runs with OLLAMA_CLUSTER_RELAY=1 (see relay.go).
	Relays []Relay

	// Route is how we reach this peer when that is through another peer's
	// relay instead of Addr. The zero value means directly.
	Route Route

	// LastSeen is when we last heard this peer's beacon.
	LastSeen time.Time
}

// Relay is one forwarding port a peer advertises in its beacon: connections to
// Port on the advertising peer are passed on to Peer's RPC port. Latency and
// bandwidth are the advertiser's own measurements to Peer.
type Relay struct {
	Peer          string  `json:"peer"`
	Port          int     `json:"port"`
	LatencyMs     float64 `json:"latency_ms,omitempty"`
	BandwidthMbps float64 `json:"bandwidth_mbps,omitempty"`
}

// Route is a chosen relay path to a peer, measured from this node: Via is the
// relay peer's ID, Addr its "host:port" for the target, and Latency (an RPC
// HELLO through the relay) and BandwidthMbps the figures it was chosen on.
type Route struct {
	Via           string
	Addr          string
	Latency       time.Duration
	BandwidthMbps float64
}

// RPCAddr is how the peer's ggml-rpc-server appears in --rpc: through the
// relay if a Route is set, else Addr and RPCPort. JoinHostPort brackets an
// IPv6 host; usablePeer keeps a peer at an address --rpc can't take
// (rpcHostProblem) from ever getting here.
func (p Peer) RPCAddr() string {
	if p.Route.Via != "" {
		return p.Route.Addr
	}
	return net.JoinHostPort(p.Addr, strconv.Itoa(p.RPCPort))
}

// ProtoIncompatibility returns "" if this peer's RPC protocol can pair with
// ours, else why not and which side to upgrade. Discovery keeps such peers
// so they can be shown; placement never schedules them (usablePeer).
func (p Peer) ProtoIncompatibility() string {
	if p.ProtoMajor == RPCProtoMajor && p.ProtoMinor <= RPCProtoMinor {
		return ""
	}
	fix := "upgrade the peer to match"
	if p.ProtoMajor > RPCProtoMajor || (p.ProtoMajor == RPCProtoMajor && p.ProtoMinor > RPCProtoMinor) {
		fix = "upgrade this node to match"
	}
	return fmt.Sprintf("speaks RPC protocol %d.%d, this node needs %d.%d: %s",
		p.ProtoMajor, p.ProtoMinor, RPCProtoMajor, RPCProtoMinor, fix)
}

// Stale reports whether this peer hasn't been heard from recently enough to
// still be trusted as available.
func (p Peer) Stale(now time.Time, ttl time.Duration) bool {
	return now.Sub(p.LastSeen) > ttl
}

// Config configures the discovery beacon (see discovery.go).
type Config struct {
	// Port is the UDP port used for both sending and receiving beacons.
	Port int

	// Interval is how often we announce our own presence.
	Interval time.Duration

	// TTL is how long since LastSeen before a peer is dropped from the table.
	TTL time.Duration

	// SelfID is this process's own random ID (see Peer.ID).
	SelfID string

	// SelfDevices is called fresh on every announce to get current local
	// device state (wire it to discover.GPUDevices).
	SelfDevices func() []ml.DeviceInfo

	// SelfRPCPort returns the current ggml-rpc-server port, or 0 if not
	// sharing right now (wire it to a *llm.RPCWorker's Addr()).
	SelfRPCPort func() int

	// SelfLoad returns this instance's own current 0..1 utilization.
	SelfLoad func() float64

	// Seeds is an optional list of "host:port" discovery-beacon addresses
	// to unicast our announcement to directly, in addition to the LAN
	// broadcast (see broadcastAddrs in discovery.go) -- the way to reach a
	// peer outside this host's broadcast domain (UDP broadcast doesn't
	// cross a subnet/VLAN boundary). Typically only a head needs seeds
	// configured, pointing at cross-subnet workers: a worker that learns
	// about the head via a seeded announcement never needs to reach other
	// workers back (see the package doc -- hub-shaped, no worker-to-worker
	// traffic). A seed that fails to resolve is logged and skipped, not
	// fatal to Start.
	Seeds []string

	// Relay turns on forwarding for other nodes (OLLAMA_CLUSTER_RELAY, see
	// relay.go): this node opens an extra port per peer it reaches over a good
	// link and advertises it in the beacon.
	Relay bool
}
