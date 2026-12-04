package cluster

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/borism/ollama-cluster/api"
	"github.com/borism/ollama-cluster/ml"
)

func gpu(freeMB uint64) ml.DeviceInfo {
	return ml.DeviceInfo{FreeMemory: freeMB * 1024 * 1024}
}

func peer(addr string, rpcPort int, protoMajor, protoMinor int, freeMB uint64) Peer {
	return Peer{
		Addr:       addr,
		RPCPort:    rpcPort,
		ProtoMajor: protoMajor,
		ProtoMinor: protoMinor,
		Devices:    []ml.DeviceInfo{gpu(freeMB)},
	}
}

func peerAt(addr string, freeMB uint64, load float64, latency time.Duration) Peer {
	p := peer(addr, 50052, RPCProtoMajor, 0, freeMB)
	p.Load = load
	p.Latency = latency
	return p
}

func mib(n uint64) uint64 { return n * 1024 * 1024 }

func TestSelectRPCServers(t *testing.T) {
	cases := []struct {
		name     string
		gpus     []ml.DeviceInfo
		predict  uint64
		peers    []Peer
		opts     api.Options
		wantRPCs string
	}{
		{
			name:     "local already fits, no-op",
			gpus:     []ml.DeviceInfo{gpu(8000)},
			predict:  mib(4000),
			peers:    []Peer{peer("10.0.0.2", 50052, RPCProtoMajor, 0, 20000)},
			wantRPCs: "",
		},
		{
			name:     "one peer covers the shortfall",
			gpus:     []ml.DeviceInfo{gpu(2000)},
			predict:  mib(4000),
			peers:    []Peer{peer("10.0.0.2", 50052, RPCProtoMajor, 0, 20000)},
			wantRPCs: "10.0.0.2:50052",
		},
		{
			name:    "multiple peers needed",
			gpus:    []ml.DeviceInfo{gpu(1000)},
			predict: mib(10000),
			peers: []Peer{
				peer("10.0.0.2", 50052, RPCProtoMajor, 0, 6000),
				peer("10.0.0.3", 50052, RPCProtoMajor, 0, 5000),
				peer("10.0.0.4", 50052, RPCProtoMajor, 0, 1000),
			},
			// local available = 1000 MiB - 457 MiB MinimumMemory reserve = 543 MiB.
			// sorted descending by free memory: .2 (6000), .3 (5000), .4 (1000)
			// 543 + 6000 = 6543 < 10000, keep going
			// 6543 + 5000 = 11543 >= 10000, stop before adding .4
			wantRPCs: "10.0.0.2:50052,10.0.0.3:50052",
		},
		{
			name:    "wrong ProtoMajor is skipped",
			gpus:    []ml.DeviceInfo{gpu(1000)},
			predict: mib(10000),
			peers: []Peer{
				peer("10.0.0.2", 50052, RPCProtoMajor+1, 0, 50000),
				peer("10.0.0.3", 50052, RPCProtoMajor, 0, 12000),
			},
			wantRPCs: "10.0.0.3:50052",
		},
		{
			name:    "peer ProtoMinor above ours is skipped",
			gpus:    []ml.DeviceInfo{gpu(1000)},
			predict: mib(10000),
			peers: []Peer{
				peer("10.0.0.2", 50052, RPCProtoMajor, RPCProtoMinor+1, 50000),
				peer("10.0.0.3", 50052, RPCProtoMajor, 0, 12000),
			},
			wantRPCs: "10.0.0.3:50052",
		},
		{
			name:    "RPCPort zero is skipped",
			gpus:    []ml.DeviceInfo{gpu(1000)},
			predict: mib(10000),
			peers: []Peer{
				peer("10.0.0.2", 0, RPCProtoMajor, 0, 50000),
				peer("10.0.0.3", 50052, RPCProtoMajor, 0, 12000),
			},
			wantRPCs: "10.0.0.3:50052",
		},
		{
			name:     "explicit RPCServers already set is left untouched",
			gpus:     []ml.DeviceInfo{gpu(100)},
			predict:  mib(10000),
			peers:    []Peer{peer("10.0.0.2", 50052, RPCProtoMajor, 0, 50000)},
			opts:     api.Options{Runner: api.Runner{RPCServers: "1.2.3.4:9999"}},
			wantRPCs: "1.2.3.4:9999",
		},
		{
			name:     "zero usable peers leaves RPCServers empty",
			gpus:     []ml.DeviceInfo{gpu(100)},
			predict:  mib(10000),
			peers:    []Peer{peer("10.0.0.2", 0, RPCProtoMajor, 0, 50000)},
			wantRPCs: "",
		},
		{
			// A peer's share is llama.cpp's proportional split, which a small
			// peer can't be capped out of (#100): load locally instead.
			name:    "peers that can't cover the shortfall are not used",
			gpus:    []ml.DeviceInfo{gpu(100)},
			predict: mib(100000),
			peers: []Peer{
				peer("10.0.0.2", 50052, RPCProtoMajor, 0, 5000),
				peer("10.0.0.3", 50052, RPCProtoMajor, 0, 3000),
			},
			wantRPCs: "",
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := SelectRPCServers(c.gpus, c.predict, c.peers, c.opts)
			if got.RPCServers != c.wantRPCs {
				t.Errorf("RPCServers = %q, want %q", got.RPCServers, c.wantRPCs)
			}
		})
	}
}

// TestSelectRPCServersMinUsefulMemory: a peer with less than minUsefulMemory
// free is never worth the hop, even as the only candidate.
func TestSelectRPCServersMinUsefulMemory(t *testing.T) {
	got := SelectRPCServers(
		[]ml.DeviceInfo{gpu(100)},
		mib(10000),
		[]Peer{peer("10.0.0.2", 50052, RPCProtoMajor, 0, 1000)},
		api.Options{},
	)
	if got.RPCServers != "" {
		t.Fatalf("RPCServers = %q, want empty (peer below minUsefulMemory)", got.RPCServers)
	}
}

// TestSelectRPCServersMinUsefulMemoryBoundary pins the floor at 1 GiB, not
// the earlier 2 GiB: a peer with 1200 MiB free -- below the old floor,
// above the current one -- must be usable.
func TestSelectRPCServersMinUsefulMemoryBoundary(t *testing.T) {
	got := SelectRPCServers(
		[]ml.DeviceInfo{gpu(100)},
		mib(1000),
		[]Peer{peer("10.0.0.2", 50052, RPCProtoMajor, 0, 1200)},
		api.Options{},
	)
	want := "10.0.0.2:50052"
	if got.RPCServers != want {
		t.Fatalf("RPCServers = %q, want %q (peer above the 1 GiB floor)", got.RPCServers, want)
	}
}

// TestRPCAddr: an IPv6 host is bracketed, the only form a "host:port"
// parser can split, and IPv4 is unchanged (#34).
func TestRPCAddr(t *testing.T) {
	for addr, want := range map[string]string{
		"10.0.0.2":    "10.0.0.2:50052",
		"2001:db8::1": "[2001:db8::1]:50052",
		"fd12::7":     "[fd12::7]:50052",
	} {
		if got := rpcAddr(Peer{Addr: addr, RPCPort: 50052}); got != want {
			t.Errorf("rpcAddr(%s) = %q, want %q", addr, got, want)
		}
	}
}

// TestRPCHostProblem: IPv4 (link-local 169.254/16 too: Thunderbolt bridges
// use it and it needs no zone) can go into --rpc; IPv6 link-local never can,
// since --rpc can't carry its zone; other IPv6 only once llama.cpp RPC
// reaches IPv6 (rpcIPv6). A hostname is left for llama.cpp to resolve.
func TestRPCHostProblem(t *testing.T) {
	for host, ok := range map[string]bool{
		"10.0.0.2":         true,
		"169.254.10.2":     true,
		"127.0.0.1":        true,
		"::ffff:10.0.0.2":  true,
		"fe80::1":          false,
		"fe80::1%en0":      false,
		"2001:db8::1":      rpcIPv6,
		"fd12::7":          rpcIPv6,
		"peer.example.com": true,
	} {
		if got := rpcHostProblem(host); (got == "") != ok {
			t.Errorf("rpcHostProblem(%q) = %q, want usable=%v", host, got, ok)
		}
	}
	if got := rpcHostProblem("fe80::1"); !strings.Contains(got, "link-local") {
		t.Errorf("rpcHostProblem(fe80::1) = %q, want it to say link-local", got)
	}
}

// TestSelectRPCServersSkipsIPv6LinkLocal: a peer whose best address is IPv6
// link-local is never handed to --rpc, however much memory it has, and the
// placement log says why.
func TestSelectRPCServersSkipsIPv6LinkLocal(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	linkLocal := peer("fe80::1", 50052, RPCProtoMajor, 0, 50000)
	v4 := peer("10.0.0.3", 50052, RPCProtoMajor, 0, 12000)

	got := SelectRPCServers([]ml.DeviceInfo{gpu(100)}, mib(10000), []Peer{linkLocal, v4}, api.Options{})
	if got.RPCServers != "10.0.0.3:50052" {
		t.Errorf("RPCServers = %q, want only the IPv4 peer", got.RPCServers)
	}
	if !strings.Contains(buf.String(), "IPv6 link-local address") {
		t.Errorf("placement log doesn't say why fe80::1 was left out:\n%s", buf.String())
	}

	if got := SelectRPCServers([]ml.DeviceInfo{gpu(100)}, mib(10000), []Peer{linkLocal}, api.Options{}); got.RPCServers != "" {
		t.Errorf("RPCServers = %q, want empty with only a link-local peer", got.RPCServers)
	}
}

// TestSelectRPCServersIPv6Only: with every peer at a global or unique-local
// IPv6 address, none goes into --rpc while llama.cpp RPC is IPv4-only, so the
// load stays local and the placement log says why (#34). The model needs more
// than the local GPU has, so IPv4 peers here would have been used.
func TestSelectRPCServersIPv6Only(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	peers := []Peer{
		peer("2001:db8::2", 50052, RPCProtoMajor, 0, 50000),
		peer("fd12::7", 50052, RPCProtoMajor, 0, 50000),
	}
	got := SelectRPCServers([]ml.DeviceInfo{gpu(100)}, mib(10000), peers, api.Options{})
	if rpcIPv6 {
		if got.RPCServers != "[2001:db8::2]:50052,[fd12::7]:50052" && got.RPCServers != "[fd12::7]:50052,[2001:db8::2]:50052" {
			t.Errorf("RPCServers = %q, want both IPv6 peers, bracketed", got.RPCServers)
		}
		return
	}
	if got.RPCServers != "" {
		t.Errorf("RPCServers = %q, want empty with only IPv6 peers", got.RPCServers)
	}
	if !strings.Contains(buf.String(), "IPv6 address, which llama.cpp RPC can't reach yet") {
		t.Errorf("placement log doesn't say why the IPv6 peers were left out:\n%s", buf.String())
	}
}

// TestSelectRPCServersPrefersLowLoad: two peers with equal free memory but
// different self-reported load. The idle one should be used to its full
// capacity and listed first; the busy one only covers the remainder.
func TestSelectRPCServersPrefersLowLoad(t *testing.T) {
	busy := peerAt("10.0.0.2", 5000, 0.9, 0)
	idle := peerAt("10.0.0.3", 5000, 0, 0)

	got := SelectRPCServers([]ml.DeviceInfo{gpu(100)}, mib(6000), []Peer{busy, idle}, api.Options{})
	want := "10.0.0.3:50052,10.0.0.2:50052"
	if got.RPCServers != want {
		t.Fatalf("RPCServers = %q, want %q", got.RPCServers, want)
	}
}

// TestSelectRPCServersPrefersLowLatency: two peers with equal free memory
// and load, but different measured link latency. The near one should be
// used to its full capacity and listed first.
func TestSelectRPCServersPrefersLowLatency(t *testing.T) {
	near := peerAt("10.0.0.2", 5000, 0, 0)
	far := peerAt("10.0.0.3", 5000, 0, 2*time.Second)

	got := SelectRPCServers([]ml.DeviceInfo{gpu(100)}, mib(6000), []Peer{near, far}, api.Options{})
	want := "10.0.0.2:50052,10.0.0.3:50052"
	if got.RPCServers != want {
		t.Fatalf("RPCServers = %q, want %q", got.RPCServers, want)
	}
}

// TestSelectRPCServersGreedyPolicy: same busy/idle equal-memory peers as
// TestSelectRPCServersPrefersLowLoad, but forced to "greedy" policy. Both
// peers are still needed to cover the shortfall, but greedy ignores load
// entirely -- ties on free memory break by input order, not by who's idle.
func TestSelectRPCServersGreedyPolicy(t *testing.T) {
	busy := peerAt("10.0.0.2", 5000, 0.9, 0)
	idle := peerAt("10.0.0.3", 5000, 0, 0)

	got := SelectRPCServers([]ml.DeviceInfo{gpu(100)}, mib(6000), []Peer{busy, idle},
		api.Options{Runner: api.Runner{RPCPlacement: "greedy"}})
	want := "10.0.0.2:50052,10.0.0.3:50052" // input order: busy first
	if got.RPCServers != want {
		t.Fatalf("RPCServers = %q, want %q", got.RPCServers, want)
	}
}

// TestSelectRPCServersGreedyStopsEarly: three peers (6000/5000/3000 MiB, all
// above minUsefulMemory) covering a 9457 MiB shortfall. Greedy stops once
// the two biggest cover it, leaving the third completely unused; water-fill
// (the default) spreads across all three instead. Same input, both
// policies exercised explicitly so the divergence is the point of the test,
// not incidental.
func TestSelectRPCServersGreedyStopsEarly(t *testing.T) {
	gpus := []ml.DeviceInfo{gpu(1000)} // 543 MiB local available, see TestSelectRPCServers
	peers := []Peer{
		peer("10.0.0.2", 50052, RPCProtoMajor, 0, 6000),
		peer("10.0.0.3", 50052, RPCProtoMajor, 0, 5000),
		peer("10.0.0.4", 50052, RPCProtoMajor, 0, 3000),
	}

	greedy := SelectRPCServers(gpus, mib(10000), peers, api.Options{Runner: api.Runner{RPCPlacement: "greedy"}})
	wantGreedy := "10.0.0.2:50052,10.0.0.3:50052" // .4 never needed, left idle
	if greedy.RPCServers != wantGreedy {
		t.Fatalf("greedy RPCServers = %q, want %q", greedy.RPCServers, wantGreedy)
	}

	waterfill := SelectRPCServers(gpus, mib(10000), peers, api.Options{Runner: api.Runner{RPCPlacement: "waterfill"}})
	wantWaterfill := "10.0.0.2:50052,10.0.0.3:50052,10.0.0.4:50052" // all three share the load
	if waterfill.RPCServers != wantWaterfill {
		t.Fatalf("waterfill RPCServers = %q, want %q", waterfill.RPCServers, wantWaterfill)
	}
}

// TestWaterFill exercises the bisection directly: equal rate/link splits
// proportionally to cap, and a shortfall no combination can fully cover
// still saturates every device at its own cap rather than returning zero.
func TestWaterFill(t *testing.T) {
	fracs := waterFill([]float64{1, 1}, []float64{0, 0}, []float64{0.6, 0.6})
	if math.Abs(fracs[0]-0.5) > 1e-6 || math.Abs(fracs[1]-0.5) > 1e-6 {
		t.Fatalf("equal devices under cap: got %v, want [0.5 0.5]", fracs)
	}

	fracs = waterFill([]float64{1, 1}, []float64{0, 0}, []float64{0.2, 0.3})
	if math.Abs(fracs[0]-0.2) > 1e-6 || math.Abs(fracs[1]-0.3) > 1e-6 {
		t.Fatalf("unsatisfiable: got %v, want [0.2 0.3] (both maxed at their cap)", fracs)
	}
}

// TestSelectReachableRPCServers: a peer that doesn't accept connections is
// dropped and the pick is redone without it, instead of being handed to
// llama-server (which aborts the whole load on it).
func TestSelectReachableRPCServers(t *testing.T) {
	down := map[string]bool{"10.0.0.2:50052": true}
	var mu sync.Mutex
	var dialed []string
	dial := func(addr string) error {
		mu.Lock()
		defer mu.Unlock()
		dialed = append(dialed, addr)
		if down[addr] {
			return errors.New("connect: no route to host")
		}
		return nil
	}
	gpus := []ml.DeviceInfo{gpu(100)}

	t.Run("unreachable peer is replaced by a reachable one", func(t *testing.T) {
		t.Setenv("OLLAMA_CLUSTER_PLACEMENT", "greedy")
		peers := []Peer{
			peer("10.0.0.2", 50052, RPCProtoMajor, 0, 20000), // biggest, greedy's first pick
			peer("10.0.0.3", 50052, RPCProtoMajor, 0, 9000),
		}
		got := SelectReachableRPCServers(gpus, mib(4000), peers, api.Options{}, dial)
		if got.RPCServers != "10.0.0.3:50052" {
			t.Errorf("RPCServers = %q, want 10.0.0.3:50052", got.RPCServers)
		}
	})

	t.Run("no reachable peer loads locally", func(t *testing.T) {
		peers := []Peer{peer("10.0.0.2", 50052, RPCProtoMajor, 0, 20000)}
		got := SelectReachableRPCServers(gpus, mib(4000), peers, api.Options{}, dial)
		if got.RPCServers != "" {
			t.Errorf("RPCServers = %q, want none", got.RPCServers)
		}
	})

	t.Run("caller's own RPCServers are not dialed", func(t *testing.T) {
		dialed = nil
		opts := api.Options{Runner: api.Runner{RPCServers: "10.0.0.2:50052"}}
		got := SelectReachableRPCServers(gpus, mib(4000), nil, opts, dial)
		if got.RPCServers != "10.0.0.2:50052" || len(dialed) != 0 {
			t.Errorf("RPCServers = %q, dialed %v; want passed through undialed", got.RPCServers, dialed)
		}
	})
}

// TestFillMarginByContext: the margin is the flat fillMargin except for the
// local discrete CUDA card at a context up to fillMarginCtx, where it is the
// smaller fillMarginCUDA, and above fillMarginCtx it only grows, so a long
// context never keeps less back than a short one.
func TestFillMarginByContext(t *testing.T) {
	if fillMarginCUDA >= fillMargin {
		t.Fatalf("fillMarginCUDA %d is not below fillMargin %d", uint64(fillMarginCUDA), uint64(fillMargin))
	}
	if got := fillMarginFor(4096, true); got != fillMarginCUDA {
		t.Fatalf("CUDA at 4096 = %d, want %d", got, uint64(fillMarginCUDA))
	}
	for _, c := range []struct {
		n    int
		cuda bool
	}{{4096, false}, {0, true}, {0, false}} {
		if got := fillMarginFor(c.n, c.cuda); got != fillMargin {
			t.Fatalf("fillMarginFor(%d, %v) = %d, want the full %d", c.n, c.cuda, got, uint64(fillMargin))
		}
	}
	prev := uint64(0)
	for _, n := range []int{fillMarginCtx + 1, 8192, 65536, 262144} {
		for _, cuda := range []bool{false, true} {
			if m := fillMarginFor(n, cuda); m < fillMargin || m < prev {
				t.Fatalf("fillMarginFor(%d, %v) = %d: below fillMargin or the smaller context's %d", n, cuda, m, prev)
			}
		}
		prev = fillMarginFor(n, true)
	}

	// The #101 card: 17.4 GiB available after the reserve (17817 MiB, plus the
	// 457 MiB reserve localAvailable takes), CUDA, one peer. At 4096 tokens the
	// card takes 17817 - 2048 = 15769 MiB, not the 14745 of a flat 3 GiB.
	cuda := ml.DeviceInfo{FreeMemory: mib(17817 + 457)}
	cuda.Library = "CUDA"
	peers := []Peer{peerAt("10.0.0.2", 25600, 0, time.Millisecond)}
	got := SelectRPCServers([]ml.DeviceInfo{cuda}, mib(37171), peers, api.Options{Runner: api.Runner{NumCtx: 4096}})
	if got.TensorSplit != "21402,15769" {
		t.Fatalf("4096 ctx: split %q, want 21402,15769", got.TensorSplit)
	}
	// At 65536 tokens the margin is 3072 + 61440 * 64 KiB = 6912 MiB: the card
	// takes 17817 - 6912 = 10905 MiB and the peer the other 14695.
	got = SelectRPCServers([]ml.DeviceInfo{cuda}, mib(25600), peers, api.Options{Runner: api.Runner{NumCtx: 65536}})
	if got.TensorSplit != "14695,10905" {
		t.Fatalf("65536 ctx: split %q, want 14695,10905", got.TensorSplit)
	}
}

// TestSelectRPCServersFillsLocalFirst: a 20 GiB GPU (17.7 GiB free) next to a
// big fast-enough peer and a small slow one. The default (waterfill) policy
// used to list both peers and let llama.cpp split by free memory, which put
// weights on the small peer; the fill keeps the GPU full, uses the big peer
// for the rest and leaves the small one out. Numbers are MiB:
// GPU room = 18125 - 457 reserve - 3072 margin = 14596; big peer room = 22528.
func TestSelectRPCServersFillsLocalFirst(t *testing.T) {
	gpus := []ml.DeviceInfo{gpu(18125)}
	big := peerAt("10.0.0.2", 25600, 0, time.Millisecond)
	small := peerAt("10.0.0.3", 12288, 0, 0) // idle and closer, so waterfill alone ranks it first
	peers := []Peer{small, big}

	for _, policy := range []string{"waterfill", "greedy"} {
		got := SelectRPCServers(gpus, mib(25600), peers, api.Options{Runner: api.Runner{RPCPlacement: policy}})
		if got.RPCServers != "10.0.0.2:50052" || got.TensorSplit != "11004,14596" {
			t.Fatalf("%s: got rpc %q split %q, want only the big peer, split 11004,14596", policy, got.RPCServers, got.TensorSplit)
		}
	}

	// Needs both peers: the big one first, then the small one for the rest.
	got := SelectRPCServers(gpus, mib(40960), peers, api.Options{})
	if got.RPCServers != "10.0.0.2:50052,10.0.0.3:50052" || got.TensorSplit != "22528,3836,14596" {
		t.Fatalf("both peers: got rpc %q split %q", got.RPCServers, got.TensorSplit)
	}

	// Does not fit anywhere: keep llama.cpp's split (and its --fit CPU spill).
	got = SelectRPCServers(gpus, mib(80000), peers, api.Options{})
	if got.TensorSplit != "" {
		t.Fatalf("model larger than all devices: split %q, want none", got.TensorSplit)
	}

	// A split the caller chose (with the peers it chose) is never replaced.
	got = SelectRPCServers(gpus, mib(25600), peers, api.Options{Runner: api.Runner{RPCServers: "10.0.0.2:50052", TensorSplit: "1,1"}})
	if got.TensorSplit != "1,1" {
		t.Fatalf("explicit split replaced: %q", got.TensorSplit)
	}

	// Two local GPUs: their order is llama.cpp's, leave the split alone.
	got = SelectRPCServers([]ml.DeviceInfo{gpu(18125), gpu(18125)}, mib(60000), peers, api.Options{})
	if got.TensorSplit != "" {
		t.Fatalf("multi-GPU: split %q, want none", got.TensorSplit)
	}
}

// fakeRPCWorker listens on localhost and runs serve for each accepted
// connection; it returns the address to dial.
func fakeRPCWorker(t *testing.T, serve func(net.Conn)) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skipf("no localhost listener: %v", err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				defer c.Close()
				serve(c)
			}()
		}
	}()
	return ln.Addr().String()
}

// helloReply answers a HELLO the way rpc_serve_client does.
func helloReply(c net.Conn, major, minor byte) {
	req := make([]byte, 1+8+rpcConnCapsSize)
	if _, err := io.ReadFull(c, req); err != nil || req[0] != rpcCmdHello {
		return
	}
	rsp := make([]byte, 8+4+rpcConnCapsSize)
	binary.LittleEndian.PutUint64(rsp, 4+rpcConnCapsSize)
	rsp[8], rsp[9] = major, minor
	c.Write(rsp)
}

// TestDialRPC: a worker that accepts the TCP connection and then resets it
// (or hangs up, or speaks another protocol) must not pass the check, because
// llama-server aborts the whole load on it without naming the peer (#70).
func TestDialRPC(t *testing.T) {
	healthy := fakeRPCWorker(t, func(c net.Conn) { helloReply(c, RPCProtoMajor, RPCProtoMinor) })
	if err := DialRPC(healthy); err != nil {
		t.Errorf("healthy worker: %v", err)
	}

	resets := fakeRPCWorker(t, func(c net.Conn) { c.(*net.TCPConn).SetLinger(0) }) // close sends RST
	hangsUp := fakeRPCWorker(t, func(c net.Conn) {})
	oldMajor := fakeRPCWorker(t, func(c net.Conn) { helloReply(c, RPCProtoMajor-1, 0) })
	newerMinor := fakeRPCWorker(t, func(c net.Conn) { helloReply(c, RPCProtoMajor, RPCProtoMinor+1) })
	for name, addr := range map[string]string{"reset": resets, "hang up": hangsUp, "other major": oldMajor, "newer minor": newerMinor} {
		if err := DialRPC(addr); err == nil {
			t.Errorf("%s: DialRPC passed, want an error", name)
		}
	}
}

// TestPlacementLogsCandidates: one INFO line per decision that names every
// peer handed to placement, including the ones it could not use, so a peer
// that went missing from the pick can be explained afterwards (#71).
func TestPlacementLogsCandidates(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	now := time.Now()
	big := peerAt("10.0.0.2", 25600, 0, 0)
	big.LastSeen = now
	restarting := peerAt("10.0.0.3", 12288, 0, 0)
	restarting.RPCPort = 0
	old2 := peerAt("10.0.0.4", 12288, 0, 0)
	old2.ProtoMajor = RPCProtoMajor - 1

	got := SelectRPCServers([]ml.DeviceInfo{gpu(2000)}, mib(4000), []Peer{big, restarting, old2}, api.Options{})
	if got.RPCServers != "10.0.0.2:50052" {
		t.Fatalf("RPCServers = %q", got.RPCServers)
	}
	out := buf.String()
	if strings.Count(out, "cluster: placement") != 1 {
		t.Fatalf("want exactly one placement line, got:\n%s", out)
	}
	for _, want := range []string{"10.0.0.2 free=25.0 GiB rpc_port=50052", "beacon_age=0s: usable", "10.0.0.3 free=12.0 GiB rpc_port=0", "not sharing (rpc_port 0)", "speaks RPC protocol", "rpc_servers=10.0.0.2:50052"} {
		if !strings.Contains(out, want) {
			t.Errorf("log lacks %q:\n%s", want, out)
		}
	}

	buf.Reset()
	SelectRPCServers([]ml.DeviceInfo{gpu(8000)}, mib(4000), []Peer{big}, api.Options{})
	if buf.Len() != 0 {
		t.Errorf("logged although the model fits locally:\n%s", buf.String())
	}
}

// captureLog sends slog's default logger to the returned buffer until the
// test ends.
func captureLog(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })
	return &buf
}

// TestReachablePlacementLogsOneLine: when a picked peer does not answer,
// SelectReachableRPCServers picks again but logs one placement line for the
// decision. That line names the dropped peer as unreachable and the peers
// the caller skipped, each with why, largest first (#71).
func TestReachablePlacementLogsOneLine(t *testing.T) {
	t.Setenv("OLLAMA_CLUSTER_PLACEMENT", "greedy")
	now := time.Now()
	big := peerAt("10.0.0.2", 25600, 0, 0) // greedy's first pick, but its worker resets
	big.LastSeen = now
	small := peerAt("10.0.0.3", 12288, 0, 0)
	small.LastSeen = now
	quiet := peerAt("10.0.0.5", 30720, 0, 0)
	quiet.LastSeen = now.Add(-20 * time.Second)
	skipped := []Skipped{{Peer: quiet, Reason: "too old (no beacon in 15s)"}}
	reset := errors.New("rpc hello: connection reset by peer")
	dial := func(addr string) error {
		if addr == "10.0.0.2:50052" {
			return reset
		}
		return nil
	}
	gpus := []ml.DeviceInfo{gpu(2000)}

	buf := captureLog(t)
	got := SelectReachableRPCServers(gpus, mib(4000), []Peer{small, big}, api.Options{}, dial, skipped...)
	if got.RPCServers != "10.0.0.3:50052" {
		t.Fatalf("RPCServers = %q, want 10.0.0.3:50052", got.RPCServers)
	}
	out := buf.String()
	if n := strings.Count(out, "cluster: placement"); n != 1 {
		t.Fatalf("want one placement line for the decision, got %d:\n%s", n, out)
	}
	wants := []string{
		"10.0.0.5 free=30.0 GiB rpc_port=50052", "beacon_age=20", "too old (no beacon in 15s)",
		"10.0.0.2 free=25.0 GiB rpc_port=50052", "unreachable: rpc hello: connection reset by peer",
		"10.0.0.3 free=12.0 GiB rpc_port=50052", "usable",
		"rpc_servers=10.0.0.3:50052",
	}
	last := -1
	for _, want := range wants {
		i := strings.Index(out, want)
		if i < 0 {
			t.Fatalf("log lacks %q:\n%s", want, out)
		}
		if i < last {
			t.Errorf("%q out of order (want largest peer first):\n%s", want, out)
		}
		last = i
	}
	if len(skipped) != 1 {
		t.Errorf("the caller's skipped list was changed: %v", skipped)
	}

	// No peer answers: still one line, naming each peer, and nothing chosen.
	buf.Reset()
	got = SelectReachableRPCServers(gpus, mib(4000), []Peer{big}, api.Options{}, dial)
	out = buf.String()
	if got.RPCServers != "" || strings.Count(out, "cluster: placement") != 1 ||
		!strings.Contains(out, "unreachable: rpc hello") || !strings.Contains(out, `rpc_servers=""`) {
		t.Errorf("RPCServers = %q; want one line naming the unreachable peer and no rpc_servers:\n%s", got.RPCServers, out)
	}
}

// TestDescribePeersBounded: a large fleet gets maxDescribed peers described,
// largest first, and the rest counted by verdict without its details.
func TestDescribePeersBounded(t *testing.T) {
	var peers []Peer
	for i := range 20 {
		p := peerAt(fmt.Sprintf("10.0.1.%d", i), uint64(2000+i*100), 0, 0)
		switch {
		case i == 0:
			p.ProtoMajor = RPCProtoMajor - 1
		case i%2 == 1:
			p.RPCPort = 0
		}
		peers = append(peers, p)
	}
	skipped := []Skipped{
		{Peer: peerAt("10.0.2.1", 1000, 0, 0), Reason: "unreachable: connection refused"},
		{Peer: peerAt("10.0.2.2", 1000, 0, 0), Reason: "unreachable: no route to host"},
	}

	got := describePeers(peers, skipped, time.Now())
	if n := strings.Count(got, "beacon_age="); n != maxDescribed {
		t.Errorf("described %d peers, want %d:\n%s", n, maxDescribed, got)
	}
	if !strings.HasPrefix(got, "10.0.1.19 ") {
		t.Errorf("want the largest peer first:\n%s", got)
	}
	proto, _, _ := strings.Cut(peers[0].ProtoIncompatibility(), ":")
	want := "; and 14 more: 6 not sharing (rpc_port 0), 1 " + proto + ", 2 unreachable, 5 usable"
	if !strings.HasSuffix(got, want) {
		t.Errorf("summary:\n%s\nwant it to end with:\n%s", got, want)
	}

	if got := describePeers(nil, nil, time.Now()); got != "none" {
		t.Errorf("no peers: %q, want none", got)
	}
}

// TestTensorSplitNeedsExplicitRPCServers: a tensor_split sent without
// rpc_servers would be applied to whatever peers (and order) auto-selection
// returns, so it is dropped; with rpc_servers it is the caller's (#74).
func TestTensorSplitNeedsExplicitRPCServers(t *testing.T) {
	gpus := []ml.DeviceInfo{gpu(18125)}
	peers := []Peer{peerAt("10.0.0.2", 25600, 0, 0), peerAt("10.0.0.3", 12288, 0, 0)}
	dial := func(string) error { return nil }
	ask := api.Options{Runner: api.Runner{TensorSplit: "4,6"}}

	for name, got := range map[string]api.Options{
		"select":    SelectRPCServers(gpus, mib(25600), peers, ask),
		"reachable": SelectReachableRPCServers(gpus, mib(25600), peers, ask, dial),
	} {
		if got.TensorSplit == "4,6" {
			t.Errorf("%s: the caller's tensor_split was applied to auto-selected peers", name)
		}
		// The computed fill (peers first, then the GPU) takes its place.
		if got.RPCServers != "10.0.0.2:50052" || got.TensorSplit != "11004,14596" {
			t.Errorf("%s: rpc %q split %q, want the fill 11004,14596 on the big peer", name, got.RPCServers, got.TensorSplit)
		}
	}

	// Nothing selected and nothing explicit: the split is not applied either.
	if got := SelectRPCServers(gpus, mib(1000), peers, ask); got.TensorSplit != "" {
		t.Errorf("local-only: split %q, want none", got.TensorSplit)
	}

	explicit := api.Options{Runner: api.Runner{RPCServers: "10.0.0.3:50052,10.0.0.2:50052", TensorSplit: "4,6,10"}}
	if got := SelectReachableRPCServers(gpus, mib(25600), peers, explicit, dial); got.TensorSplit != "4,6,10" || got.RPCServers != explicit.RPCServers {
		t.Errorf("explicit rpc_servers: got %q / %q, want the request's own", got.RPCServers, got.TensorSplit)
	}
}

// TestSelectRPCServersPeersCannotCoverShortfall is #100: predicted 36.3 GiB,
// local 17.4 GiB, one peer advertising 8 GiB. It used to be nominated with no
// split, and llama.cpp then put 23 GiB on it. Now it is left out (and the log
// says so); a second peer that brings the total to the shortfall brings it back.
func TestSelectRPCServersPeersCannotCoverShortfall(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	gpus := []ml.DeviceInfo{gpu(18125)} // 17.4 GiB after the reserve
	small := peerAt("10.0.0.2", 8192, 0, 0)

	for _, policy := range []string{"waterfill", "greedy"} {
		got := SelectRPCServers(gpus, mib(37171), []Peer{small}, api.Options{Runner: api.Runner{RPCPlacement: policy}})
		if got.RPCServers != "" || got.TensorSplit != "" {
			t.Errorf("%s: got rpc %q split %q, want local load", policy, got.RPCServers, got.TensorSplit)
		}
	}
	if !strings.Contains(buf.String(), "peers cannot cover the shortfall") {
		t.Errorf("no warning in log:\n%s", buf.String())
	}

	// 8 + 12 GiB covers the 18.9 GiB shortfall.
	got := SelectRPCServers(gpus, mib(37171), []Peer{small, peerAt("10.0.0.3", 12288, 0, 0)}, api.Options{})
	if got.RPCServers == "" {
		t.Errorf("peers that cover the shortfall were not used")
	}
}
