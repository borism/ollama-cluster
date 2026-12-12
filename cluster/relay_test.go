package cluster

import (
	"encoding/json"
	"io"
	"net"
	"strconv"
	"sync/atomic"
	"testing"
	"time"
)

// startRelay runs serveRelay on a loopback port in front of upstream and
// returns the relay's address.
func startRelay(t *testing.T, upstream string) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skipf("no localhost listener: %v", err)
	}
	t.Cleanup(func() { ln.Close() })
	go serveRelay(ln, func() string { return upstream })
	return ln.Addr().String()
}

// TestRelayCopiesBothWaysAndClosesOnEOF: bytes go both ways, upstream is
// dialed only once a client connects, and either side ending ends the other.
func TestRelayCopiesBothWaysAndClosesOnEOF(t *testing.T) {
	var accepted atomic.Int32
	upstreamDone := make(chan struct{}, 2)
	release := make(chan struct{})
	upstream := fakeRPCWorker(t, func(c net.Conn) {
		accepted.Add(1)
		buf := make([]byte, 4)
		if _, err := io.ReadFull(c, buf); err != nil {
			return
		}
		c.Write([]byte("re:" + string(buf)))
		select {
		case <-release: // the upstream hangs up first
			return
		default:
		}
		io.Copy(io.Discard, c) // else wait for the relay to close us
		upstreamDone <- struct{}{}
	})
	relay := startRelay(t, upstream)

	time.Sleep(100 * time.Millisecond)
	if n := accepted.Load(); n != 0 {
		t.Fatalf("upstream accepted %d connections before any client connected", n)
	}

	// Client closes: the upstream sees EOF.
	c, err := net.Dial("tcp", relay)
	if err != nil {
		t.Fatal(err)
	}
	c.SetDeadline(time.Now().Add(3 * time.Second))
	c.Write([]byte("ping"))
	got := make([]byte, 7)
	if _, err := io.ReadFull(c, got); err != nil || string(got) != "re:ping" {
		t.Fatalf("reply = %q, %v; want re:ping", got, err)
	}
	if n := accepted.Load(); n != 1 {
		t.Fatalf("upstream accepted %d connections, want 1", n)
	}
	c.Close()
	select {
	case <-upstreamDone:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream was not closed after the client hung up")
	}

	// Upstream closes: the client sees EOF.
	close(release)
	c, err = net.Dial("tcp", relay)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.SetDeadline(time.Now().Add(3 * time.Second))
	c.Write([]byte("ping"))
	if _, err := io.ReadAll(c); err != nil {
		t.Fatalf("client not closed cleanly after the upstream hung up: %v", err)
	}
}

// TestRelayPassesHello: the HELLO exchange the head uses to time a relay
// works through it, and a relay whose upstream is down closes the client.
func TestRelayPassesHello(t *testing.T) {
	upstream := fakeRPCWorker(t, func(c net.Conn) { helloReply(c, RPCProtoMajor, RPCProtoMinor) })
	relay := startRelay(t, upstream)
	if d, err := rpcHello(relay); err != nil || d <= 0 {
		t.Fatalf("rpcHello through the relay = %v, %v", d, err)
	}

	dead, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skip(err)
	}
	deadAddr := dead.Addr().String()
	dead.Close()
	if err := DialRPC(startRelay(t, deadAddr)); err == nil {
		t.Fatal("DialRPC through a relay with no upstream succeeded")
	}
}

// TestPickRoute: a close call stays where it is (hysteresis), in both directions.
func TestPickRoute(t *testing.T) {
	ms := time.Millisecond
	relay := Route{Via: "r", Latency: 10 * ms, BandwidthMbps: 1000}
	other := Route{Via: "s", Latency: 10 * ms, BandwidthMbps: 1000}
	cases := []struct {
		name        string
		cur, best   Route
		direct      link
		curFailures int
		want        Route
	}{
		{"direct much worse: take the relay", Route{}, relay, link{100 * ms, 100}, 0, relay},
		{"direct a bit worse: stay direct", Route{}, relay, link{15 * ms, 800}, 0, Route{}},
		{"direct a bit better: stay on the relay", relay, relay, link{7 * ms, 1000}, 0, relay},
		{"direct clearly better: leave the relay", relay, relay, link{4 * ms, 1000}, 0, Route{}},
		{"no relay answered, first miss: keep", relay, Route{}, link{100 * ms, 100}, 1, relay},
		{"no relay answered, too many misses: drop", relay, Route{}, link{100 * ms, 100}, linkFailLimit, Route{}},
		{"switching relays follows the best", relay, other, link{100 * ms, 100}, 0, other},
	}
	for _, c := range cases {
		if got := pickRoute(c.cur, c.best, c.direct, c.curFailures); got != c.want {
			t.Errorf("%s: pickRoute = %+v, want %+v", c.name, got, c.want)
		}
	}
}

func TestClearlyBetter(t *testing.T) {
	ms := time.Millisecond
	cases := []struct {
		name string
		a, b link
		want bool
	}{
		{"half the latency", link{40 * ms, 0}, link{100 * ms, 0}, true},
		{"not quite twice as fast", link{60 * ms, 0}, link{100 * ms, 0}, false},
		{"twice the bandwidth", link{ms, 2000}, link{ms, 1000}, true},
		{"1.5x the bandwidth", link{ms, 1500}, link{ms, 1000}, false},
		{"twice the bandwidth but twice the latency", link{2 * ms, 2000}, link{ms, 1000}, false},
		{"half the latency but half the bandwidth", link{ms, 500}, link{2 * ms, 1000}, false},
		{"unmeasured bandwidth is no evidence", link{ms, 0}, link{ms, 1000}, false},
		{"direct unreachable", link{ms, 0}, link{}, true},
		{"relay unmeasured", link{}, link{ms, 0}, false},
	}
	for _, c := range cases {
		if got := clearlyBetter(c.a, c.b); got != c.want {
			t.Errorf("%s: clearlyBetter(%+v, %+v) = %v, want %v", c.name, c.a, c.b, got, c.want)
		}
	}
}

// relayTestTable is a head's view of a target peer "p" (direct address
// documentation-range, so never dialed here) and a relay peer "r" on
// loopback offering a relay to p, backed by a fake worker.
func relayTestTable(t *testing.T, direct link, relayBW float64) *Table {
	t.Helper()
	upstream := fakeRPCWorker(t, func(c net.Conn) { helloReply(c, RPCProtoMajor, RPCProtoMinor) })
	relay := startRelay(t, upstream)
	_, port, _ := net.SplitHostPort(relay)
	n, _ := strconv.Atoi(port)
	return NewStaticTable(
		Peer{ID: "p", Addr: "192.0.2.9", RPCPort: 50052, Latency: direct.latency, BandwidthMbps: direct.mbps},
		Peer{
			ID: "r", Addr: "127.0.0.1", RPCPort: 50052, BandwidthMbps: 5000,
			Relays: []Relay{{Peer: "p", Port: n, BandwidthMbps: relayBW}},
		},
	)
}

func routeOf(t *Table, id string) Route {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.peers[id].Route
}

// TestRelayPeerUsedOnlyPastMargin: a relay replaces the direct address only
// when clearly better, is kept through a close call, and is never taken
// through a peer that is itself reached by relay or for the relay's own ID.
func TestRelayPeerUsedOnlyPastMargin(t *testing.T) {
	slow := link{100 * time.Millisecond, 100}
	tbl := relayTestTable(t, slow, 4000)
	p := tbl.peers["p"]
	relayPeer(tbl, p)
	r := routeOf(tbl, "p")
	if r.Via != "r" || r.BandwidthMbps != 4000 || tbl.peers["p"].RPCAddr() != r.Addr {
		t.Fatalf("slow direct link: route = %+v, want via r at 4000 Mbps (min of 5000 and 4000)", r)
	}

	// A direct address nearly as good keeps the peer direct.
	fast := link{time.Microsecond, 5000}
	tbl = relayTestTable(t, fast, 4000)
	relayPeer(tbl, tbl.peers["p"])
	if r := routeOf(tbl, "p"); r.Via != "" {
		t.Fatalf("fast direct link: route = %+v, want direct", r)
	}

	// No chaining: a relay peer that is itself reached by relay is not used.
	tbl = relayTestTable(t, slow, 4000)
	tbl.setRoute("r", Route{Via: "other"})
	relayPeer(tbl, tbl.peers["p"])
	if r := routeOf(tbl, "p"); r.Via != "" {
		t.Fatalf("chained relay used: %+v", r)
	}

	// A relay that stops answering is kept for linkFailLimit probes, then dropped.
	tbl = relayTestTable(t, slow, 4000)
	cur := Route{Via: "r", Addr: "192.0.2.5:40000", Latency: time.Millisecond, BandwidthMbps: 4000}
	tbl.setRoute("p", cur)
	r2 := tbl.peers["r"]
	r2.Relays = []Relay{{Peer: "p", Port: 1}} // nothing listens on port 1
	tbl.peers["r"] = r2
	for i := range linkFailLimit {
		relayPeer(tbl, tbl.peers["p"])
		if got := routeOf(tbl, "p").Via; (got == "r") != (i < linkFailLimit-1) {
			t.Fatalf("after %d failed probes route via %q", i+1, got)
		}
		tbl.mu.Lock()
		tbl.backoff["p|via|r"] = probeBackoff{failures: i + 1} // retry now, keep the count
		tbl.mu.Unlock()
	}
}

// TestOpenRelaysAndAds: a relay port opens only for a sharing, directly
// reached peer on a fast link, is advertised, forwards to that peer's RPC
// port, and is withdrawn from the beacon once the peer is reached by relay.
func TestOpenRelaysAndAds(t *testing.T) {
	upstream := fakeRPCWorker(t, func(c net.Conn) { helloReply(c, RPCProtoMajor, RPCProtoMinor) })
	host, port, _ := net.SplitHostPort(upstream)
	n, _ := strconv.Atoi(port)
	tbl := NewStaticTable(
		Peer{ID: "fast", Addr: host, RPCPort: n, BandwidthMbps: 2500, Latency: time.Millisecond},
		Peer{ID: "slow", Addr: host, RPCPort: n, BandwidthMbps: 100},
		Peer{ID: "idle", Addr: host, RPCPort: 0, BandwidthMbps: 2500},
	)
	t.Cleanup(tbl.closeRelays)
	tbl.openRelays()
	ads := tbl.relayAds()
	if len(ads) != 1 || ads[0].Peer != "fast" || ads[0].BandwidthMbps != 2500 || ads[0].LatencyMs != 1 {
		t.Fatalf("ads = %+v, want one relay for fast", ads)
	}
	if _, err := rpcHello(net.JoinHostPort("127.0.0.1", strconv.Itoa(ads[0].Port))); err != nil {
		t.Fatalf("HELLO through the advertised relay: %v", err)
	}
	tbl.setRoute("fast", Route{Via: "other"})
	if ads := tbl.relayAds(); len(ads) != 0 {
		t.Fatalf("a peer reached by relay is still offered: %+v", ads)
	}
}

// TestAnnouncementRelaysCompatible: a beacon with relays decodes on a node
// that predates the field, a beacon without it decodes on a new node, and a
// beacon with no relays is byte-for-byte what it was.
func TestAnnouncementRelaysCompatible(t *testing.T) {
	type oldAnnouncement struct {
		ID      string `json:"id"`
		RPCPort int    `json:"rpc_port"`
		Load    float64
	}
	withRelays, _ := json.Marshal(announcement{ID: "a", RPCPort: 50052, Relays: []Relay{{Peer: "b", Port: 40000, LatencyMs: 0.4, BandwidthMbps: 9000}}})
	var old oldAnnouncement
	if err := json.Unmarshal(withRelays, &old); err != nil || old.ID != "a" || old.RPCPort != 50052 {
		t.Fatalf("old node decode = %+v, %v", old, err)
	}

	var got announcement
	if err := json.Unmarshal(withRelays, &got); err != nil || len(got.Relays) != 1 || got.Relays[0] != (Relay{"b", 40000, 0.4, 9000}) {
		t.Fatalf("new node decode = %+v, %v", got, err)
	}

	oldWire := []byte(`{"id":"a","rpc_port":50052,"devices":null,"proto_major":1,"proto_minor":0,"load":0}`)
	got = announcement{}
	if err := json.Unmarshal(oldWire, &got); err != nil || got.Relays != nil || got.ID != "a" {
		t.Fatalf("beacon without relays = %+v, %v", got, err)
	}

	plain, _ := json.Marshal(announcement{ID: "a"})
	if string(plain) != `{"id":"a","rpc_port":0,"devices":null,"proto_major":0,"proto_minor":0,"load":0}` {
		t.Fatalf("a beacon with no relays changed on the wire: %s", plain)
	}
}

// TestObservePreservesRoute: a routine beacon must not drop the relay route
// the probe loop chose, any more than it drops the probed address.
func TestObservePreservesRoute(t *testing.T) {
	tbl := &Table{peers: map[string]Peer{}}
	tbl.observe(Peer{ID: "p", Addr: "192.0.2.9"})
	tbl.setRoute("p", Route{Via: "r", Addr: "192.0.2.5:40000"})
	tbl.observe(Peer{ID: "p", Addr: "192.0.2.9"})
	if got := tbl.peers["p"].Route.Via; got != "r" {
		t.Fatalf("route after a new beacon = %q, want r", got)
	}
}
