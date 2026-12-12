package cluster

import (
	"context"
	"io"
	"log/slog"
	"net"
	"slices"
	"strconv"
	"sync"
	"time"
)

// A relay lets a head reach peer P through another peer R when R has a much
// better link to P than the head has (a Thunderbolt cable between two Macs,
// say, while the head only reaches P over Wi-Fi). R, started with
// OLLAMA_CLUSTER_RELAY=1, opens one extra TCP port per such peer and, for each
// connection that arrives there, dials P's ggml-rpc-server and copies bytes
// both ways. R advertises the ports in its beacon (announcement.Relays); the
// head treats each as one more candidate route to P and takes it only when
// clearly better than its own (relayPeer).
//
// There is no authentication or encryption, same as RPC itself: anyone who can
// reach a relay port can talk to P's RPC server. The relay port is bound like
// the RPC worker's, on every IPv4 interface. R is a single point of failure for
// the peers behind it, and relays are never chained: R forwards only to peers
// it reaches directly.

// relayMinMbps is how fast R's own measured link to a peer must be before R
// opens a relay for it. Tunable guess, not measured across link types.
const relayMinMbps = 1000

// relayMargin is how much better, in latency or bandwidth, a relay must be
// than the direct address before the head takes it (and how much better the
// direct address must be to take it back), so a close call doesn't flap.
const relayMargin = 2

// relayDialTimeout bounds R's dial to the target, made only once a client has
// connected: the RPC worker serves one client at a time and has no receive
// timeout, so an idle upstream connection would block it for everyone else.
const relayDialTimeout = 3 * time.Second

// serveRelay accepts on ln until it is closed and forwards each connection to
// the address target returns (empty: peer gone, drop the connection).
func serveRelay(ln net.Listener, target func() string) {
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		go relayConn(c, target())
	}
}

// relayConn dials upstream and copies both ways until either side ends, then
// closes both.
func relayConn(c net.Conn, upstream string) {
	defer c.Close()
	if upstream == "" {
		return
	}
	up, err := net.DialTimeout("tcp", upstream, relayDialTimeout)
	if err != nil {
		slog.Debug("cluster: relay dial failed", "upstream", upstream, "error", err)
		return
	}
	defer up.Close()
	for _, conn := range []net.Conn{c, up} {
		if tc, ok := conn.(*net.TCPConn); ok {
			tc.SetNoDelay(true)
			tc.SetKeepAlive(true)
			tc.SetKeepAlivePeriod(15 * time.Second)
		}
	}

	done := make(chan struct{}, 2)
	pipe := func(dst, src net.Conn) {
		io.Copy(dst, src)
		done <- struct{}{}
	}
	go pipe(up, c)
	go pipe(c, up)
	<-done // either direction ending ends the connection
	c.Close()
	up.Close()
	<-done
}

// relayLoop keeps a relay port open for every live peer worth relaying to,
// until ctx is canceled.
func relayLoop(ctx context.Context, t *Table) {
	ticker := time.NewTicker(probeInterval)
	defer ticker.Stop()
	defer t.closeRelays()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			t.openRelays()
		}
	}
}

// openRelays opens a relay port for each live, directly reached, sharing peer
// whose measured bandwidth is at least relayMinMbps, and closes the ports of
// peers that are gone. A port stays open while its peer is live even if a
// later bandwidth reading dips (a reading taken during a load is low), so the
// advertised port doesn't change under a head that is using it.
func (t *Table) openRelays() {
	live := map[string]Peer{}
	for _, p := range t.Peers() {
		live[p.ID] = p
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.relayLn == nil {
		t.relayLn = map[string]net.Listener{}
	}
	for id, ln := range t.relayLn {
		if _, ok := live[id]; !ok {
			ln.Close()
			delete(t.relayLn, id)
		}
	}
	for id, p := range live {
		if t.relayLn[id] != nil || p.RPCPort == 0 || p.Route.Via != "" || p.BandwidthMbps < relayMinMbps || rpcHostProblem(p.Addr) != "" {
			continue
		}
		// Same bind as the RPC worker (llm.StartRPCWorker): every IPv4 interface.
		ln, err := net.Listen("tcp4", ":0")
		if err != nil {
			slog.Warn("cluster: relay could not open a port", "peer", id, "error", err)
			continue
		}
		t.relayLn[id] = ln
		slog.Info("cluster: relaying to peer", "peer", id, "port", ln.Addr().(*net.TCPAddr).Port)
		go serveRelay(ln, func() string { return t.directRPCAddr(id) })
	}
}

func (t *Table) closeRelays() {
	t.mu.Lock()
	defer t.mu.Unlock()
	for id, ln := range t.relayLn {
		ln.Close()
		delete(t.relayLn, id)
	}
}

// directRPCAddr is peer id's RPC address on its direct Addr, never through a
// relay of its own (no chaining), or "" if the peer is unknown or not sharing.
func (t *Table) directRPCAddr(id string) string {
	t.mu.Lock()
	defer t.mu.Unlock()
	p, ok := t.peers[id]
	if !ok || p.RPCPort == 0 {
		return ""
	}
	return net.JoinHostPort(p.Addr, strconv.Itoa(p.RPCPort))
}

// relayAds is what goes in our beacon: our open relay ports, for peers we
// reach directly right now (one we reach through a relay is never offered).
func (t *Table) relayAds() []Relay {
	t.mu.Lock()
	defer t.mu.Unlock()
	var ads []Relay
	for id, ln := range t.relayLn {
		p, ok := t.peers[id]
		if !ok || p.Route.Via != "" || id == t.self.ID {
			continue
		}
		ads = append(ads, Relay{
			Peer:          id,
			Port:          ln.Addr().(*net.TCPAddr).Port,
			LatencyMs:     float64(p.Latency.Microseconds()) / 1000,
			BandwidthMbps: p.BandwidthMbps,
		})
	}
	slices.SortFunc(ads, func(a, b Relay) int { return a.Port - b.Port })
	return ads
}

// link is a route's measured quality; a zero field means not measured.
type link struct {
	latency time.Duration
	mbps    float64
}

// clearlyBetter reports whether a beats b by relayMargin in latency or
// bandwidth without being relayMargin worse in the other. A b with no latency
// is unreachable, so any measured a is better.
func clearlyBetter(a, b link) bool {
	switch {
	case a.latency == 0:
		return false
	case b.latency == 0:
		return true
	}
	bothBW := a.mbps > 0 && b.mbps > 0
	better := a.latency*relayMargin <= b.latency || bothBW && a.mbps >= relayMargin*b.mbps
	worse := a.latency >= relayMargin*b.latency && a.latency > b.latency || bothBW && a.mbps*relayMargin <= b.mbps
	return better && !worse
}

// relayPeer decides whether p is better reached through another peer's relay
// than directly (Peer.Addr, as probePeer left it), and records the result in
// p.Route. Candidates are the relays other directly reached peers advertise
// for p; each is timed with an RPC HELLO through it, since a connect only
// measures the first hop. Bandwidth is the smaller of our probe to the relay
// peer and the figure it advertises. A route already in use stays unless the
// direct address is clearly better than it, or it stops answering for
// linkFailLimit probes in a row.
func relayPeer(t *Table, p Peer) {
	direct := link{p.Latency, p.BandwidthMbps}
	cur := p.Route
	var best Route
	var bestLink link // best's figures, for comparing relays with each other
	for _, r := range t.Peers() {
		if r.ID == p.ID || r.Route.Via != "" || r.Addr == "" || rpcHostProblem(r.Addr) != "" {
			continue // never relay through the target itself or through a relayed peer
		}
		for _, ad := range r.Relays {
			key := p.ID + "|via|" + r.ID
			if ad.Peer != p.ID || ad.Port < 1 || ad.Port > 65535 || !t.shouldProbe(key) {
				continue
			}
			addr := net.JoinHostPort(r.Addr, strconv.Itoa(ad.Port))
			d, err := rpcHello(addr)
			if err != nil {
				slog.Debug("cluster: relay probe failed", "id", p.ID, "via", r.ID, "addr", addr, "error", err)
				t.recordProbeFailure(key)
				continue
			}
			t.recordProbeSuccess(key)
			l := link{latency: d}
			if r.BandwidthMbps > 0 && ad.BandwidthMbps > 0 {
				l.mbps = min(r.BandwidthMbps, ad.BandwidthMbps)
			}
			// The relay already in use wins ties, so two similar relays don't
			// trade places on map order.
			if best.Via == "" || clearlyBetter(l, bestLink) || r.ID == cur.Via && !clearlyBetter(bestLink, l) {
				best, bestLink = Route{Via: r.ID, Addr: addr, Latency: d, BandwidthMbps: l.mbps}, l
			}
		}
	}

	t.setRoute(p.ID, pickRoute(cur, best, direct, t.probeFailures(p.ID+"|via|"+cur.Via)))
}

// pickRoute is the route to store given the one in use (cur), the best relay
// that answered this round (best, zero if none did) and the direct link.
// Taking a relay needs it clearly better than direct, and giving one up needs
// direct clearly better than it, so a close call stays where it is.
// curFailures is how many probes in a row the relay in use has missed.
func pickRoute(cur, best Route, direct link, curFailures int) Route {
	bestLink := link{best.Latency, best.BandwidthMbps}
	switch {
	case best.Via == "" && cur.Via != "" && curFailures < linkFailLimit:
		// The relay in use didn't answer (it may be carrying a load; the
		// worker serves one client at a time): keep it for now.
		return cur
	case best.Via == "":
		return Route{}
	case cur.Via != "" && !clearlyBetter(direct, bestLink), cur.Via == "" && clearlyBetter(bestLink, direct):
		return best
	}
	return Route{}
}

// setRoute records how we reach peer id; a no-op if it expired meanwhile.
func (t *Table) setRoute(id string, r Route) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if p, ok := t.peers[id]; ok {
		p.Route = r
		t.peers[id] = p
	}
}

// relayOnce runs relayPeer for every sharing peer concurrently.
func relayOnce(t *Table) {
	var wg sync.WaitGroup
	for _, p := range t.Peers() {
		if p.RPCPort == 0 {
			continue
		}
		wg.Add(1)
		go func(p Peer) {
			defer wg.Done()
			relayPeer(t, p)
		}(p)
	}
	wg.Wait()
}
