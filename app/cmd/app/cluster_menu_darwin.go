package main

// #include <stdbool.h>
import "C"

import (
	"strings"

	"github.com/borism/ollama-cluster/api"
	"github.com/borism/ollama-cluster/app/server"
)

// Exported to cluster_menu_darwin.m, which draws the cluster-mode items in
// the menu-bar menu. See cluster_settings.go for where the settings live.

// ClusterMenuState fills in the settings the menu shows and whether each is
// locked by an OLLAMA_CLUSTER* environment variable on the server (the
// menu can't change those). These are the last settings the server gave
// (it never waits on the server); returns false until it has given any.
//
//export ClusterMenuState
func ClusterMenuState(enabled, share, greedy, relay, enabledLocked, shareLocked, placementLocked, relayLocked *C.bool) C.bool {
	cfg, ok := clusterMenuState()
	*enabled = C.bool(cfg.Enabled)
	*share = C.bool(cfg.Share)
	*greedy = C.bool(cfg.Placement == "greedy")
	*relay = C.bool(cfg.Relay)
	*enabledLocked = C.bool(cfg.Sources["enabled"] == "env")
	*shareLocked = C.bool(cfg.Sources["share"] == "env" || cfg.Sources["share_devices"] == "env")
	*placementLocked = C.bool(cfg.Sources["placement"] == "env")
	*relayLocked = C.bool(cfg.Sources["relay"] == "env")
	return C.bool(ok)
}

// RefreshClusterMenu fetches the settings from the server; it can be slow,
// so the menu calls it off the main thread and then redraws.
//
//export RefreshClusterMenu
func RefreshClusterMenu() {
	refreshClusterMenu()
}

//export SetClusterModeEnabled
func SetClusterModeEnabled(enabled C.bool) {
	b := bool(enabled)
	updateClusterConfig(api.ClusterConfigRequest{Enabled: &b}, func(c *api.ClusterConfig) { c.Enabled = b })
}

// ToggleClusterShare flips the share switch for the GPU called name ("" for
// the CPU-only switch), saving share and share_devices together.
//
//export ToggleClusterShare
func ToggleClusterShare(name *C.char) {
	clusterMenu.Lock()
	share, devices := server.ClusterShareToggle(clusterMenu.Cfg, C.GoString(name))
	clusterMenu.Unlock()
	updateClusterConfig(api.ClusterConfigRequest{Share: &share, ShareDevices: &devices}, func(c *api.ClusterConfig) {
		c.Share, c.ShareDevices = share, devices
	})
}

//export SetClusterPlacementGreedy
func SetClusterPlacementGreedy(greedy C.bool) {
	p := "waterfill"
	if greedy {
		p = "greedy"
	}
	updateClusterConfig(api.ClusterConfigRequest{Placement: &p}, func(c *api.ClusterConfig) { c.Placement = p })
}

//export SetClusterRelay
func SetClusterRelay(on C.bool) {
	b := bool(on)
	updateClusterConfig(api.ClusterConfigRequest{Relay: &b}, func(c *api.ClusterConfig) { c.Relay = b })
}

// ClusterShareItems returns the share switches as lines of "name\ttitle\ton"
// (see server.ClusterShareItems), as a C string the caller frees.
//
//export ClusterShareItems
func ClusterShareItems() *C.char {
	clusterMenu.Lock() // the settings ClusterMenuState just returned
	cfg := clusterMenu.Cfg
	clusterMenu.Unlock()
	var sb strings.Builder
	for _, it := range server.ClusterShareItems(cfg) {
		on := "0"
		if it.On {
			on = "1"
		}
		sb.WriteString(it.Name + "\t" + it.Title + "\t" + on + "\n")
	}
	return C.CString(sb.String())
}
