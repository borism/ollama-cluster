package envconfig

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestClusterSettingsPrecedence: an OLLAMA_CLUSTER* variable beats
// server.json, which beats the default.
func TestClusterSettingsPrecedence(t *testing.T) {
	setTestHome(t, t.TempDir())
	for _, k := range []string{"OLLAMA_CLUSTER", "OLLAMA_CLUSTER_SHARE", "OLLAMA_CLUSTER_SEEDS", "OLLAMA_CLUSTER_SHARE_DEVICES", "OLLAMA_CLUSTER_PLACEMENT", "OLLAMA_CLUSTER_CACHE_GB", "OLLAMA_CLUSTER_RELAY"} {
		t.Setenv(k, "")
	}

	if _, set := ClusterCacheGB(); Cluster() || !ClusterShare(true) || set || ClusterSources()["enabled"] != "default" || ClusterSources()["cache_gb"] != "default" {
		t.Fatalf("defaults: cluster=%v share=%v cache set=%v source=%q", Cluster(), ClusterShare(true), set, ClusterSources()["enabled"])
	}

	if err := UpdateServerConfig(map[string]any{
		"cluster":               true,
		"cluster_share":         false,
		"cluster_seeds":         "192.0.2.10:11435",
		"cluster_share_devices": " CUDA1, Vulkan0 ,",
		"cluster_placement":     "greedy",
		"cluster_cache_gb":      8,
	}); err != nil {
		t.Fatal(err)
	}
	if gb, set := ClusterCacheGB(); !Cluster() || ClusterShare(true) || ClusterPlacement() != "greedy" || gb != 8 || !set ||
		len(ClusterSeeds()) != 1 || ClusterSources()["share"] != "config" {
		t.Errorf("from server.json: cluster=%v share=%v placement=%q cache=%d,%v seeds=%v sources=%v",
			Cluster(), ClusterShare(true), ClusterPlacement(), gb, set, ClusterSeeds(), ClusterSources())
	}

	if d := ClusterShareDevices(); len(d) != 2 || d[0] != "CUDA1" || d[1] != "Vulkan0" || ClusterSources()["share_devices"] != "config" {
		t.Errorf("share devices from server.json: %q sources=%v", d, ClusterSources())
	}
	t.Setenv("OLLAMA_CLUSTER_SHARE_DEVICES", "CUDA0")
	if d := ClusterShareDevices(); len(d) != 1 || d[0] != "CUDA0" || ClusterSources()["share_devices"] != "env" {
		t.Errorf("share devices env should win: %q", d)
	}

	t.Setenv("OLLAMA_CLUSTER", "0")
	t.Setenv("OLLAMA_CLUSTER_CACHE_GB", "64")
	if gb, set := ClusterCacheGB(); Cluster() || gb != 64 || !set || ClusterSources()["enabled"] != "env" {
		t.Errorf("env should win: cluster=%v cache=%d,%v source=%q", Cluster(), gb, set, ClusterSources()["enabled"])
	}

	// An explicit 0 (cache off) is a set value, not "unset".
	t.Setenv("OLLAMA_CLUSTER_CACHE_GB", "0")
	if gb, set := ClusterCacheGB(); gb != 0 || !set {
		t.Errorf("OLLAMA_CLUSTER_CACHE_GB=0: cache=%d,%v, want 0,true", gb, set)
	}

	// Removing the key from server.json goes back to unset.
	t.Setenv("OLLAMA_CLUSTER_CACHE_GB", "")
	if err := UpdateServerConfig(map[string]any{"cluster_cache_gb": nil}); err != nil {
		t.Fatal(err)
	}
	if _, set := ClusterCacheGB(); set || ClusterSources()["cache_gb"] != "default" {
		t.Errorf("after removing cluster_cache_gb: set=%v source=%q", set, ClusterSources()["cache_gb"])
	}
}

// TestUpdateServerConfigKeepsOtherKeys: writing cluster keys must not drop
// what the desktop app keeps in the same file (disable_ollama_cloud), and a
// nil value removes a key.
func TestUpdateServerConfigKeepsOtherKeys(t *testing.T) {
	home := t.TempDir()
	setTestHome(t, home)
	path := filepath.Join(home, ".ollama", "server.json")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"disable_ollama_cloud": true, "cluster_seeds": "192.0.2.10:11435"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := UpdateServerConfig(map[string]any{"cluster": true, "cluster_seeds": nil}); err != nil {
		t.Fatal(err)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if got["disable_ollama_cloud"] != true || got["cluster"] != true {
		t.Errorf("server.json = %s, want disable_ollama_cloud and cluster both true", data)
	}
	if _, ok := got["cluster_seeds"]; ok {
		t.Errorf("server.json = %s, want cluster_seeds removed", data)
	}
	if !NoCloud() {
		t.Error("NoCloud() = false after a cluster update, want the cloud setting kept")
	}
}

// TestClusterMinSpill: off (0) unless set to a fraction from 0 to 1; anything
// else falls back to 0, so a typo never stops the cluster from spilling.
func TestClusterMinSpill(t *testing.T) {
	for value, want := range map[string]float64{
		"":       0,
		"0":      0,
		"0.05":   0.05,
		" 0.1 ":  0.1,
		"'0.07'": 0.07,
		"1":      1,
		"5%":     0,
		"-0.1":   0,
		"1.5":    0,
		"NaN":    0,
		"Inf":    0,
		"abc":    0,
	} {
		t.Setenv("OLLAMA_CLUSTER_MIN_SPILL", value)
		if got := ClusterMinSpill(); got != want {
			t.Errorf("OLLAMA_CLUSTER_MIN_SPILL=%q: got %v, want %v", value, got, want)
		}
	}
}

// The relay switch follows the same order as the other cluster settings:
// OLLAMA_CLUSTER_RELAY, then server.json's cluster_relay, then off.
func TestClusterRelay(t *testing.T) {
	setTestHome(t, t.TempDir())
	t.Setenv("OLLAMA_CLUSTER_RELAY", "")
	if ClusterRelay() || ClusterSources()["relay"] != "default" {
		t.Errorf("default: relay=%v source=%q, want off, default", ClusterRelay(), ClusterSources()["relay"])
	}
	if err := UpdateServerConfig(map[string]any{"cluster_relay": true}); err != nil {
		t.Fatal(err)
	}
	if !ClusterRelay() || ClusterSources()["relay"] != "config" {
		t.Errorf("server.json on: relay=%v source=%q, want on, config", ClusterRelay(), ClusterSources()["relay"])
	}
	t.Setenv("OLLAMA_CLUSTER_RELAY", "0")
	if ClusterRelay() || ClusterSources()["relay"] != "env" {
		t.Errorf("env off over server.json on: relay=%v source=%q, want off, env", ClusterRelay(), ClusterSources()["relay"])
	}
	t.Setenv("OLLAMA_CLUSTER_RELAY", "1")
	if !ClusterRelay() {
		t.Error("OLLAMA_CLUSTER_RELAY=1 did not turn the relay on")
	}
}
