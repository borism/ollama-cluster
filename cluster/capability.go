package cluster

import (
	"fmt"
	"log/slog"
	"slices"
	"strings"

	"github.com/borism/ollama-cluster/ml"
)

// weightsTableTag is the llama.cpp tag unsupportedWeights was read from.
// TestUnsupportedWeightsMatchesPin fails when LLAMA_CPP_VERSION moves, so a
// sync re-reads the functions each entry names and updates the table.
const weightsTableTag = "b13494"

// unsupportedWeight is one ggml tensor type a peer's backend refuses to
// compute. Before RPC protocol 11.0 the head never found out:
// ggml_backend_rpc_device_supports_op returned true for everything (there was
// no RPC command to ask the peer), so llama.cpp placed those layers on the
// peer anyway and the peer's ggml-rpc-server aborted at warm-up with
// "unsupported op" (#54). At weightsTableTag llama-server can ask
// (RPC_CMD_SUPPORTS_OP), but placement picks the peers and the tensor split
// from this table before it starts, so a peer that can't run the format is
// left out first. On a single machine the same check sends them to the CPU.
type unsupportedWeight struct {
	backend  string // ml.DeviceInfo.Library, as peers advertise it per device
	ggmlType string // GGML_TYPE_* without the prefix, e.g. "NVFP4"
	source   string // where llama.cpp refuses it, at weightsTableTag
}

// unsupportedWeights only lists types refused for MUL_MAT/MUL_MAT_ID, the ops
// a layer's weights go through on the device holding them. Refusals that
// depend on the device (BF16 on a Metal GPU without bfloat, Vulkan shared
// memory limits) or only affect GET_ROWS on the token embedding, which
// llama.cpp keeps on the head's CPU, are left out. Vulkan refuses no weight
// type for these ops at weightsTableTag. docs/cluster.mdx ("Model formats and
// backends") says which entries were seen failing on real hardware.
var unsupportedWeights = []unsupportedWeight{
	// b12973's ggml_metal_supports_mul_mat_op no longer refuses NVFP4 (b12257 did),
	// and b13085's (unchanged at b13494) no longer refuses F8_E4M3 for MUL_MAT
	// (MUL_MAT_ID still does when ne[0] is not a multiple of 32). Both are kept
	// until a split with a Metal peer is run on hardware; see docs/cluster.mdx.
	// Likewise CUDA and ROCm accept TQ1_0/TQ2_0 since b13494.
	{"Metal", "NVFP4", "ggml_metal_supports_mul_mat_op in ggml-metal-device.m, since relaxed; kept until checked on hardware"},
	{"Metal", "TQ1_0", "ggml_metal_supports_mul_mat_op in ggml-metal-device.m"},
	{"Metal", "F8_E4M3", "ggml_metal_supports_mul_mat_op in ggml-metal-device.m, since relaxed for MUL_MAT; kept until checked on hardware"},
	{"CUDA", "TQ1_0", "MUL_MAT in ggml_backend_cuda_device_supports_op, ggml-cuda.cu, since relaxed; kept until checked on hardware"},
	{"CUDA", "TQ2_0", "MUL_MAT in ggml_backend_cuda_device_supports_op, ggml-cuda.cu, since relaxed; kept until checked on hardware"},
	// ggml-hip compiles ggml-cuda.cu, so ROCm shares CUDA's supports_op.
	{"ROCm", "TQ1_0", "MUL_MAT in ggml_backend_cuda_device_supports_op, ggml-cuda.cu, since relaxed; kept until checked on hardware"},
	{"ROCm", "TQ2_0", "MUL_MAT in ggml_backend_cuda_device_supports_op, ggml-cuda.cu, since relaxed; kept until checked on hardware"},
}

// ModelFormat is what placement checks against each peer's backend.
type ModelFormat struct {
	// Name is the model's GGUF file type, e.g. "NVFP4" or "Q4_K_M", for
	// messages.
	Name string
	// TensorTypes is every ggml type the model's tensors use, e.g. "F32",
	// "Q4_K", "NVFP4" (case does not matter).
	TensorTypes []string
}

// FormatIncompatibility returns "" if unsupportedWeights knows of no reason p
// can't hold layers of a model in format m, else why not. A device that does
// not report its backend (Library) is unknown and allowed, as before this
// check existed.
func (p Peer) FormatIncompatibility(m ModelFormat) string {
	var reasons []string
	for _, u := range unsupportedWeights {
		if !slices.ContainsFunc(p.Devices, func(d ml.DeviceInfo) bool { return strings.EqualFold(d.Library, u.backend) }) ||
			!slices.ContainsFunc(m.TensorTypes, func(t string) bool { return strings.EqualFold(t, u.ggmlType) }) {
			continue
		}
		reasons = append(reasons, fmt.Sprintf("its %s backend cannot run %s tensors (llama.cpp %s: %s)", u.backend, u.ggmlType, weightsTableTag, u.source))
	}
	return strings.Join(reasons, "; ")
}

// Backends is the distinct backends p's devices report, e.g. "Metal", or
// "unknown backend" when none does.
func (p Peer) Backends() string {
	var libs []string
	for _, d := range p.Devices {
		if d.Library != "" && !slices.Contains(libs, d.Library) {
			libs = append(libs, d.Library)
		}
	}
	if len(libs) == 0 {
		return "unknown backend"
	}
	return strings.Join(libs, "/")
}

// ExcludeIncompatiblePeers drops the peers whose backend cannot run m (see
// FormatIncompatibility), logging one line for each that names the format,
// the peer and why. When the model fits on gpus no peer is used, so it
// returns peers unchanged and logs nothing.
func ExcludeIncompatiblePeers(gpus []ml.DeviceInfo, predicted uint64, peers []Peer, m ModelFormat) []Peer {
	if localAvailable(gpus) >= predicted {
		return peers
	}
	return slices.DeleteFunc(slices.Clone(peers), func(p Peer) bool {
		reason := p.FormatIncompatibility(m)
		if reason != "" {
			slog.Info("cluster: not placing layers on a peer that cannot run this model's format",
				"format", m.Name, "peer", rpcAddr(p), "id", p.ID, "reason", reason)
		}
		return reason != ""
	})
}
