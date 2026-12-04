package architectures

import (
	"testing"

	"github.com/borism/ollama-cluster/mlxrunner/model"
)

func TestMolmo3Registered(t *testing.T) {
	if !model.SupportsArchitecture("Molmo3ForConditionalGeneration") {
		t.Fatal("Molmo3ForConditionalGeneration is not registered")
	}
}
