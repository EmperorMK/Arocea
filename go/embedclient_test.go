package embedclient

import (
	"context"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func l2Norm(v []float32) float64 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	return math.Sqrt(s)
}

func TestAbsentSidecarDegradesSilently(t *testing.T) {
	c := New("/tmp/nonexistent_ceraa_embed.sock", 50*time.Millisecond)
	var warned error
	vec, ok := c.EmbedOrDegrade(context.Background(), "So the patch?", func(err error) {
		warned = err
	})
	if ok || vec != nil {
		t.Fatalf("expected graceful degradation, got ok=%v", ok)
	}
	if warned == nil {
		t.Fatalf("expected error callback when sidecar absent")
	}
}

func TestLiveSidecarHealthEmbedTimeoutAndCrash(t *testing.T) {
	bin := filepath.Join("..", "build", "ceraa-embedd")
	model := filepath.Join("..", "models", "model_int8.onnx")
	vocab := filepath.Join("..", "models", "vocab.txt")
	if _, err := os.Stat(bin); err != nil {
		t.Skip("ceraa-embedd binary not built")
	}

	sock := filepath.Join(t.TempDir(), "ceraa.sock")
	cmd := exec.Command(bin,
		"--model", model,
		"--vocab", vocab,
		"--socket", sock,
		"--workers", "2",
		"--intra-threads", "1",
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("failed to start sidecar: %v", err)
	}
	defer func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}
	}()

	// Wait up to 2s for ready
	client := New(sock, 250*time.Millisecond)
	var health *HealthInfo
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		h, err := client.Health(context.Background())
		if err == nil {
			health = h
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if health == nil {
		t.Fatalf("sidecar did not become ready within 2s")
	}
	if health.Dimension != 384 || len(health.ModelSHA256) != 64 {
		t.Fatalf("unexpected health info: %+v", health)
	}

	// Embed batch + empty string
	vecs, err := client.Embed(context.Background(), []string{"So the patch?", ""})
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if math.Abs(l2Norm(vecs[0])-1.0) > 1e-4 {
		t.Fatalf("expected unit norm, got %v", l2Norm(vecs[0]))
	}
	if l2Norm(vecs[1]) != 0 {
		t.Fatalf("expected zero vector for empty input, got %v", l2Norm(vecs[1]))
	}

	// Timeout enforcement on 500-token query with tight 1ms budget
	longQuery := strings.Repeat("memory matching vector index patch deployment daemon latency ", 65)
	tightClient := New(sock, 1*time.Millisecond)
	t0 := time.Now()
	_, ok := tightClient.EmbedOrDegrade(context.Background(), longQuery, nil)
	elapsed := time.Since(t0)
	if ok {
		t.Log("query completed within 1ms")
	} else if elapsed > 25*time.Millisecond {
		t.Fatalf("timeout took too long to unblock: %v", elapsed)
	}

	// Simulate sidecar crash -> Go caller degrades silently
	_ = cmd.Process.Kill()
	_ = cmd.Wait()
	_, okAfterCrash := client.EmbedOrDegrade(context.Background(), "So the patch?", nil)
	if okAfterCrash {
		t.Fatalf("expected degradation after sidecar crash")
	}
}
