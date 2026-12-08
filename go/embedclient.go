package embedclient

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"time"
)

const EmbeddingDim = 384

type HealthInfo struct {
	ModelName      string `json:"model_name"`
	ModelSHA256    string `json:"model_sha256"`
	VocabSHA256    string `json:"vocab_sha256"`
	RuntimeVersion string `json:"runtime_version"`
	Dimension      int    `json:"dimension"`
	MaxSeqLen      int    `json:"max_seq_len"`
}

type Client struct {
	socketPath string
	timeout    time.Duration
}

func New(socketPath string, timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = 100 * time.Millisecond
	}
	return &Client{
		socketPath: socketPath,
		timeout:    timeout,
	}
}

type embedRequest struct {
	Op    string   `json:"op"`
	Texts []string `json:"texts"`
}

type embedResponse struct {
	OK         bool        `json:"ok"`
	Error      string      `json:"error,omitempty"`
	Embeddings [][]float32 `json:"embeddings,omitempty"`
}

type healthRequest struct {
	Op string `json:"op"`
}

type healthResponse struct {
	OK             bool   `json:"ok"`
	Error          string `json:"error,omitempty"`
	ModelName      string `json:"model_name"`
	ModelSHA256    string `json:"model_sha256"`
	VocabSHA256    string `json:"vocab_sha256"`
	RuntimeVersion string `json:"runtime_version"`
	Dimension      int    `json:"dimension"`
	MaxSeqLen      int    `json:"max_seq_len"`
}

// Embed computes L2-normalized 384-dim embeddings via the UDS sidecar.
func (c *Client) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return [][]float32{}, nil
	}
	reqBytes, err := json.Marshal(embedRequest{Op: "embed", Texts: texts})
	if err != nil {
		return nil, err
	}
	respBytes, err := c.roundtrip(ctx, reqBytes)
	if err != nil {
		return nil, err
	}
	var resp embedResponse
	if err := json.Unmarshal(respBytes, &resp); err != nil {
		return nil, fmt.Errorf("invalid embed response json: %w", err)
	}
	if !resp.OK {
		return nil, errors.New(resp.Error)
	}
	if len(resp.Embeddings) != len(texts) {
		return nil, fmt.Errorf("expected %d embeddings, got %d", len(texts), len(resp.Embeddings))
	}
	for i, v := range resp.Embeddings {
		if len(v) != EmbeddingDim {
			return nil, fmt.Errorf("embedding[%d] dimension=%d, want %d", i, len(v), EmbeddingDim)
		}
	}
	return resp.Embeddings, nil
}

// Health queries model metadata and version from the UDS sidecar.
func (c *Client) Health(ctx context.Context) (*HealthInfo, error) {
	reqBytes, err := json.Marshal(healthRequest{Op: "health"})
	if err != nil {
		return nil, err
	}
	respBytes, err := c.roundtrip(ctx, reqBytes)
	if err != nil {
		return nil, err
	}
	var resp healthResponse
	if err := json.Unmarshal(respBytes, &resp); err != nil {
		return nil, fmt.Errorf("invalid health response json: %w", err)
	}
	if !resp.OK {
		return nil, errors.New(resp.Error)
	}
	return &HealthInfo{
		ModelName:      resp.ModelName,
		ModelSHA256:    resp.ModelSHA256,
		VocabSHA256:    resp.VocabSHA256,
		RuntimeVersion: resp.RuntimeVersion,
		Dimension:      resp.Dimension,
		MaxSeqLen:      resp.MaxSeqLen,
	}, nil
}

// EmbedOrDegrade returns (vector, true) on success, or (nil, false) on sidecar absence,
// crash, or timeout so the caller silently degrades to BM25-only ranking.
func (c *Client) EmbedOrDegrade(ctx context.Context, text string, onWarn func(error)) ([]float32, bool) {
	vecs, err := c.Embed(ctx, []string{text})
	if err != nil || len(vecs) != 1 {
		if onWarn != nil && err != nil {
			onWarn(err)
		}
		return nil, false
	}
	return vecs[0], true
}

func (c *Client) roundtrip(ctx context.Context, payload []byte) ([]byte, error) {
	deadline := time.Now().Add(c.timeout)
	if d, ok := ctx.Deadline(); ok && d.Before(deadline) {
		deadline = d
	}

	dialer := net.Dialer{Deadline: deadline}
	conn, err := dialer.DialContext(ctx, "unix", c.socketPath)
	if err != nil {
		return nil, err
	}
	defer conn.Close()

	if err := conn.SetDeadline(deadline); err != nil {
		return nil, err
	}

	frame := make([]byte, 4+len(payload))
	binary.BigEndian.PutUint32(frame[:4], uint32(len(payload)))
	copy(frame[4:], payload)

	if _, err := conn.Write(frame); err != nil {
		return nil, err
	}

	var hdr [4]byte
	if _, err := io.ReadFull(conn, hdr[:]); err != nil {
		return nil, err
	}
	respLen := binary.BigEndian.Uint32(hdr[:])
	if respLen == 0 || respLen > 8*1024*1024 {
		return nil, fmt.Errorf("invalid response frame length: %d", respLen)
	}
	resp := make([]byte, respLen)
	if _, err := io.ReadFull(conn, resp); err != nil {
		return nil, err
	}
	return resp, nil
}
