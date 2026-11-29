package timeline

import (
	"strings"

	"github.com/RazinAI/warpspan/agent/otlp"
)

// kernelKinds maps substrings of kernel names to what the kernel does, for
// people who don't read cuDNN, TensorRT or cuTENSOR kernel names. First match
// wins.
var kernelKinds = []struct{ sub, kind string }{
	{"permutation", "layout copy"},
	{"Reformat", "layout copy"},
	{"copyPacked", "layout copy"},
	{"copyVectorized", "layout copy"},
	{"implicit_gemm", "convolution"},
	{"fprop", "convolution"},
	{"conv", "convolution"},
	{"depthwise", "convolution"},
	{"gemm", "matmul"},
	{"Gemm", "matmul"},
	{"pooling", "pooling"},
	{"Resize", "resize"},
	{"Pointwise", "pointwise"},
	{"elementwise", "pointwise"},
	{"Reduce", "reduce"},
	{"reduce", "reduce"},
	{"softmax", "softmax"},
	{"Softmax", "softmax"},
	{"topk", "top-k"},
	{"TopK", "top-k"},
	{"nms", "nms"},
	{"NV12", "color convert"},
	{"Memset", "memset"},
}

// KernelName is the timeline name of a kernel: "kind: short name".
func KernelName(name string) string {
	short := otlp.KernelFrame(name)
	for _, k := range kernelKinds {
		if strings.Contains(name, k.sub) {
			return k.kind + ": " + short
		}
	}
	return short
}
