package inject

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
)

var opts = Options{Image: "ghcr.io/razinai/warpspan-inject", Tag: "1.2.3", SocketDir: "/var/run/warpspan", NVTX: true}

// apply runs the patch's "add" operations on doc, the way the API server does.
func apply(t *testing.T, doc string, patch []byte) map[string]any {
	t.Helper()
	var root any
	if err := json.Unmarshal([]byte(doc), &root); err != nil {
		t.Fatal(err)
	}
	var ops []struct {
		Op, Path string
		Value    any
	}
	if err := json.Unmarshal(patch, &ops); err != nil {
		t.Fatal(err)
	}
	var add func(node any, path []string, value any) any
	add = func(node any, path []string, value any) any {
		key := strings.NewReplacer("~1", "/", "~0", "~").Replace(path[0])
		switch n := node.(type) {
		case map[string]any:
			if len(path) == 1 {
				n[key] = value
			} else {
				if _, ok := n[key]; !ok {
					t.Fatalf("patch path: no member %q", key)
				}
				n[key] = add(n[key], path[1:], value)
			}
			return n
		case []any:
			if len(path) == 1 {
				if key != "-" {
					t.Fatalf("patch adds at index %q; only appends are expected", key)
				}
				return append(n, value)
			}
			i, err := strconv.Atoi(key)
			if err != nil || i >= len(n) {
				t.Fatalf("patch path: bad index %q", key)
			}
			n[i] = add(n[i], path[1:], value)
			return n
		}
		t.Fatalf("patch path goes through a %T at %q", node, key)
		return nil
	}
	for _, o := range ops {
		if o.Op != "add" {
			t.Fatalf("unexpected op %q", o.Op)
		}
		root = add(root, strings.Split(strings.TrimPrefix(o.Path, "/"), "/"), o.Value)
	}
	return root.(map[string]any)
}

// env returns a container's variables in order, as name=value; a variable
// taken from a field shows as name=@<fieldPath>.
func env(t *testing.T, pod map[string]any, i int) []string {
	t.Helper()
	c := pod["spec"].(map[string]any)["containers"].([]any)[i].(map[string]any)
	var out []string
	list, _ := c["env"].([]any)
	for _, e := range list {
		m := e.(map[string]any)
		v, _ := m["value"].(string)
		if from, ok := m["valueFrom"].(map[string]any); ok {
			if ref, ok := from["fieldRef"].(map[string]any); ok {
				v = "@" + ref["fieldPath"].(string)
			} else {
				v = "@other"
			}
		}
		out = append(out, m["name"].(string)+"="+v)
	}
	return out
}

func names(list any) []string {
	var out []string
	l, _ := list.([]any)
	for _, e := range l {
		out = append(out, e.(map[string]any)["name"].(string))
	}
	return out
}

func equal(t *testing.T, what string, got, want []string) {
	t.Helper()
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("%s:\n got  %q\n want %q", what, got, want)
	}
}

func TestPatchBarePod(t *testing.T) {
	doc := `{"metadata":{"generateName":"detector-7c9d8-","labels":{"warpspan.razin.ai/inject":"true","pod-template-hash":"7c9d8"},
	  "ownerReferences":[{"kind":"ReplicaSet","name":"detector-7c9d8"}]},
	  "spec":{"containers":[{"name":"app","image":"x"}]}}`
	patch, warnings, err := Patch([]byte(doc), opts)
	if err != nil || patch == nil || len(warnings) != 0 {
		t.Fatalf("patch %s, warnings %v, err %v", patch, warnings, err)
	}
	pod := apply(t, doc, patch)
	equal(t, "env", env(t, pod, 0), []string{
		"WARPSPAN_POD_NAME=@metadata.name",
		"WARPSPAN_POD_NAMESPACE=@metadata.namespace",
		"CUDA_INJECTION64_PATH=/warpspan/libwarpspan.so",
		"NVTX_INJECTION64_PATH=/warpspan/libwarpspan.so",
		"WARPSPAN_SOCKET=/var/run/warpspan/warpspan.sock",
		"PYTHONPATH=/warpspan/python",
		"OTEL_RESOURCE_ATTRIBUTES=k8s.pod.name=$(WARPSPAN_POD_NAME),k8s.namespace.name=$(WARPSPAN_POD_NAMESPACE),k8s.container.name=app",
		"OTEL_SERVICE_NAME=detector", // the Deployment's name: the ReplicaSet's without its hash
	})
	spec := pod["spec"].(map[string]any)
	equal(t, "volumes", names(spec["volumes"]), []string{"warpspan", "warpspan-run"})
	equal(t, "init containers", names(spec["initContainers"]), []string{"warpspan-init"})
	init := spec["initContainers"].([]any)[0].(map[string]any)
	if init["image"] != "ghcr.io/razinai/warpspan-inject:1.2.3" {
		t.Errorf("image %v", init["image"])
	}
	c := spec["containers"].([]any)[0].(map[string]any)
	equal(t, "mounts", names(c["volumeMounts"]), []string{"warpspan", "warpspan-run"})
	if pod["metadata"].(map[string]any)["annotations"].(map[string]any)[AnnotationInjected] != "true" {
		t.Error("no injected annotation")
	}

	// A second pass (reinvocation) changes nothing.
	again, _ := json.Marshal(pod)
	if patch, _, err := Patch(again, opts); err != nil || patch != nil {
		t.Errorf("second pass: patch %s, err %v", patch, err)
	}
}

func TestPatchKeepsWhatThePodSets(t *testing.T) {
	doc := `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true","app":"from-label"},"annotations":{"other":"x",
	    "warpspan.razin.ai/cuda":"13.0"}},
	  "spec":{"volumes":[{"name":"data"}],"initContainers":[{"name":"migrate"}],
	    "containers":[{"name":"app","volumeMounts":[{"name":"data","mountPath":"/data"}],"env":[
	      {"name":"OTEL_SERVICE_NAME","value":"mine"},
	      {"name":"PYTHONPATH","value":"/app/src"},
	      {"name":"OTEL_RESOURCE_ATTRIBUTES","value":"team=vision"},
	      {"name":"TOKEN","valueFrom":{"secretKeyRef":{"name":"s","key":"k"}}}]}]}}`
	o := opts
	o.Triggered, o.NVTX, o.CUDA = true, false, "12.6"
	patch, _, err := Patch([]byte(doc), o)
	if err != nil || patch == nil {
		t.Fatalf("patch %s, err %v", patch, err)
	}
	pod := apply(t, doc, patch)
	equal(t, "env", env(t, pod, 0), []string{
		"WARPSPAN_POD_NAME=@metadata.name",
		"WARPSPAN_POD_NAMESPACE=@metadata.namespace",
		"OTEL_SERVICE_NAME=mine",
		"PYTHONPATH=/warpspan/python:/app/src",
		"OTEL_RESOURCE_ATTRIBUTES=team=vision,k8s.pod.name=$(WARPSPAN_POD_NAME),k8s.namespace.name=$(WARPSPAN_POD_NAMESPACE),k8s.container.name=app",
		"TOKEN=@other",
		"CUDA_INJECTION64_PATH=/warpspan/libwarpspan.so",
		"WARPSPAN_SOCKET=/var/run/warpspan/warpspan.sock",
		"WARPSPAN_RECORD=triggered",
	})
	spec := pod["spec"].(map[string]any)
	equal(t, "volumes", names(spec["volumes"]), []string{"data", "warpspan", "warpspan-run"})
	equal(t, "init containers", names(spec["initContainers"]), []string{"migrate", "warpspan-init"})
	init := spec["initContainers"].([]any)[1].(map[string]any)
	if init["image"] != "ghcr.io/razinai/warpspan-inject:1.2.3-cuda13.0" {
		t.Errorf("image %v: the annotation's CUDA version should replace the default", init["image"])
	}
	c := spec["containers"].([]any)[0].(map[string]any)
	equal(t, "mounts", names(c["volumeMounts"]), []string{"data", "warpspan", "warpspan-run"})
	ann := pod["metadata"].(map[string]any)["annotations"].(map[string]any)
	if ann["other"] != "x" || ann[AnnotationInjected] != "true" {
		t.Errorf("annotations %v", ann)
	}
}

func TestPatchPicksContainers(t *testing.T) {
	gpu := `"resources":{"limits":{"nvidia.com/gpu":1}}`
	for _, tc := range []struct {
		name, annotations, containers string
		want                          []bool // per container: injected
		warnings                      int
	}{
		{"the one that asks for a GPU", `{}`, `[{"name":"proxy"},{"name":"app",` + gpu + `}]`, []bool{false, true}, 0},
		{"all when none asks", `{}`, `[{"name":"a"},{"name":"b"}]`, []bool{true, true}, 0},
		{"the named ones", `{"warpspan.razin.ai/containers":"b, nope"}`,
			`[{"name":"a",` + gpu + `},{"name":"b"}]`, []bool{false, true}, 1},
		{"not one set up by hand", `{}`,
			`[{"name":"a","env":[{"name":"CUDA_INJECTION64_PATH","value":"/x.so"}]},{"name":"b"}]`, []bool{false, true}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			doc := `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"},"annotations":` + tc.annotations + `},"spec":{"containers":` + tc.containers + `}}`
			patch, warnings, err := Patch([]byte(doc), opts)
			if err != nil || patch == nil {
				t.Fatalf("patch %s, err %v", patch, err)
			}
			if len(warnings) != tc.warnings {
				t.Errorf("warnings %q, want %d", warnings, tc.warnings)
			}
			pod := apply(t, doc, patch)
			for i, want := range tc.want {
				got := strings.Contains(strings.Join(env(t, pod, i), "\n"), "CUDA_INJECTION64_PATH=/warpspan/libwarpspan.so")
				if got != want {
					t.Errorf("container %d injected = %v, want %v", i, got, want)
				}
			}
		})
	}
}

// A pod that is only in a labelled namespace: its GPU container is injected,
// the others are not.
func TestPatchNamespaceLabelOnly(t *testing.T) {
	doc := `{"metadata":{"name":"p"},"spec":{"containers":[{"name":"db"},{"name":"app","resources":{"limits":{"nvidia.com/gpu":1}}}]}}`
	patch, _, err := Patch([]byte(doc), opts)
	if err != nil || patch == nil {
		t.Fatalf("patch %s, err %v", patch, err)
	}
	pod := apply(t, doc, patch)
	if len(env(t, pod, 0)) != 0 || len(env(t, pod, 1)) == 0 {
		t.Errorf("env: db %q, app %q", env(t, pod, 0), env(t, pod, 1))
	}
}

func TestPatchLeavesPodsAlone(t *testing.T) {
	for name, doc := range map[string]string{
		"already has the init container":  `{"metadata":{"name":"p"},"spec":{"initContainers":[{"name":"warpspan-init"}],"containers":[{"name":"a"}]}}`,
		"every container set up by hand":  `{"metadata":{"name":"p"},"spec":{"containers":[{"name":"a","env":[{"name":"CUDA_INJECTION64_PATH","value":"/x"}]}]}}`,
		"only unknown containers named":   `{"metadata":{"name":"p","annotations":{"warpspan.razin.ai/containers":"zz"}},"spec":{"containers":[{"name":"a"}]}}`,
		"no GPU, labelled namespace only": `{"metadata":{"name":"p"},"spec":{"containers":[{"name":"a"}]}}`,
		"a Windows pod":                   `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"os":{"name":"windows"},"containers":[{"name":"a"}]}}`,
		"a Windows node selector":         `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"nodeSelector":{"kubernetes.io/os":"windows"},"containers":[{"name":"a"}]}}`,
		"a volume with our name":          `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"volumes":[{"name":"warpspan"}],"containers":[{"name":"a"}]}}`,
		"something mounted at /warpspan":  `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"volumes":[{"name":"x"}],"containers":[{"name":"a","volumeMounts":[{"name":"x","mountPath":"/warpspan/"}]}]}}`,
	} {
		if patch, _, err := Patch([]byte(doc), opts); err != nil || patch != nil {
			t.Errorf("%s: patch %s, err %v", name, patch, err)
		}
	}
	if _, _, err := Patch([]byte(`[`), opts); err == nil {
		t.Error("no error for a pod that isn't JSON")
	}
}

func TestPatchServiceNameAndOptOuts(t *testing.T) {
	for _, tc := range []struct {
		name, doc string
		want      string // the OTEL_SERVICE_NAME entry, "" for none
		python    bool
		warnings  int
	}{
		{"annotation over labels",
			`{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true","app":"l"},"annotations":{"warpspan.razin.ai/service-name":"a"}},"spec":{"containers":[{"name":"c"}]}}`,
			"OTEL_SERVICE_NAME=a", true, 0},
		{"app.kubernetes.io/name over app",
			`{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true","app":"l","app.kubernetes.io/name":"k"}},"spec":{"containers":[{"name":"c"}]}}`,
			"OTEL_SERVICE_NAME=k", true, 0},
		{"a StatefulSet's name",
			`{"metadata":{"generateName":"db-","labels":{"warpspan.razin.ai/inject":"true"},"ownerReferences":[{"kind":"StatefulSet","name":"db"}]},"spec":{"containers":[{"name":"c"}]}}`,
			"OTEL_SERVICE_NAME=db", true, 0},
		{"the pod's name last",
			`{"metadata":{"name":"solo","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"containers":[{"name":"c"}]}}`,
			"OTEL_SERVICE_NAME=solo", true, 0},
		{"not when the resource attributes name the service",
			`{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"containers":[{"name":"c","env":[{"name":"OTEL_RESOURCE_ATTRIBUTES","value":"service.name=x"}]}]}}`,
			"", true, 0},
		{"not guessed over envFrom",
			`{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"containers":[{"name":"c","envFrom":[{"configMapRef":{"name":"cfg"}}]}]}}`,
			"", true, 1},
		{"the annotation is set even with envFrom",
			`{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"},"annotations":{"warpspan.razin.ai/service-name":"a"}},"spec":{"containers":[{"name":"c","envFrom":[{"configMapRef":{"name":"cfg"}}]}]}}`,
			"OTEL_SERVICE_NAME=a", true, 0},
		{"python off",
			`{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"},"annotations":{"warpspan.razin.ai/python":"false"}},"spec":{"containers":[{"name":"c","env":[{"name":"PYTHONPATH","value":"/a"}]}]}}`,
			"OTEL_SERVICE_NAME=p", false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			patch, warnings, err := Patch([]byte(tc.doc), opts)
			if err != nil || patch == nil {
				t.Fatalf("patch %s, err %v", patch, err)
			}
			if len(warnings) != tc.warnings {
				t.Errorf("warnings %q, want %d", warnings, tc.warnings)
			}
			var service string
			python := false
			for _, e := range env(t, apply(t, tc.doc, patch), 0) {
				if strings.HasPrefix(e, "OTEL_SERVICE_NAME=") {
					service = e
				}
				if strings.HasPrefix(e, "PYTHONPATH=") && strings.Contains(e, "/warpspan/python") {
					python = true
				}
			}
			if service != tc.want || python != tc.python {
				t.Errorf("service %q (want %q), python bridge %v (want %v)", service, tc.want, python, tc.python)
			}
		})
	}
}

func TestBadCUDAAnnotation(t *testing.T) {
	doc := `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"},"annotations":{"warpspan.razin.ai/cuda":"latest; rm"}},"spec":{"containers":[{"name":"c"}]}}`
	o := opts
	o.CUDA = "12.6"
	patch, warnings, err := Patch([]byte(doc), o)
	if err != nil || len(warnings) != 1 {
		t.Fatalf("warnings %q, err %v", warnings, err)
	}
	init := apply(t, doc, patch)["spec"].(map[string]any)["initContainers"].([]any)[0].(map[string]any)
	if init["image"] != "ghcr.io/razinai/warpspan-inject:1.2.3-cuda12.6" {
		t.Errorf("image %v", init["image"])
	}
}

func TestHandler(t *testing.T) {
	srv := httptest.NewServer(Handler(opts, slog.New(slog.NewTextHandler(io.Discard, nil))))
	defer srv.Close()
	post := func(body string) (int, review) {
		resp, err := http.Post(srv.URL, "application/json", bytes.NewBufferString(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var out review
		json.NewDecoder(resp.Body).Decode(&out)
		return resp.StatusCode, out
	}
	pod := `{"metadata":{"name":"p","labels":{"warpspan.razin.ai/inject":"true"}},"spec":{"containers":[{"name":"c"}]}}`
	req := func(operation, resource, object string) string {
		return `{"apiVersion":"admission.k8s.io/v1","kind":"AdmissionReview","request":{"uid":"u1","namespace":"ns",
		  "operation":"` + operation + `","resource":{"group":"","version":"v1","resource":"` + resource + `"},"object":` + object + `}}`
	}

	code, out := post(req("CREATE", "pods", pod))
	if code != 200 || out.Response == nil || !out.Response.Allowed || out.Response.UID != "u1" ||
		out.Response.PatchType != "JSONPatch" || !json.Valid(out.Response.Patch) {
		t.Fatalf("create: %d %+v", code, out.Response)
	}
	if out.APIVersion != "admission.k8s.io/v1" || out.Kind != "AdmissionReview" {
		t.Errorf("review %s %s", out.APIVersion, out.Kind)
	}
	for name, body := range map[string]string{
		"an update":       req("UPDATE", "pods", pod),
		"another kind":    req("CREATE", "deployments", pod),
		"a broken object": req("CREATE", "pods", `"x"`),
	} {
		code, out := post(body)
		if code != 200 || out.Response == nil || !out.Response.Allowed || out.Response.Patch != nil {
			t.Errorf("%s: %d %+v; want admitted without a patch", name, code, out.Response)
		}
	}
	if code, _ := post(`{}`); code != http.StatusBadRequest {
		t.Errorf("no request: %d", code)
	}
}
