// Package inject is the mutating admission webhook that adds Warpspan to GPU
// pods: the init container that copies libwarpspan.so in, the two volumes, and
// the environment variables that make CUDA (and Python) load it. It adds what
// deploy/kubernetes/example-gpu-pod.yaml shows done by hand.
//
// The Kubernetes types are decoded only as far as the webhook reads them, and
// changes are returned as a JSON patch, so nothing here depends on k8s.io.
package inject

import (
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"regexp"
	"strings"
)

// Labels and annotations, all under warpspan.razin.ai/.
const (
	// LabelInject on a pod ("true") or its namespace turns injection on; "false"
	// on a pod turns it off inside a labelled namespace. The webhook
	// configuration selects on it, so pods without it never reach the webhook.
	LabelInject = "warpspan.razin.ai/inject"

	// AnnotationCUDA picks the library build, e.g. "13.0": the inject image tag
	// gets the suffix -cuda13.0.
	AnnotationCUDA = "warpspan.razin.ai/cuda"
	// AnnotationImage replaces the inject image altogether.
	AnnotationImage = "warpspan.razin.ai/inject-image"
	// AnnotationService is the service name, when the pod's labels don't give
	// the one its traces use.
	AnnotationService = "warpspan.razin.ai/service-name"
	// AnnotationContainers limits injection to these containers (comma-separated).
	AnnotationContainers = "warpspan.razin.ai/containers"
	// AnnotationPython "false" leaves PYTHONPATH alone.
	AnnotationPython = "warpspan.razin.ai/python"
	// AnnotationInjected is set by the webhook on pods it changed.
	AnnotationInjected = "warpspan.razin.ai/injected"
)

const (
	initName    = "warpspan-init"
	libVolume   = "warpspan"
	runVolume   = "warpspan-run"
	libDir      = "/warpspan"
	libPath     = libDir + "/libwarpspan.so"
	pythonDir   = libDir + "/python"
	podNameEnv  = "WARPSPAN_POD_NAME"
	podSpaceEnv = "WARPSPAN_POD_NAMESPACE"
)

// Options is what the webhook adds; the chart sets it from its values.
type Options struct {
	Image     string // inject image without a tag, e.g. ghcr.io/razinai/warpspan-inject
	Tag       string // its tag, e.g. 0.2.0
	CUDA      string // default CUDA build ("12.6"); empty: the plain tag
	SocketDir string // host directory of the agent's socket
	Triggered bool   // agents run with --record=triggered: pods start idle
	NVTX      bool   // also set NVTX_INJECTION64_PATH
}

var cudaVersion = regexp.MustCompile(`^[0-9]{1,2}\.[0-9]{1,2}$`)

type pod struct {
	Metadata struct {
		Name            string            `json:"name"`
		GenerateName    string            `json:"generateName"`
		Labels          map[string]string `json:"labels"`
		Annotations     map[string]string `json:"annotations"`
		OwnerReferences []struct {
			Kind string `json:"kind"`
			Name string `json:"name"`
		} `json:"ownerReferences"`
	} `json:"metadata"`
	Spec struct {
		OS struct {
			Name string `json:"name"`
		} `json:"os"`
		NodeSelector   map[string]string `json:"nodeSelector"`
		InitContainers []container       `json:"initContainers"`
		Containers     []container       `json:"containers"`
		Volumes        []struct {
			Name string `json:"name"`
		} `json:"volumes"`
	} `json:"spec"`
}

type container struct {
	Name         string            `json:"name"`
	Env          []json.RawMessage `json:"env"`
	EnvFrom      []json.RawMessage `json:"envFrom"`
	VolumeMounts []struct {
		Name      string `json:"name"`
		MountPath string `json:"mountPath"`
	} `json:"volumeMounts"`
	Resources struct {
		Limits   map[string]json.RawMessage `json:"limits"`
		Requests map[string]json.RawMessage `json:"requests"`
	} `json:"resources"`
}

type envVar struct {
	Name      string          `json:"name"`
	Value     string          `json:"value,omitempty"`
	ValueFrom json.RawMessage `json:"valueFrom,omitempty"`
}

type op struct {
	Op    string `json:"op"`
	Path  string `json:"path"`
	Value any    `json:"value,omitempty"`
}

// Patch returns the JSON patch that adds Warpspan to the pod, and notes for
// whoever created it. A nil patch means the pod is left as it is.
func Patch(raw []byte, o Options) (patch []byte, warnings []string, err error) {
	var p pod
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, nil, fmt.Errorf("decode pod: %w", err)
	}
	ann := p.Metadata.Annotations
	// Already set up, by an earlier call of this webhook or by hand.
	for _, c := range p.Spec.InitContainers {
		if c.Name == initName {
			return nil, nil, nil
		}
	}

	// The init container is a Linux image, and its security settings are not
	// valid on a Windows pod.
	if p.Spec.OS.Name == "windows" || p.Spec.NodeSelector["kubernetes.io/os"] == "windows" {
		return nil, nil, nil
	}
	// A volume of ours that the pod already has is somebody else's: adding
	// mounts on top of it could break the pod.
	have := map[string]bool{}
	for _, v := range p.Spec.Volumes {
		have[v.Name] = true
	}
	if have[libVolume] || have[runVolume] {
		return nil, []string{fmt.Sprintf("warpspan: the pod already has a volume named %s or %s; left as it is", libVolume, runVolume)}, nil
	}

	image := o.Image + ":" + o.Tag
	cuda := o.CUDA
	if v := ann[AnnotationCUDA]; v != "" {
		if cudaVersion.MatchString(v) {
			cuda = v
		} else {
			warnings = append(warnings, fmt.Sprintf("warpspan: %s=%q is not a CUDA version like 12.6; using the default build", AnnotationCUDA, v))
		}
	}
	if cuda != "" {
		image += "-cuda" + cuda
	}
	if v := ann[AnnotationImage]; v != "" {
		image = v
	}

	// A pod that carries the label itself is injected even if no container asks
	// for a GPU (time-slicing, a runtime class). One that is only in a labelled
	// namespace is not: the namespace's databases and jobs stay as they are.
	labelled := p.Metadata.Labels[LabelInject] == "true"
	targets, unknown := pickContainers(p.Spec.Containers, ann[AnnotationContainers], labelled)
	for _, name := range unknown {
		warnings = append(warnings, fmt.Sprintf("warpspan: %s names container %q, which this pod doesn't have", AnnotationContainers, name))
	}
	service, explicit := serviceName(&p), ann[AnnotationService] != ""
	python := ann[AnnotationPython] != "false"

	var ops []op
	changed := 0
	for i, c := range p.Spec.Containers {
		if !targets[i] {
			continue
		}
		if mountedAt(c, libDir) || mountedAt(c, o.SocketDir) {
			warnings = append(warnings, fmt.Sprintf("warpspan: container %q already mounts something at %s or %s; left as it is", c.Name, libDir, o.SocketDir))
			continue
		}
		env, ok, warn := containerEnv(c, o, service, explicit, python)
		if warn != "" {
			warnings = append(warnings, warn)
		}
		if !ok {
			continue
		}
		changed++
		base := fmt.Sprintf("/spec/containers/%d", i)
		ops = append(ops, op{Op: "add", Path: base + "/env", Value: env}) // add replaces an existing member

		mounts := []map[string]any{
			{"name": libVolume, "mountPath": libDir, "readOnly": true},
			// Read-only: connecting to the socket works, replacing it does not.
			{"name": runVolume, "mountPath": o.SocketDir, "readOnly": true},
		}
		if len(c.VolumeMounts) == 0 {
			ops = append(ops, op{Op: "add", Path: base + "/volumeMounts", Value: mounts})
		} else {
			for _, m := range mounts {
				ops = append(ops, op{Op: "add", Path: base + "/volumeMounts/-", Value: m})
			}
		}
	}
	if changed == 0 {
		return nil, warnings, nil
	}

	volumes := []map[string]any{
		{"name": libVolume, "emptyDir": map[string]any{}},
		{"name": runVolume, "hostPath": map[string]any{"path": o.SocketDir, "type": "DirectoryOrCreate"}},
	}
	if len(p.Spec.Volumes) == 0 {
		ops = append(ops, op{Op: "add", Path: "/spec/volumes", Value: volumes})
	} else {
		for _, v := range volumes {
			ops = append(ops, op{Op: "add", Path: "/spec/volumes/-", Value: v})
		}
	}

	init := map[string]any{
		"name":  initName,
		"image": image,
		// Not "cp -a": the pod may run as a user that can't keep root's ownership.
		"command":      []string{"cp", "-r", "/warpspan/.", "/target/"},
		"volumeMounts": []map[string]any{{"name": libVolume, "mountPath": "/target"}},
		// Requests equal to limits, both resources: the pod keeps the Guaranteed
		// QoS class if it had it, and passes a ResourceQuota on limits.
		"resources": map[string]any{
			"requests": map[string]string{"cpu": "100m", "memory": "128Mi"},
			"limits":   map[string]string{"cpu": "100m", "memory": "128Mi"},
		},
		"securityContext": map[string]any{
			"allowPrivilegeEscalation": false,
			"readOnlyRootFilesystem":   true,
			"capabilities":             map[string]any{"drop": []string{"ALL"}},
		},
	}
	if len(p.Spec.InitContainers) == 0 {
		ops = append(ops, op{Op: "add", Path: "/spec/initContainers", Value: []any{init}})
	} else {
		ops = append(ops, op{Op: "add", Path: "/spec/initContainers/-", Value: init})
	}

	if ann == nil {
		ops = append(ops, op{Op: "add", Path: "/metadata/annotations", Value: map[string]string{AnnotationInjected: "true"}})
	} else {
		ops = append(ops, op{Op: "add", Path: "/metadata/annotations/" + pointerEscape(AnnotationInjected), Value: "true"})
	}
	patch, err = json.Marshal(ops)
	return patch, warnings, err
}

// pickContainers: the ones the annotation names; else the ones that ask for an
// NVIDIA GPU; else, when none does and all is set, all of them.
func pickContainers(cs []container, annotation string, all bool) (pick map[int]bool, unknown []string) {
	pick = map[int]bool{}
	if annotation != "" {
		for _, name := range strings.Split(annotation, ",") {
			if name = strings.TrimSpace(name); name == "" {
				continue
			}
			found := false
			for i, c := range cs {
				if c.Name == name {
					pick[i], found = true, true
				}
			}
			if !found {
				unknown = append(unknown, name)
			}
		}
		return pick, unknown
	}
	for i, c := range cs {
		if wantsGPU(c.Resources.Limits) || wantsGPU(c.Resources.Requests) {
			pick[i] = true
		}
	}
	if len(pick) == 0 && all {
		for i := range cs {
			pick[i] = true
		}
	}
	return pick, nil
}

func wantsGPU(resources map[string]json.RawMessage) bool {
	for name := range resources {
		if strings.HasPrefix(name, "nvidia.com/") {
			return true
		}
	}
	return false
}

func mountedAt(c container, path string) bool {
	for _, m := range c.VolumeMounts {
		if strings.TrimRight(m.MountPath, "/") == strings.TrimRight(path, "/") {
			return true
		}
	}
	return false
}

// serviceName guesses the name the pod's traces use: the annotation, the usual
// app labels, then the workload's name.
func serviceName(p *pod) string {
	m := &p.Metadata
	for _, v := range []string{m.Annotations[AnnotationService], m.Labels["app.kubernetes.io/name"], m.Labels["app"]} {
		if v != "" {
			return v
		}
	}
	if len(m.OwnerReferences) > 0 && m.OwnerReferences[0].Name != "" {
		// A Deployment's pods are owned by a ReplicaSet named <deployment>-<hash>.
		name := m.OwnerReferences[0].Name
		if hash := m.Labels["pod-template-hash"]; hash != "" && m.OwnerReferences[0].Kind == "ReplicaSet" {
			name = strings.TrimSuffix(name, "-"+hash)
		}
		return name
	}
	if m.Name != "" {
		return m.Name
	}
	return strings.TrimSuffix(m.GenerateName, "-")
}

// containerEnv returns the container's whole new env list. ok is false when
// the container already sets CUDA_INJECTION64_PATH: it is set up by hand, or
// uses another injection library, and is left alone.
func containerEnv(c container, o Options, service string, explicit, python bool) (env []json.RawMessage, ok bool, warning string) {
	existing := make([]envVar, len(c.Env))
	index := map[string]int{}
	for i, raw := range c.Env {
		json.Unmarshal(raw, &existing[i]) // an entry that doesn't decode keeps its bytes below
		index[existing[i].Name] = i
	}
	if _, set := index["CUDA_INJECTION64_PATH"]; set {
		return nil, false, fmt.Sprintf("warpspan: container %q already sets CUDA_INJECTION64_PATH; left as it is", c.Name)
	}
	has := func(name string) bool { _, set := index[name]; return set }
	plain := func(name, value string) json.RawMessage {
		b, _ := json.Marshal(envVar{Name: name, Value: value})
		return b
	}
	field := func(name, path string) json.RawMessage {
		b, _ := json.Marshal(map[string]any{"name": name, "valueFrom": map[string]any{"fieldRef": map[string]string{"fieldPath": path}}})
		return b
	}

	// The pod's name and namespace come first: Kubernetes expands $(VAR) only
	// from variables defined earlier in the list.
	if !has(podNameEnv) {
		env = append(env, field(podNameEnv, "metadata.name"))
	}
	if !has(podSpaceEnv) {
		env = append(env, field(podSpaceEnv, "metadata.namespace"))
	}
	k8sAttrs := "k8s.pod.name=$(" + podNameEnv + "),k8s.namespace.name=$(" + podSpaceEnv + "),k8s.container.name=" + c.Name

	serviceSet := has("OTEL_SERVICE_NAME")
	for i, raw := range c.Env {
		e := existing[i]
		switch {
		case e.Name == "OTEL_RESOURCE_ATTRIBUTES" && len(e.ValueFrom) == 0:
			if strings.Contains(e.Value, "service.name=") {
				serviceSet = true
			}
			if !strings.Contains(e.Value, "k8s.pod.name=") {
				if e.Value != "" {
					e.Value += ","
				}
				raw = plain(e.Name, e.Value+k8sAttrs)
			}
		case e.Name == "OTEL_RESOURCE_ATTRIBUTES":
			serviceSet = true // can't see inside; don't override a name it may carry
		case e.Name == "PYTHONPATH" && python && len(e.ValueFrom) == 0:
			if !strings.Contains(":"+e.Value+":", ":"+pythonDir+":") {
				raw = plain(e.Name, strings.TrimSuffix(pythonDir+":"+e.Value, ":"))
			}
		}
		env = append(env, raw)
	}

	env = append(env, plain("CUDA_INJECTION64_PATH", libPath))
	if o.NVTX && !has("NVTX_INJECTION64_PATH") {
		env = append(env, plain("NVTX_INJECTION64_PATH", libPath))
	}
	if !has("WARPSPAN_SOCKET") {
		env = append(env, plain("WARPSPAN_SOCKET", strings.TrimRight(o.SocketDir, "/")+"/warpspan.sock"))
	}
	if o.Triggered && !has("WARPSPAN_RECORD") {
		env = append(env, plain("WARPSPAN_RECORD", "triggered"))
	}
	if python && !has("PYTHONPATH") {
		env = append(env, plain("PYTHONPATH", pythonDir))
	}
	// envFrom (a ConfigMap or Secret) may already carry these two, and a
	// variable set here would override it. A name from the pod's annotation is
	// still set: whoever wrote it meant it.
	fromElsewhere := len(c.EnvFrom) > 0
	if !has("OTEL_RESOURCE_ATTRIBUTES") && !fromElsewhere {
		env = append(env, plain("OTEL_RESOURCE_ATTRIBUTES", k8sAttrs))
	}
	switch {
	case serviceSet || service == "":
	case fromElsewhere && !explicit:
		warning = fmt.Sprintf("warpspan: container %q takes variables from envFrom; if OTEL_SERVICE_NAME is not among them, set the annotation %s", c.Name, AnnotationService)
	default:
		env = append(env, plain("OTEL_SERVICE_NAME", service))
	}
	return env, true, warning
}

// pointerEscape escapes a JSON pointer token (RFC 6901).
func pointerEscape(s string) string {
	return strings.NewReplacer("~", "~0", "/", "~1").Replace(s)
}

// AdmissionReview v1, as far as it is used.
type review struct {
	APIVersion string    `json:"apiVersion"`
	Kind       string    `json:"kind"`
	Request    *request  `json:"request,omitempty"`
	Response   *response `json:"response,omitempty"`
}

type request struct {
	UID       string          `json:"uid"`
	Namespace string          `json:"namespace"`
	Operation string          `json:"operation"`
	Object    json.RawMessage `json:"object"`
	Resource  struct {
		Resource string `json:"resource"`
	} `json:"resource"`
	SubResource string `json:"subResource"`
}

type response struct {
	UID       string   `json:"uid"`
	Allowed   bool     `json:"allowed"`
	Patch     []byte   `json:"patch,omitempty"` // base64 in JSON
	PatchType string   `json:"patchType,omitempty"`
	Warnings  []string `json:"warnings,omitempty"`
}

// Handler answers AdmissionReview requests for pods. It never rejects a pod:
// whatever goes wrong, the pod is admitted unchanged.
func Handler(o Options, log *slog.Logger) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST an AdmissionReview", http.StatusMethodNotAllowed)
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, 4<<20))
		var in review
		if err == nil {
			err = json.Unmarshal(body, &in)
		}
		if err != nil || in.Request == nil {
			http.Error(w, "not an AdmissionReview", http.StatusBadRequest)
			return
		}
		req := in.Request
		out := review{APIVersion: "admission.k8s.io/v1", Kind: "AdmissionReview",
			Response: &response{UID: req.UID, Allowed: true}}
		if req.Operation == "CREATE" && req.Resource.Resource == "pods" && req.SubResource == "" {
			patch, warnings, err := Patch(req.Object, o)
			switch {
			case err != nil:
				log.Warn("pod left unchanged", "namespace", req.Namespace, "err", err)
				out.Response.Warnings = []string{"warpspan: pod left unchanged: " + err.Error()}
			case patch != nil:
				out.Response.Patch, out.Response.PatchType = patch, "JSONPatch"
				fallthrough
			default:
				out.Response.Warnings = warnings
			}
			// Warnings reach whoever created the pod, which for a Deployment is a
			// controller: the log is where a person finds them.
			for _, w := range warnings {
				log.Warn(w, "namespace", req.Namespace)
			}
			log.Info("pod reviewed", "namespace", req.Namespace, "injected", patch != nil)
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(out)
	})
}
