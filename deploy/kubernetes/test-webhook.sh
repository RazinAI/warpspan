#!/usr/bin/env bash
# End-to-end test of the mutating webhook in a throwaway kind cluster: installs
# the chart, creates pods and checks which of them got Warpspan added.
#
# Needs docker, kind, helm and kubectl. No GPU: the inject image is replaced by
# a stub with the same layout, so this checks the injection, not the capture.
#   deploy/kubernetes/test-webhook.sh          # creates and deletes its cluster
#   KEEP=1 deploy/kubernetes/test-webhook.sh   # leaves the cluster for a look
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cluster=warpspan-webhook-test
ctx=kind-$cluster
k() { kubectl --context "$ctx" "$@"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

cleanup() {
  code=$?
  if [ $code -ne 0 ]; then
    k -n warpspan logs deploy/warpspan-webhook --tail=50 2>/dev/null || true
    k get pods -A 2>/dev/null || true
  fi
  [ -n "${KEEP:-}" ] || kind delete cluster --name "$cluster" >/dev/null 2>&1 || true
  exit $code
}
trap cleanup EXIT

docker build -q -f "$root/agent/Dockerfile" -t warpspan-agent:e2e "$root" >/dev/null
docker build -q -t warpspan-inject:e2e-cuda12.6 - >/dev/null <<'DOCKER'
FROM busybox:1.37
RUN mkdir -p /warpspan/python/warpspan && echo stub > /warpspan/libwarpspan.so && echo stub > /warpspan/python/sitecustomize.py
USER 65532:65532
CMD ["cp", "-r", "/warpspan/.", "/target/"]
DOCKER

kind delete cluster --name "$cluster" >/dev/null 2>&1 || true
kind create cluster --name "$cluster" --wait 120s
kind load docker-image --name "$cluster" warpspan-agent:e2e warpspan-inject:e2e-cuda12.6

install() {
  helm --kube-context "$ctx" upgrade --install warpspan "$root/deploy/helm/warpspan" \
    --namespace warpspan --create-namespace \
    --set image.repository=warpspan-agent --set image.tag=e2e \
    --set inject.image.repository=warpspan-inject --set inject.image.tag=e2e --set inject.cuda=12.6 \
    --set record=triggered "$@"
  k -n warpspan rollout status deploy/warpspan-webhook --timeout=120s
}
install
ca1=$(k -n warpspan get secret warpspan-webhook -o jsonpath='{.data.ca\.crt}')
# An upgrade must keep the certificate, or the API server stops trusting the webhook.
install --set webhook.replicas=2
[ "$ca1" = "$(k -n warpspan get secret warpspan-webhook -o jsonpath='{.data.ca\.crt}')" ] || fail "the upgrade replaced the CA"

k create namespace ml
# Straight after the rollout is reported done, with no pause: the webhook must
# already be reachable (minReadySeconds), or this pod is admitted unchanged.
k -n ml run first --image=busybox:1.37 --labels=warpspan.razin.ai/inject=true --command -- sleep 3600
[ "$(k -n ml get pod first -o jsonpath='{.spec.initContainers[*].name}')" = warpspan-init ] \
  || fail "a pod created right after the rollout was not injected"
k create namespace team
k label namespace team warpspan.razin.ai/inject=true

k apply -f - <<'YAML'
apiVersion: v1
kind: Pod
metadata:
  name: labelled
  namespace: ml
  labels: { app: detector, warpspan.razin.ai/inject: "true" }
spec:
  securityContext: { runAsUser: 1000, runAsNonRoot: true }
  containers:
    - name: app
      image: busybox:1.37
      command: [sleep, "3600"]
      env:
        - { name: PYTHONPATH, value: /app }
---
apiVersion: v1
kind: Pod
metadata:
  name: plain
  namespace: ml
  labels: { app: plain }
spec:
  containers:
    - { name: app, image: busybox:1.37, command: [sleep, "3600"] }
---
apiVersion: v1
kind: Pod
metadata:
  name: in-labelled-namespace
  namespace: team
spec:
  containers:
    - { name: app, image: busybox:1.37, command: [sleep, "3600"] }
---
# Guaranteed QoS, non-root without a user id, and its own init container,
# volume and annotation: none of that may be lost or break the pod.
apiVersion: v1
kind: Pod
metadata:
  name: strict
  namespace: ml
  labels: { warpspan.razin.ai/inject: "true" }
  annotations: { note: kept, warpspan.razin.ai/service-name: strict-svc }
spec:
  securityContext: { runAsNonRoot: true }
  volumes:
    - { name: scratch, emptyDir: {} }
  initContainers:
    - name: prepare
      image: busybox:1.37
      command: [sh, -c, "echo ready > /scratch/ok"]
      securityContext: { runAsUser: 1000 }
      resources: { requests: { cpu: 100m, memory: 64Mi }, limits: { cpu: 100m, memory: 64Mi } }
      volumeMounts: [{ name: scratch, mountPath: /scratch }]
  containers:
    - name: app
      image: busybox:1.37
      command: [sleep, "3600"]
      securityContext: { runAsUser: 1000 }
      resources: { requests: { cpu: 100m, memory: 64Mi }, limits: { cpu: 100m, memory: 64Mi } }
      volumeMounts: [{ name: scratch, mountPath: /scratch }]
---
apiVersion: v1
kind: Pod
metadata:
  name: opted-out
  namespace: team
  labels: { warpspan.razin.ai/inject: "false" }
spec:
  containers:
    - { name: app, image: busybox:1.37, command: [sleep, "3600"] }
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommender
  namespace: ml
spec:
  selector: { matchLabels: { run: recommender } }
  template:
    metadata:
      labels: { run: recommender, warpspan.razin.ai/inject: "true" }
      annotations: { warpspan.razin.ai/containers: gpu }
    spec:
      containers:
        - { name: gpu, image: busybox:1.37, command: [sleep, "3600"] }
        - { name: sidecar, image: busybox:1.37, command: [sleep, "3600"] }
YAML

k -n ml wait --for=condition=Ready pod/labelled pod/plain pod/strict --timeout=180s
k -n team wait --for=condition=Ready pod/in-labelled-namespace pod/opted-out --timeout=180s
k -n ml rollout status deploy/recommender --timeout=180s

init() { k -n "$1" get pod "$2" -o jsonpath='{.spec.initContainers[*].name}'; }
envof() { k -n "$1" exec "$2" -c "${3:-app}" -- sh -c "echo \"\${$4-}\""; }

[ "$(init ml labelled)" = warpspan-init ] || fail "labelled pod has no init container"
[ "$(k -n ml get pod labelled -o jsonpath='{.spec.initContainers[0].image}')" = warpspan-inject:e2e-cuda12.6 ] || fail "wrong inject image"
[ "$(k -n ml exec labelled -- cat /warpspan/libwarpspan.so)" = stub ] || fail "the library was not copied in (pod runs as user 1000)"
[ "$(envof ml labelled app CUDA_INJECTION64_PATH)" = /warpspan/libwarpspan.so ] || fail CUDA_INJECTION64_PATH
[ "$(envof ml labelled app NVTX_INJECTION64_PATH)" = /warpspan/libwarpspan.so ] || fail NVTX_INJECTION64_PATH
[ "$(envof ml labelled app WARPSPAN_SOCKET)" = /var/run/warpspan/warpspan.sock ] || fail WARPSPAN_SOCKET
[ "$(envof ml labelled app WARPSPAN_RECORD)" = triggered ] || fail WARPSPAN_RECORD
[ "$(envof ml labelled app PYTHONPATH)" = /warpspan/python:/app ] || fail "PYTHONPATH: $(envof ml labelled app PYTHONPATH)"
[ "$(envof ml labelled app OTEL_SERVICE_NAME)" = detector ] || fail OTEL_SERVICE_NAME
[ "$(envof ml labelled app OTEL_RESOURCE_ATTRIBUTES)" = "k8s.pod.name=labelled,k8s.namespace.name=ml,k8s.container.name=app" ] \
  || fail "OTEL_RESOURCE_ATTRIBUTES: $(envof ml labelled app OTEL_RESOURCE_ATTRIBUTES)"
k -n ml exec labelled -- test -d /var/run/warpspan || fail "socket directory not mounted"

[ "$(init ml strict)" = "prepare warpspan-init" ] || fail "strict pod: init containers are '$(init ml strict)'"
[ "$(k -n ml get pod strict -o jsonpath='{.status.qosClass}')" = Guaranteed ] || fail "the pod lost its Guaranteed QoS class"
[ "$(k -n ml exec strict -c app -- cat /warpspan/libwarpspan.so /scratch/ok | tr '\n' ' ')" = "stub ready " ] || fail "strict pod: library or its own volume missing"
[ "$(envof ml strict app OTEL_SERVICE_NAME)" = strict-svc ] || fail "service name from the annotation"
[ "$(k -n ml get pod strict -o jsonpath='{.metadata.annotations.note}')" = kept ] || fail "the pod's own annotation was lost"

[ -z "$(init ml plain)" ] || fail "an unlabelled pod was changed"
# No container asks for a GPU: a namespace label alone doesn't touch the pod.
[ -z "$(init team in-labelled-namespace)" ] || fail "a pod without a GPU was changed because of its namespace's label"
[ -z "$(init team opted-out)" ] || fail "a pod labelled inject=false was changed"

pod=$(k -n ml get pod -l run=recommender -o jsonpath='{.items[0].metadata.name}')
[ "$(envof ml "$pod" gpu OTEL_SERVICE_NAME)" = recommender ] || fail "service name from the Deployment: $(envof ml "$pod" gpu OTEL_SERVICE_NAME)"
[ -z "$(envof ml "$pod" sidecar CUDA_INJECTION64_PATH)" ] || fail "a container the annotation didn't name was changed"

echo "PASS: webhook injects labelled pods and leaves the others alone"
