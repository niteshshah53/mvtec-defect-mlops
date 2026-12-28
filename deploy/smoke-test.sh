#!/usr/bin/env bash
# Deploys to the current Kubernetes cluster and replaces all pods under load.
# The image defect-api:local (target "release") must already be on the cluster nodes.
set -euo pipefail
cd "$(dirname "$0")"

kubectl apply -f k8s/namespace.yaml
if ! kubectl -n defect-detection get secret defect-api >/dev/null 2>&1; then
  kubectl -n defect-detection create secret generic defect-api \
    --from-literal=api-key="$(openssl rand -hex 24)"
fi
api_key=$(kubectl -n defect-detection get secret defect-api \
  -o jsonpath='{.data.api-key}' | base64 -d)
kubectl apply -k k8s
kubectl -n defect-detection rollout status deployment/defect-api --timeout=180s

echo "Waiting for the second pod from the autoscaler"
for _ in $(seq 60); do
  ready=$(kubectl -n defect-detection get deployment defect-api \
    -o jsonpath='{.status.readyReplicas}')
  [ "${ready:-0}" -ge 2 ] && break
  sleep 2
done
[ "${ready:-0}" -ge 2 ]

kubectl delete pod smoke-client --ignore-not-found
kubectl run smoke-client --image=defect-api:local --restart=Never \
  --env=API_KEY="$api_key" --command -- python -c "$(cat smoke_client.py)" 45
kubectl wait --for=condition=Ready pod/smoke-client --timeout=60s
kubectl -n defect-detection rollout restart deployment/defect-api
kubectl -n defect-detection rollout status deployment/defect-api --timeout=180s

phase=Running
for _ in $(seq 60); do
  phase=$(kubectl get pod smoke-client -o jsonpath='{.status.phase}')
  [ "$phase" = Running ] || break
  sleep 2
done
kubectl logs smoke-client
kubectl delete pod smoke-client
[ "$phase" = Succeeded ]
