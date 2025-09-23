#!/bin/bash
set -e

# DiagnoseME Enhanced Discriminators Emergency Rollback
# Immediately routes 100% traffic to baseline, scales down canary

NS=${NS:-diagnoseme}
TIMESTAMP=$(date -Iseconds)

echo "=== EMERGENCY ROLLBACK INITIATED ==="
echo "Timestamp: $TIMESTAMP"
echo "Namespace: $NS"
echo "Action: Route 100% traffic to baseline, disable enhanced discriminators"

# 1. Immediate traffic shift to baseline (100/0)
echo "Shifting traffic to 100% baseline..."
kubectl -n $NS patch virtualservice diagnoseme-vs --type='json' \
  -p='[
    {"op":"replace","path":"/spec/http/0/route/0/weight","value":100},
    {"op":"replace","path":"/spec/http/0/route/1/weight","value":0}
  ]'

if [ $? -eq 0 ]; then
    echo "✓ Traffic routing updated: 100% baseline, 0% canary"
else
    echo "✗ FAILED to update traffic routing"
    exit 1
fi

# 2. Scale down canary deployment
echo "Scaling down canary deployment..."
kubectl -n $NS scale deploy/diagnoseme-api-canary --replicas=0

if [ $? -eq 0 ]; then
    echo "✓ Canary deployment scaled to 0 replicas"
else
    echo "✗ FAILED to scale down canary"
    exit 1
fi

# 3. Verify baseline is healthy
echo "Verifying baseline deployment health..."
kubectl -n $NS get pods -l app=diagnoseme-api,version=stable --no-headers | grep Running | wc -l
HEALTHY_PODS=$(kubectl -n $NS get pods -l app=diagnoseme-api,version=stable --no-headers | grep Running | wc -l)

if [ $HEALTHY_PODS -gt 0 ]; then
    echo "✓ Baseline deployment healthy: $HEALTHY_PODS pods running"
else
    echo "✗ WARNING: No healthy baseline pods found!"
    exit 1
fi

# 4. Disable enhanced discriminators flag globally
echo "Disabling enhanced discriminators globally..."
kubectl -n $NS patch deployment diagnoseme-api --type='json' \
  -p='[{"op":"replace","path":"/spec/template/spec/containers/0/env/0","value":{"name":"ENHANCED_DISCRIMINATORS","value":"false"}}]'

echo "✓ Enhanced discriminators disabled"

# 5. Wait for rollout to complete
echo "Waiting for rollout to complete..."
kubectl -n $NS rollout status deployment/diagnoseme-api --timeout=120s

# 6. Verify rollback success
echo "Verifying rollback success..."
BASE_URL="https://diagnoseme.example.com"

# Test health endpoint
HEALTH_CHECK=$(curl -s -w "%{http_code}" -o /dev/null "$BASE_URL/health")
if [ "$HEALTH_CHECK" = "200" ]; then
    echo "✓ Health endpoint responding"
else
    echo "✗ Health endpoint failing: $HEALTH_CHECK"
fi

# Test that we're hitting baseline (check response header)
SERVED_BY=$(curl -s -I "$BASE_URL/health" | grep -i "x-served-by" | cut -d' ' -f2 | tr -d '\r')
if [[ "$SERVED_BY" == *"baseline"* ]]; then
    echo "✓ Traffic confirmed routed to baseline"
else
    echo "⚠ Cannot confirm baseline routing (served-by: $SERVED_BY)"
fi

echo ""
echo "=== ROLLBACK COMPLETED ==="
echo "Status: SUCCESS"
echo "Traffic: 100% baseline"
echo "Canary: DISABLED"
echo "Enhanced discriminators: DISABLED"
echo "Timestamp: $(date -Iseconds)"
echo ""
echo "Next steps:"
echo "1. Monitor safety metrics for 15 minutes"
echo "2. Investigate root cause of rollback trigger"
echo "3. Plan remediation and re-deployment"
echo ""