# Model Distribution Troubleshooting Runbook

This runbook covers diagnosis and resolution of model distribution failures in the RingRift AI training cluster.

**Created**: December 28, 2025
**Version**: 1.0
**Severity**: High

---

## Overview

Model distribution issues prevent trained models from being used for:

- GPU selfplay on cluster nodes
- Model evaluation and gauntlet
- Production inference

Common issues include:

- Symlink configuration errors
- Transport failures (SSH/rsync/HTTP)
- Checksum mismatches
- Model format incompatibilities

---

## Detection Methods

### Method 1: Distribution Daemon Health

```bash
# Is the daemon running?
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.daemons.model_distribution'

# What failed?
grep -i "distribution" logs/master_loop.log | tail -30
```

### Method 2: Check Model Availability

```bash
# Check if model exists on coordinator
ls -la models/canonical_hex8_2p.pth

# Check symlinks
ls -la models/ringrift_best_hex8_2p.pth

# Verify symlink target
readlink models/ringrift_best_hex8_2p.pth
```

### Method 3: Cluster-Wide Check

```bash
# Check model on remote nodes
for node in nebius-h100-1 runpod-a100-1 vast-12345; do
  echo "=== $node ==="
  ssh -i ~/.ssh/id_cluster ubuntu@$(get_node_ip $node) \
    "ls -la ~/ringrift/ai-service/models/ringrift_best_hex8_2p.pth" 2>/dev/null || echo "MISSING"
done
```

---

## Common Issues

### Issue 1: Missing Symlinks

**Symptom**: Model file exists but `ringrift_best_*` symlink is missing.

**Impact**: Selfplay uses wrong model or falls back to heuristic.

**Diagnosis**:

```bash
# List all canonical models without symlinks
for model in models/canonical_*.pth; do
  name=$(basename "$model" .pth | sed 's/canonical_//')
  symlink="models/ringrift_best_${name}.pth"
  if [ ! -L "$symlink" ]; then
    echo "MISSING SYMLINK: $symlink -> $model"
  fi
done
```

**Resolution**:

```bash
# Create missing symlinks
for model in models/canonical_*.pth; do
  name=$(basename "$model" .pth | sed 's/canonical_//')
  symlink="models/ringrift_best_${name}.pth"
  if [ ! -L "$symlink" ]; then
    ln -sf "$(basename $model)" "$symlink"
    echo "Created: $symlink"
  fi
done
```

---

### Issue 2: Stale Symlinks

**Symptom**: Symlink points to non-existent file.

**Diagnosis**:

```bash
# Find broken symlinks
find models -type l ! -exec test -e {} \; -print
```

**Resolution**:

```bash
# Point the links at the canonical models again (a broken link is replaced)
for model in models/canonical_*.pth; do
  name=$(basename "$model" .pth | sed 's/canonical_//')
  ln -sf "$(basename $model)" "models/ringrift_best_${name}.pth"
done
```

Don't delete all broken links under `models/`: links to an external drive also look broken while it isn't mounted.

---

### Issue 3: Transport Failures

**Symptom**: Model distribution daemon logs show transfer errors.

**Diagnosis**:

```bash
# Check distribution logs
grep -i "transfer\|failed\|error" logs/master_loop.log | tail -50

# Can the node be reached?
ssh -o ConnectTimeout=5 -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "echo OK"
```

**Resolution**:

```bash
# Show what would be sent to one node, then send it
python scripts/sync_models.py --distribute --host nebius-h100-1 --dry-run
python scripts/sync_models.py --distribute --host nebius-h100-1
```

---

### Issue 4: Checksum Mismatch

**Symptom**: Model distributed but checksum verification fails.

**Diagnosis**:

```bash
# Get local checksum
sha256sum models/canonical_hex8_2p.pth

# Compare with remote
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} \
  "sha256sum ~/ringrift/ai-service/models/canonical_hex8_2p.pth"
```

**Resolution**:

```bash
# Re-sync with verification
rsync -avz --checksum \
  -e "ssh -i ~/.ssh/id_cluster" \
  models/canonical_hex8_2p.pth \
  ubuntu@${NODE_IP}:~/ringrift/ai-service/models/

# Verify after sync
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} \
  "sha256sum ~/ringrift/ai-service/models/canonical_hex8_2p.pth"
```

---

### Issue 5: Model Format Incompatibility

**Symptom**: Model loads on some nodes but fails on others.

**Diagnosis**:

```bash
# Check PyTorch version mismatch
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} \
  "python3 -c 'import torch; print(torch.__version__)'"

# Check if model uses unavailable features
python3 -c "
import torch
ckpt = torch.load('models/canonical_hex8_2p.pth', map_location='cpu')
print(f'Keys: {list(ckpt.keys())}')
print(f'PyTorch version saved: {ckpt.get(\"_versioning_metadata\", {}).get(\"torch_version\", \"unknown\")}')
"
```

**Resolution**:

Update PyTorch on the node that can't load the model. Don't save the canonical model again in an older format, as an older
version of this page did: that overwrites the file directly, and an interrupted save destroys it.

---

## Distribution Flow

### Normal Distribution Flow

```
TRAINING_COMPLETED event
    ↓
EvaluationDaemon (runs gauntlet)
    ↓
PROMOTION_CANDIDATE event
    ↓
AutoPromotionDaemon (checks thresholds)
    ↓
MODEL_PROMOTED event
    ↓
UnifiedDistributionDaemon
    ↓ (parallel distribution to nodes)
MODEL_DISTRIBUTION_COMPLETE event
```

### Manual Distribution

```bash
# Show what would be sent, then send this computer's models to all hosts
python scripts/sync_models.py --distribute --dry-run
python scripts/sync_models.py --distribute
```

---

## Verification

### Verify Distribution

```bash
# Which models are on which host?
python scripts/sync_models.py --discover
```

### Verify Model Loads

```bash
# Test model loading on remote node
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "
cd ~/ringrift/ai-service
python3 -c '
import torch
model = torch.load(\"models/ringrift_best_hex8_2p.pth\", map_location=\"cpu\")
print(f\"Model loaded: {type(model)}\")
print(f\"Keys: {list(model.keys())[:5]}\")
'
"
```

---

## Prevention

- After a manual change of a canonical model, renew its `ringrift_best_*` link, see [Issue 2](#issue-2-stale-symlinks).
- Look at the state of the daemon `model_distribution` now and then, see
  [Method 1](#method-1-distribution-daemon-health).

---

## Related Documentation

- [CLUSTER_SYNCHRONIZATION.md](CLUSTER_SYNCHRONIZATION.md) - Data sync
- [MODEL_PROMOTION_WORKFLOW.md](MODEL_PROMOTION_WORKFLOW.md) - Promotion process
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - General debugging
