# Cluster node resource alerts

Find the affected `node_id` in the [alert rules](../../monitoring/prometheus/alerts.yml). Check the last successful scrape and compare the affected node with its peers. Record the workload and any recent job starts before escalating.

| Alert                     | Trigger                            | First check                                                                                                        |
| ------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| ClusterNodeHighMemory     | Memory above 85% for 10 minutes    | Compare resident memory growth with job count and available memory.                                                |
| ClusterNodeCriticalMemory | Memory above 95% for 5 minutes     | Escalate to the node owner immediately. Look for killed workers, swap growth and incomplete writes.                |
| ClusterNodeHighDisk       | Disk above 90% for 10 minutes      | Identify the affected filesystem, free bytes and inode usage. Check for write failures and growing logs.           |
| ClusterNodeHighGPUMemory  | GPU memory above 90% for 5 minutes | Match device allocations to assigned workers. Check allocation errors and whether completed tasks released memory. |

Keep active jobs, checkpoints and databases intact. Give the scheduler owner the node, affected job IDs, peak readings and time range so they can decide whether to defer new work. For persistent GPU stalls, see [GPU diagnostics](../../ai-service/docs/runbooks/CLUSTER_GPU_STUCK.md).

Confirm that samples are fresh, usage has fallen below the trigger and affected jobs are progressing. If any writer was interrupted, have its owner verify the saved output before reuse.
