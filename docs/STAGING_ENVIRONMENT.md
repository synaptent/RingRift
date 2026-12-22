# Staging alert guide

Prometheus points here for staging incidents. The [staging operations guide](operations/STAGING_ENVIRONMENT.md) contains the environment setup and procedures. Start by recording the alert time, affected service, deployment revision and any test scenario running at the time.

## Load Testing

Compare the named scenario and concurrency with the [staging load test plan](operations/STAGING_ENVIRONMENT.md#load-testing). Check completed requests, error rates and tail latency against the previous run of the same scenario. A traffic increase during the ramp can explain a change in volume. Check whether errors persist after the ramp before closing the incident.

## Troubleshooting

Check whether the failure affects every endpoint or only AI games. Compare the first failing request with service readiness and dependency errors. Use the [staging troubleshooting steps](operations/STAGING_ENVIRONMENT.md#troubleshooting) for the affected component. Confirm recovery on the original failing path.

### AI Service Not Responding

Distinguish a failed health check from a move request timeout. Correlate backend dependency status with AI service logs over the same interval. Follow the [staging AI checks](operations/STAGING_ENVIRONMENT.md#ai-service-not-responding) and the [AI service outage guide](runbooks/AI_SERVICE_DOWN.md).

### High Latency During Load Tests

Trace a slow request across the backend, database, cache and AI calls. Compare connection pressure and queue growth with [staging latency diagnostics](operations/STAGING_ENVIRONMENT.md#high-latency-during-load-tests). Send the test owner the affected routes and time range before any repeat run.
