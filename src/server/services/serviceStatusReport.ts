import { logger } from '../utils/logger';
import { getServiceStatusManager, type ServiceStatusManager } from './ServiceStatusManager';

type Publish = ServiceStatusManager['updateServiceStatus'];

// Bind the manager and observation order before any await. Reporting failures
// must not change the outcome of the operation being observed.
export function beginServiceStatusReport(): Publish {
  let publish: Publish;
  try {
    publish = getServiceStatusManager().beginHealthCheck();
  } catch (error) {
    logger.debug('Failed to begin service status report', {
      error: error instanceof Error ? error.message : String(error),
    });
    return () => undefined;
  }

  return (service, status, error, latencyMs) => {
    try {
      publish(service, status, error, latencyMs);
    } catch (failure) {
      logger.debug('Failed to update service status manager', {
        service,
        error: failure instanceof Error ? failure.message : String(failure),
      });
    }
  };
}
