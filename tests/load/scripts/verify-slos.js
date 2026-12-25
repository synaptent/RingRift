#!/usr/bin/env node

/**
 * RingRift SLO Verification Framework
 * 
 * Validates all Service Level Objectives from load test results.
 * Reads k6 JSON output and compares metrics against SLO definitions.
 * 
 * Usage:
 *   node verify-slos.js <results.json> [console|json|markdown] [--env staging|production]
 * 
 * Examples:
 *   node verify-slos.js results/baseline_staging_20251207.json
 *   node verify-slos.js results/baseline_staging_20251207.json json
 *   node verify-slos.js results/baseline_staging_20251207.json markdown --env production
 * 
 * An SLO without data is reported as "not measured", never as passed.
 *
 * Exit codes:
 *   0 - No SLO breached (some may not have been measured)
 *   1 - One or more SLOs breached, or nothing was measured
 *   2 - Error (file not found, parse error, etc.)
 */

const fs = require('fs');
const path = require('path');

// Load SLO definitions
const sloPath = path.join(__dirname, '../configs/slo-definitions.json');
let sloConfig;

try {
  sloConfig = JSON.parse(fs.readFileSync(sloPath, 'utf8'));
} catch (error) {
  console.error(`Error loading SLO definitions from ${sloPath}:`, error.message);
  process.exit(2);
}

// Parse command line arguments
const args = process.argv.slice(2);
const resultsFile = args[0];
const outputFormat = args.find(a => ['console', 'json', 'markdown'].includes(a)) || 'console';
const envArg = args.find(a => a.startsWith('--env'));
const environment = envArg ? args[args.indexOf(envArg) + 1] : 'staging';

if (!resultsFile || args.includes('--help') || args.includes('-h')) {
  console.log(`
RingRift SLO Verification Framework

Usage:
  node verify-slos.js <results.json> [format] [--env environment]

Arguments:
  results.json    Path to k6 JSON output file
  format          Output format: console (default), json, markdown
  --env           Environment: staging (default), production

Examples:
  node verify-slos.js results/baseline_staging_20251207.json
  node verify-slos.js results/baseline_staging_20251207.json json
  node verify-slos.js results/baseline_staging_20251207.json markdown --env production
`);
  process.exit(resultsFile ? 0 : 2);
}

if (!fs.existsSync(resultsFile)) {
  console.error(`Error: Results file not found: ${resultsFile}`);
  process.exit(2);
}

/**
 * Read and parse k6 JSON results (newline-delimited JSON or standard JSON)
 */
function parseResults(filePath) {
  const content = fs.readFileSync(filePath, 'utf8');
  const lines = content.split('\n').filter(line => line.trim());
  
  // Try parsing as newline-delimited JSON (k6 default output)
  const results = [];
  let parseErrors = 0;
  
  for (const line of lines) {
    try {
      const parsed = JSON.parse(line);
      results.push(parsed);
    } catch {
      parseErrors++;
    }
  }
  
  // If too many parse errors, try as single JSON object
  if (parseErrors > lines.length / 2) {
    try {
      return [JSON.parse(content)];
    } catch (error) {
      console.error('Error parsing results file:', error.message);
      process.exit(2);
    }
  }
  
  return results;
}

/**
 * Extract metrics from k6 results
 */
function extractMetrics(results) {
  const metrics = {
    latencies: [],
    failed_requests: 0,
    total_requests: 0,
    max_vus: 0,
    ws_connecting_times: [],
    move_latencies: [],
    game_creation_times: [],
    ai_response_times: [],
    server_processing_times: [],
    contract_failures: null,
    lifecycle_mismatches: null,
    stalled_moves: null,
    moves_attempted: null,
    ws_connection_successes: 0,
    ws_connection_attempts: 0,
    concurrent_games_max: null,
    true_errors_total: 0,
    auth_token_expired_total: 0,
    rate_limit_hit_total: 0,
    has_true_errors_metric: false,
    has_auth_expired_metric: false,
    has_rate_limit_metric: false
  };
  let activeGames = 0;

  for (const entry of results) {
    // Handle k6 Point metrics
    if (entry.type === 'Point') {
      const { metric, data } = entry;
      const value = data?.value;
      
      if (value === undefined) continue;
      
      switch (metric) {
        case 'http_req_duration':
          metrics.latencies.push(value);
          metrics.total_requests++;
          break;
        case 'http_req_failed':
          if (value === 1) metrics.failed_requests++;
          break;
        case 'vus':
          if (value > metrics.max_vus) metrics.max_vus = value;
          break;
        case 'ws_connecting':
          metrics.ws_connecting_times.push(value);
          break;
        case 'move_latency':
        case 'ws_move_rtt_ms':
          metrics.move_latencies.push(value);
          break;
        case 'game_creation_time':
        case 'game_creation_latency_ms':
          metrics.game_creation_times.push(value);
          break;
        case 'ai_response_time':
        case 'ai_move_latency_ms':
          metrics.ai_response_times.push(value);
          break;
        case 'server_processing_latency':
        case 'turn_processing_latency_ms':
          metrics.server_processing_times.push(value);
          break;
        case 'contract_failures_total':
          metrics.contract_failures = (metrics.contract_failures ?? 0) + value;
          break;
        case 'id_lifecycle_mismatches_total':
          metrics.lifecycle_mismatches = (metrics.lifecycle_mismatches ?? 0) + value;
          break;
        case 'stalled_moves_total':
        case 'ws_move_stalled_total':
          metrics.stalled_moves = (metrics.stalled_moves ?? 0) + value;
          break;
        case 'moves_attempted_total':
        case 'ws_moves_attempted_total':
          metrics.moves_attempted = (metrics.moves_attempted ?? 0) + value;
          break;
        case 'true_errors_total':
          metrics.true_errors_total += value;
          metrics.has_true_errors_metric = true;
          break;
        case 'auth_token_expired_total':
          metrics.auth_token_expired_total += value;
          metrics.has_auth_expired_metric = true;
          break;
        case 'rate_limit_hit_total':
          metrics.rate_limit_hit_total += value;
          metrics.has_rate_limit_metric = true;
          break;
        case 'concurrent_active_games':
        case 'concurrent_games':
          // The load tests report +1 when a game starts and -1 when it ends.
          activeGames += value;
          metrics.concurrent_games_max = Math.max(metrics.concurrent_games_max ?? 0, activeGames);
          break;
        case 'websocket_connection_success_rate':
        case 'ws_connection_success_rate':
          if (value === 1) metrics.ws_connection_successes++;
          metrics.ws_connection_attempts++;
          break;
      }
    }
    
    // Handle k6 summary format (from handleSummary)
    if (entry.metrics) {
      const m = entry.metrics;
      
      if (m.http_req_duration?.values) {
        const v = m.http_req_duration.values;
        // Store percentiles directly if available
        metrics.http_req_duration_p95 = v['p(95)'];
        metrics.http_req_duration_p99 = v['p(99)'];
      }
      
      if (m.http_req_failed?.values) {
        metrics.http_req_failed_rate = m.http_req_failed.values.rate;
      }
      
      if (m.vus?.values) {
        metrics.max_vus = Math.max(metrics.max_vus, m.vus.values.max || 0);
      }

      if (m.true_errors_total?.values && metrics.true_errors_total === 0) {
        metrics.true_errors_total = m.true_errors_total.values.count || 0;
        metrics.has_true_errors_metric = true;
      }

      if (m.auth_token_expired_total?.values && metrics.auth_token_expired_total === 0) {
        metrics.auth_token_expired_total = m.auth_token_expired_total.values.count || 0;
        metrics.has_auth_expired_metric = true;
      }

      if (m.rate_limit_hit_total?.values && metrics.rate_limit_hit_total === 0) {
        metrics.rate_limit_hit_total = m.rate_limit_hit_total.values.count || 0;
        metrics.has_rate_limit_metric = true;
      }
    }
  }

  return metrics;
}

/**
 * Calculate percentile value from sorted array
 */
function percentile(arr, p) {
  if (!arr || arr.length === 0) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = Math.floor(sorted.length * p);
  return sorted[Math.min(idx, sorted.length - 1)] || 0;
}

/**
 * Get SLO target with environment overrides applied
 */
function getTarget(sloKey, env) {
  const baseSlo = sloConfig.slos[sloKey];
  if (!baseSlo) return null;
  
  const override = sloConfig.environments[env]?.overrides?.[sloKey];
  return override?.target !== undefined ? override.target : baseSlo.target;
}

/**
 * Verify each SLO against extracted metrics
 */
function verifySLOs(metrics, env) {
  const results = {};
  const slos = sloConfig.slos;

  // Availability (inverse of filtered error rate when available)
  const rawErrorRate = metrics.total_requests > 0
    ? (metrics.failed_requests / metrics.total_requests) * 100
    : 0;
  const trueErrorRate = metrics.total_requests > 0
    ? (metrics.true_errors_total / metrics.total_requests) * 100
    : 0;
  const hasErrorClassification =
    metrics.has_true_errors_metric ||
    metrics.has_auth_expired_metric ||
    metrics.has_rate_limit_metric;
  const effectiveErrorRate = hasErrorClassification ? trueErrorRate : rawErrorRate;
  const availability = 100 - effectiveErrorRate;
  const errorRateNote = metrics.total_requests === 0
    ? 'No request data collected'
    : hasErrorClassification
      ? `raw http_req_failed: ${rawErrorRate.toFixed(3)}%`
      : 'true_errors_total not reported; using http_req_failed';
  const availabilityTarget = getTarget('availability', env);

  results.availability = {
    name: slos.availability.name,
    target: availabilityTarget,
    actual: parseFloat(availability.toFixed(3)),
    unit: slos.availability.unit,
    passed: availability >= availabilityTarget,
    priority: slos.availability.priority,
    note: errorRateNote
  };

  // API Latency p95
  const apiP95 = metrics.http_req_duration_p95 || percentile(metrics.latencies, 0.95);
  const apiP95Target = getTarget('latency_api_p95', env);
  results.latency_api_p95 = {
    name: slos.latency_api_p95.name,
    target: apiP95Target,
    actual: Math.round(apiP95),
    unit: slos.latency_api_p95.unit,
    passed: apiP95 <= apiP95Target,
    priority: slos.latency_api_p95.priority
  };

  // API Latency p99
  const apiP99 = metrics.http_req_duration_p99 || percentile(metrics.latencies, 0.99);
  const apiP99Target = getTarget('latency_api_p99', env);
  results.latency_api_p99 = {
    name: slos.latency_api_p99.name,
    target: apiP99Target,
    actual: Math.round(apiP99),
    unit: slos.latency_api_p99.unit,
    passed: apiP99 <= apiP99Target,
    priority: slos.latency_api_p99.priority
  };

  // WebSocket Connect Time p95
  const wsP95 = percentile(metrics.ws_connecting_times, 0.95);
  const wsConnectTarget = getTarget('latency_websocket_connect', env);
  results.latency_websocket_connect = {
    name: slos.latency_websocket_connect.name,
    target: wsConnectTarget,
    actual: Math.round(wsP95),
    unit: slos.latency_websocket_connect.unit,
    passed: wsP95 <= wsConnectTarget,
    priority: slos.latency_websocket_connect.priority,
    note: metrics.ws_connecting_times.length === 0 ? 'No WebSocket data collected' : null
  };

  // Move Latency p95
  const moveP95 = percentile(metrics.move_latencies, 0.95);
  const moveTarget = getTarget('latency_move_e2e', env);
  results.latency_move_e2e = {
    name: slos.latency_move_e2e.name,
    target: moveTarget,
    actual: Math.round(moveP95),
    unit: slos.latency_move_e2e.unit,
    passed: moveP95 <= moveTarget,
    priority: slos.latency_move_e2e.priority,
    note: metrics.move_latencies.length === 0 ? 'No move data collected' : null
  };

  // Server Processing Latency p95
  const serverP95 = percentile(metrics.server_processing_times, 0.95);
  const serverTarget = getTarget('latency_move_server', env);
  results.latency_move_server = {
    name: slos.latency_move_server.name,
    target: serverTarget,
    actual: Math.round(serverP95),
    unit: slos.latency_move_server.unit,
    passed: serverP95 <= serverTarget,
    priority: slos.latency_move_server.priority,
    note: metrics.server_processing_times.length === 0 ? 'No server processing data collected' : null
  };

  // AI Response Time p95
  const aiP95 = percentile(metrics.ai_response_times, 0.95);
  const aiTarget = getTarget('latency_ai_response', env);
  results.latency_ai_response = {
    name: slos.latency_ai_response.name,
    target: aiTarget,
    actual: Math.round(aiP95),
    unit: slos.latency_ai_response.unit,
    passed: aiP95 <= aiTarget,
    priority: slos.latency_ai_response.priority,
    note: metrics.ai_response_times.length === 0 ? 'No AI data collected' : null
  };

  // Game Creation Time p95
  const gameCreateP95 = percentile(metrics.game_creation_times, 0.95);
  const gameCreateTarget = getTarget('latency_game_creation', env);
  results.latency_game_creation = {
    name: slos.latency_game_creation.name,
    target: gameCreateTarget,
    actual: Math.round(gameCreateP95),
    unit: slos.latency_game_creation.unit,
    passed: gameCreateP95 <= gameCreateTarget,
    priority: slos.latency_game_creation.priority,
    note: metrics.game_creation_times.length === 0 ? 'No game creation data collected' : null
  };

  // Error Rate
  const errorRateTarget = getTarget('error_rate', env);
  results.error_rate = {
    name: slos.error_rate.name,
    target: errorRateTarget,
    actual: parseFloat(effectiveErrorRate.toFixed(3)),
    unit: slos.error_rate.unit,
    passed: effectiveErrorRate <= errorRateTarget,
    priority: slos.error_rate.priority,
    note: errorRateNote
  };

  // True Error Rate (excludes auth and rate-limit noise)
  const trueErrorRateTarget = getTarget('true_error_rate', env);
  results.true_error_rate = {
    name: slos.true_error_rate.name,
    target: trueErrorRateTarget,
    actual: parseFloat(trueErrorRate.toFixed(3)),
    unit: slos.true_error_rate.unit,
    passed: trueErrorRate <= trueErrorRateTarget,
    priority: slos.true_error_rate.priority,
    note: metrics.total_requests === 0
      ? 'No request data collected'
      : !metrics.has_true_errors_metric
        ? 'true_errors_total not reported; ensure scenarios emit classification counters'
        : null
  };

  // Concurrent Games Capacity
  const gamesTarget = getTarget('concurrent_games', env);
  results.concurrent_games = {
    name: slos.concurrent_games.name,
    target: gamesTarget,
    actual: metrics.concurrent_games_max,
    unit: slos.concurrent_games.unit,
    passed: metrics.concurrent_games_max >= gamesTarget,
    priority: slos.concurrent_games.priority,
    note: metrics.concurrent_games_max === null ? 'No concurrent games data collected' : null
  };

  // Concurrent Players Capacity
  const playersTarget = getTarget('concurrent_players', env);
  results.concurrent_players = {
    name: slos.concurrent_players.name,
    target: playersTarget,
    actual: metrics.max_vus,
    unit: slos.concurrent_players.unit,
    passed: metrics.max_vus >= playersTarget,
    priority: slos.concurrent_players.priority,
    note: metrics.max_vus === 0 ? 'No VU data collected' : null
  };

  // Contract Failures (must be 0)
  const contractTarget = getTarget('contract_failures', env);
  results.contract_failures = {
    name: slos.contract_failures.name,
    target: contractTarget,
    actual: metrics.contract_failures,
    unit: slos.contract_failures.unit,
    passed: metrics.contract_failures <= contractTarget,
    priority: slos.contract_failures.priority
  };

  // Lifecycle Mismatches (must be 0)
  const lifecycleTarget = getTarget('lifecycle_mismatches', env);
  results.lifecycle_mismatches = {
    name: slos.lifecycle_mismatches.name,
    target: lifecycleTarget,
    actual: metrics.lifecycle_mismatches,
    unit: slos.lifecycle_mismatches.unit,
    passed: metrics.lifecycle_mismatches <= lifecycleTarget,
    priority: slos.lifecycle_mismatches.priority
  };

  // Move Stall Rate
  // A move that never got an answer has no latency, so count the attempts.
  const totalMoves = metrics.moves_attempted ?? metrics.move_latencies.length;
  const stallRate = totalMoves > 0 
    ? (metrics.stalled_moves / totalMoves) * 100 
    : 0;
  const stallTarget = getTarget('move_stall_rate', env);
  results.move_stall_rate = {
    name: slos.move_stall_rate.name,
    target: stallTarget,
    actual: parseFloat(stallRate.toFixed(3)),
    unit: slos.move_stall_rate.unit,
    passed: stallRate <= stallTarget,
    priority: slos.move_stall_rate.priority,
    note: totalMoves === 0
      ? 'No move data collected'
      : metrics.stalled_moves === null
        ? 'Stalled moves not reported'
        : null
  };

  // An SLO without data is neither passed nor breached.
  const noRequests = metrics.total_requests === 0;
  const notMeasured = {
    availability: noRequests,
    error_rate: noRequests,
    true_error_rate: noRequests || !metrics.has_true_errors_metric,
    latency_api_p95: noRequests && metrics.http_req_duration_p95 === undefined,
    latency_api_p99: noRequests && metrics.http_req_duration_p99 === undefined,
    latency_websocket_connect: metrics.ws_connecting_times.length === 0,
    latency_move_e2e: metrics.move_latencies.length === 0,
    latency_move_server: metrics.server_processing_times.length === 0,
    latency_ai_response: metrics.ai_response_times.length === 0,
    latency_game_creation: metrics.game_creation_times.length === 0,
    concurrent_games: metrics.concurrent_games_max === null,
    concurrent_players: metrics.max_vus === 0,
    contract_failures: metrics.contract_failures === null,
    lifecycle_mismatches: metrics.lifecycle_mismatches === null,
    move_stall_rate: totalMoves === 0 || metrics.stalled_moves === null
  };
  for (const [key, result] of Object.entries(results)) {
    if (notMeasured[key]) {
      Object.assign(result, { status: 'not_measured', actual: null, passed: false });
      result.note = result.note || 'No data collected';
    } else {
      result.status = result.passed ? 'passed' : 'breached';
    }
  }

  return results;
}

const statusIcons = { passed: '✅', breached: '❌', not_measured: '➖' };

/**
 * Format console output
 */
function formatConsole(results, env) {
  const passed = Object.values(results).filter(r => r.passed).length;
  const total = Object.keys(results).length;
  const criticalBreaches = Object.values(results).filter(
    r => r.priority === 'critical' && r.status === 'breached'
  );
  const highBreaches = Object.values(results).filter(
    r => r.priority === 'high' && r.status === 'breached'
  );
  const notMeasured = Object.values(results).filter(r => r.status === 'not_measured').length;
  
  const statusIcon = criticalBreaches.length > 0 ? '❌' : 
                     highBreaches.length > 0 || notMeasured > 0 ? '⚠️' : '✅';
  const statusMsg = criticalBreaches.length > 0 
    ? `CRITICAL BREACHES: ${criticalBreaches.length}` 
    : highBreaches.length > 0
    ? `HIGH PRIORITY BREACHES: ${highBreaches.length}`
    : notMeasured > 0
    ? `No high-priority breach, ${notMeasured} SLOs not measured`
    : 'All SLOs Met';

  console.log(`
╔═══════════════════════════════════════════════════════════════════════════════╗
║                      RingRift SLO Verification Report                         ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  Environment: ${env.padEnd(12)} Overall: ${passed}/${total} SLOs PASSED                            ║
║  ${statusIcon} ${statusMsg.padEnd(70)} ║
╠═══════════════════════════════════════════════════════════════════════════════╣`);

  // Group by priority
  const priorities = ['critical', 'high', 'medium'];
  
  for (const priority of priorities) {
    const slosInPriority = Object.entries(results).filter(([_, slo]) => slo.priority === priority);
    if (slosInPriority.length === 0) continue;
    
    console.log(`║  [${priority.toUpperCase()}]`.padEnd(80) + '║');
    
    for (const [key, slo] of slosInPriority) {
      const status = statusIcons[slo.status];
      const value = formatValue(slo.actual, slo.unit);
      const target = formatValue(slo.target, slo.unit);
      const note = slo.note ? ` (${slo.note})` : '';
      
      const line = `║  ${status} ${slo.name.padEnd(32)} ${value.padStart(12)} / ${target.padStart(12)}${note}`;
      console.log(line.padEnd(80) + '║');
    }
    console.log('║' + ' '.repeat(79) + '║');
  }

  console.log(`╚═══════════════════════════════════════════════════════════════════════════════╝`);
  
  return passed === total && criticalBreaches.length === 0;
}

/**
 * Format value with unit
 */
function formatValue(value, unit) {
  if (value === null) return 'no data';
  if (unit === 'percent') return `${value}%`;
  if (unit === 'ms') return `${value}ms`;
  if (unit === 'games') return `${value} games`;
  if (unit === 'players') return `${value} players`;
  if (unit === 'count') return `${value}`;
  return `${value} ${unit}`;
}

/**
 * Format JSON output
 */
function formatJSON(results, env, sourceFile) {
  const summary = {
    timestamp: new Date().toISOString(),
    environment: env,
    source_file: sourceFile,
    slo_definitions_version: sloConfig.version,
    overall_passed: Object.values(results).every(r => r.passed),
    passed_count: Object.values(results).filter(r => r.passed).length,
    total_count: Object.keys(results).length,
    breaches_by_priority: {
      critical: Object.values(results).filter(r => r.priority === 'critical' && r.status === 'breached').length,
      high: Object.values(results).filter(r => r.priority === 'high' && r.status === 'breached').length,
      medium: Object.values(results).filter(r => r.priority === 'medium' && r.status === 'breached').length
    },
    not_measured_count: Object.values(results).filter(r => r.status === 'not_measured').length,
    critical_breaches: Object.entries(results)
      .filter(([_, r]) => r.priority === 'critical' && r.status === 'breached')
      .map(([key, r]) => ({ slo: key, ...r })),
    slos: results
  };
  
  console.log(JSON.stringify(summary, null, 2));
  return summary.overall_passed;
}

/**
 * Format Markdown output
 */
function formatMarkdown(results, env) {
  const passed = Object.values(results).filter(r => r.passed).length;
  const total = Object.keys(results).length;
  
  let md = `# SLO Verification Report\n\n`;
  md += `**Date:** ${new Date().toISOString()}\n`;
  md += `**Environment:** ${env}\n`;
  md += `**Overall:** ${passed}/${total} SLOs Passed\n\n`;
  
  // Summary by priority
  const priorities = ['critical', 'high', 'medium'];
  for (const priority of priorities) {
    const breaches = Object.values(results).filter(r => r.priority === priority && r.status === 'breached');
    if (breaches.length > 0) {
      md += `⚠️ **${breaches.length} ${priority.toUpperCase()} breach(es)**\n`;
    }
  }
  md += '\n';
  
  md += `## Detailed Results\n\n`;
  md += `| SLO | Target | Actual | Status | Priority |\n`;
  md += `|-----|--------|--------|--------|----------|\n`;
  
  for (const [key, slo] of Object.entries(results)) {
    const status = { passed: '✅ Pass', breached: '❌ Fail', not_measured: '➖ Not measured' }[slo.status];
    const value = formatValue(slo.actual, slo.unit);
    const target = formatValue(slo.target, slo.unit);
    const note = slo.note ? ` ⚠️` : '';
    md += `| ${slo.name}${note} | ${target} | ${value} | ${status} | ${slo.priority} |\n`;
  }
  
  md += `\n---\n`;
  md += `*Generated by RingRift SLO Verification Framework v${sloConfig.version}*\n`;
  
  console.log(md);
  return passed === total;
}

// Main execution
const rawResults = parseResults(resultsFile);
const metrics = extractMetrics(rawResults);
const sloResults = verifySLOs(metrics, environment);

let allPassed;
switch (outputFormat) {
  case 'json':
    allPassed = formatJSON(sloResults, environment, resultsFile);
    break;
  case 'markdown':
    allPassed = formatMarkdown(sloResults, environment);
    break;
  default:
    allPassed = formatConsole(sloResults, environment);
}

// Write results to file
const outputFile = resultsFile.replace('.json', '_slo_report.json');
const reportData = {
  timestamp: new Date().toISOString(),
  environment: environment,
  source_file: resultsFile,
  slo_definitions_version: sloConfig.version,
  all_passed: allPassed,
  passed_count: Object.values(sloResults).filter(r => r.passed).length,
  not_measured_count: Object.values(sloResults).filter(r => r.status === 'not_measured').length,
  total_count: Object.keys(sloResults).length,
  slos: sloResults
};

try {
  fs.writeFileSync(outputFile, JSON.stringify(reportData, null, 2));
  console.log(`\n📄 SLO report saved to: ${outputFile}`);
} catch (error) {
  console.error(`Warning: Could not write report file: ${error.message}`);
}

const statuses = Object.values(sloResults).map(r => r.status);
const nothingMeasured = statuses.every(status => status === 'not_measured');
process.exit(statuses.includes('breached') || nothingMeasured ? 1 : 0);
