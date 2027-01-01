import { RulesBackendFacade } from '../../src/server/game/RulesBackendFacade';
import { computeProgressSnapshot, hashGameState } from '../../src/shared/engine/core';
import * as envFlags from '../../src/shared/utils/envFlags';
import * as parity from '../../src/server/utils/rulesParityMetrics';
import { createTestGameState } from '../utils/fixtures';

describe('RulesBackendFacade', () => {
  const move = {
    type: 'move_stack' as const,
    player: 1,
    from: { x: 0, y: 0 },
    to: { x: 1, y: 0 },
    thinkTime: 0,
  };

  function makeFakeEngine() {
    return {
      getGameState: jest.fn(),
      runningHumanClock: jest.fn(),
      makeMove: jest.fn(),
      makeMoveById: jest.fn(),
      getValidMoves: jest.fn(),
    };
  }

  function makeFakePythonClient() {
    return {
      evaluateMove: jest.fn(),
    };
  }

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('checks the active clock before asking Python to validate either move format', async () => {
    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const engine = makeFakeEngine();
    engine.runningHumanClock.mockReturnValue({ playerNumber: 1, timeRemaining: 0 });
    const python = makeFakePythonClient();
    const facade = new RulesBackendFacade(engine, python);
    const move = { type: 'place_ring' as const, player: 1, to: { x: 0, y: 0 }, thinkTime: 0 };
    const expired = { success: false, error: expect.stringMatching(/clock/i) };
    expect(await facade.applyMove(move)).toMatchObject(expired);
    expect(await facade.applyMoveById(1, 'place')).toMatchObject(expired);
    expect(python.evaluateMove).not.toHaveBeenCalled();
    expect(engine.makeMove).not.toHaveBeenCalled();
    expect(engine.makeMoveById).not.toHaveBeenCalled();
  });

  it('uses TS GameEngine only in ts mode', async () => {
    const engine = makeFakeEngine();
    const pythonClient = makeFakePythonClient();

    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('ts');
    const logSpy = jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const tsResult = { success: true, gameState: createTestGameState({ id: 'after' }) };
    engine.makeMove.mockResolvedValue(tsResult);

    const facade = new RulesBackendFacade(engine, pythonClient);

    const result = await facade.applyMove(move);

    expect(engine.makeMove).toHaveBeenCalledTimes(1);
    expect(engine.makeMove).toHaveBeenCalledWith(move);
    expect(pythonClient.evaluateMove).not.toHaveBeenCalled();
    expect(logSpy).not.toHaveBeenCalled();
    expect(result).toBe(tsResult);
  });

  it('uses Python as validation gate and TS GameEngine for state in python mode when move is valid', async () => {
    const engine = makeFakeEngine();
    const pythonClient = makeFakePythonClient();

    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const logSpy = jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    engine.getGameState.mockReturnValue(beforeState);

    const tsAfter = createTestGameState();
    const tsResult = { success: true, gameState: tsAfter };
    engine.makeMove.mockResolvedValue(tsResult);

    const tsHash = hashGameState(tsAfter);
    const tsProgress = computeProgressSnapshot(tsAfter);
    const tsS = tsProgress.S;
    const tsStatus = tsAfter.gameStatus;

    pythonClient.evaluateMove.mockResolvedValue({
      valid: true,
      validationError: undefined,
      nextState: tsAfter,
      stateHash: tsHash,
      sInvariant: tsS,
      gameStatus: tsStatus,
    });

    const facade = new RulesBackendFacade(engine, pythonClient);

    const result = await facade.applyMove(move);

    expect(pythonClient.evaluateMove).toHaveBeenCalledTimes(1);
    expect(pythonClient.evaluateMove).toHaveBeenCalledWith(
      beforeState,
      expect.objectContaining({
        type: 'move_stack',
        player: 1,
      })
    );
    // Python validates first, then the TS GameEngine applies the move exactly once
    // so stateful engines are never mutated twice by the same move.
    expect(engine.makeMove).toHaveBeenCalledTimes(1);
    expect(engine.makeMove).toHaveBeenCalledWith(move);
    expect(result).toBe(tsResult);
    expect(logSpy).not.toHaveBeenCalled();
  });

  it('returns an invalid result without mutating TS state when Python rejects the move in python mode', async () => {
    const engine = makeFakeEngine();
    const pythonClient = makeFakePythonClient();

    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const logSpy = jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    engine.getGameState.mockReturnValue(beforeState);

    pythonClient.evaluateMove.mockResolvedValue({
      valid: false,
      validationError: 'Move not found in legal_moves',
      nextState: undefined,
      stateHash: undefined,
      sInvariant: undefined,
      gameStatus: beforeState.gameStatus,
    });

    const facade = new RulesBackendFacade(engine, pythonClient);

    const result = await facade.applyMove(move);

    expect(result.success).toBe(false);
    expect(result.error).toContain('Move not found in legal_moves');
    expect(engine.makeMove).not.toHaveBeenCalled();
    expect(logSpy).not.toHaveBeenCalled();
  });

  it('falls back to TS GameEngine and logs backend_fallback when Python evaluateMove throws in python mode', async () => {
    const engine = makeFakeEngine();
    const pythonClient = makeFakePythonClient();

    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const logSpy = jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    engine.getGameState.mockReturnValue(beforeState);

    const tsResult = { success: true, gameState: createTestGameState() };
    engine.makeMove.mockResolvedValue(tsResult);

    const error = new Error('py-fail');
    pythonClient.evaluateMove.mockRejectedValue(error);

    const facade = new RulesBackendFacade(engine, pythonClient);

    const result = await facade.applyMove(move);

    expect(result).toBe(tsResult);
    expect(engine.makeMove).toHaveBeenCalledTimes(1);
    expect(pythonClient.evaluateMove).toHaveBeenCalledTimes(1);

    expect(logSpy).toHaveBeenCalledWith(
      'backend_fallback',
      expect.objectContaining({
        note: expect.stringContaining('RINGRIFT_RULES_MODE=python'),
        error: expect.stringContaining('py-fail'),
      })
    );
  });

  // Note: Shadow mode has been removed (FSM is now canonical).
  // The previous test 'applyMoveById uses TS engine and calls Python in shadow mode...' was deleted.

  it('applyMoveById uses Python as validation gate in python mode before applying TS move', async () => {
    const engine = makeFakeEngine();
    const pythonClient = makeFakePythonClient();

    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const logSpy = jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    engine.getGameState.mockReturnValue(beforeState);

    const candidateMove = {
      id: 'm1',
      type: 'process_line',
      player: 1,
      timestamp: new Date(),
      moveNumber: 1,
      thinkTime: 0,
      to: { x: 1, y: 0 },
    };
    engine.getValidMoves.mockReturnValue([candidateMove]);

    const tsAfter = createTestGameState();
    const tsResult = { success: true, gameState: tsAfter };
    engine.makeMoveById.mockResolvedValue(tsResult);

    const tsHash = hashGameState(tsAfter);
    const tsProgress = computeProgressSnapshot(tsAfter);
    const tsS = tsProgress.S;
    const tsStatus = tsAfter.gameStatus;

    pythonClient.evaluateMove.mockResolvedValue({
      valid: true,
      validationError: undefined,
      nextState: tsAfter,
      stateHash: tsHash,
      sInvariant: tsS,
      gameStatus: tsStatus,
    });

    const facade = new RulesBackendFacade(engine, pythonClient);

    const result = await facade.applyMoveById(1, 'm1');

    expect(pythonClient.evaluateMove).toHaveBeenCalledTimes(1);
    expect(pythonClient.evaluateMove).toHaveBeenCalledWith(beforeState, candidateMove);
    expect(engine.makeMoveById).toHaveBeenCalledTimes(1);
    expect(engine.makeMoveById).toHaveBeenCalledWith(1, 'm1');
    expect(result).toBe(tsResult);
    expect(logSpy).not.toHaveBeenCalled();
  });

  it('records rules parity mismatches under the runtime_python_mode suite in python mode', async () => {
    const engine = makeFakeEngine();
    const pythonClient = makeFakePythonClient();

    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const metricsSpy = jest.spyOn(parity, 'recordRulesParityMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    engine.getGameState.mockReturnValue(beforeState);

    const tsAfter = createTestGameState();
    const tsResult = { success: true, gameState: tsAfter };
    engine.makeMove.mockResolvedValue(tsResult);

    const tsHash = hashGameState(tsAfter);
    const tsProgress = computeProgressSnapshot(tsAfter);
    const tsS = tsProgress.S;
    const tsStatus = tsAfter.gameStatus;

    // Intentionally introduce a hash mismatch while keeping other fields aligned.
    pythonClient.evaluateMove.mockResolvedValue({
      valid: true,
      validationError: undefined,
      nextState: tsAfter,
      stateHash: `${tsHash}-mismatch`,
      sInvariant: tsS,
      gameStatus: tsStatus,
    });

    const facade = new RulesBackendFacade(engine, pythonClient);

    const result = await facade.applyMove(move);

    expect(result).toBe(tsResult);
    expect(engine.makeMove).toHaveBeenCalled();
    expect(pythonClient.evaluateMove).toHaveBeenCalled();

    expect(metricsSpy).toHaveBeenCalledWith({
      mismatchType: 'hash',
      suite: 'runtime_python_mode',
    });
  });

  // Note: Shadow mode has been removed (FSM is now canonical).
  // The previous test 'records rules parity mismatches under runtime_shadow suite...' was deleted.
});
