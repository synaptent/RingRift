# Production vs Training

Serving AI moves to players and training new models both live in `ai-service/`. They are started separately, and neither
needs the other to run.

|             | Serving moves                                     | Training                                                      |
| ----------- | ------------------------------------------------- | ------------------------------------------------------------- |
| Purpose     | Answer the game server                            | Produce, evaluate and promote models                          |
| Starts with | `uvicorn app.main:app` (`ai-service/Dockerfile`)  | `ai-service/scripts/minimal_alphazero_loop.py`                |
| Needs       | The model files in `ai-service/models`, read only | A GPU, and storage for games and models                       |
| Set up in   | `docker-compose.production.yml` (`ai-service`)    | [ai-service/scripts/README.md](/ai-service/scripts/README.md) |

The image for serving holds the whole `app/` package, training code included. By default, starting it starts only the web
service. `RINGRIFT_ORCHESTRATION=true` would start coordination programs too, so leave that unset where moves are served.

## Serving moves

```bash
docker compose -f docker-compose.production.yml up -d
```

The game server reaches the service through `AI_SERVICE_URL` and calls `/ai/move`, `/ai/evaluate`, `/ai/evaluate_position`
and `/ai/choice/...` ([AIServiceClient.ts](/src/server/services/AIServiceClient.ts)). If the service doesn't answer, the
game server falls back to its own simpler AI.

The container counts as healthy once `/internal/ladder/health` lists all difficulty levels.

## From training to serving

1. Train and evaluate a model. Training needs a decision of its own each time and isn't part of a deployment.
2. Put the promoted `canonical_*.pth` file into `ai-service/models`. [models/README.md](/ai-service/models/README.md)
   lists the names that are expected.
3. Restart the service so that it loads the new file.

Models are never trained or changed by the service that serves moves.
