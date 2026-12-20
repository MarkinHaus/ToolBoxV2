# TB Registry

Package registry for ToolBox Framework.

## Features

- Package management (mods, libraries, widgets)
- Artifact distribution (installers, binaries)
- Semantic versioning with dependency resolution
- Multi-backend storage (MinIO primary + mirrors)
- Publisher verification system
- Clerk authentication integration

## Quick Start

```bash
# Install dependencies
uv sync

# Run development server
uv run tb-registry

# Run tests
uv run pytest
```

Aus der Repo-Wurzel: `tb --test registry` (braucht `tb-registry/.venv`, also vorher `uv sync` hier).

### Bekannter Fehler (offen)

`tests/test_health.py` nutzt eine Fixture `client`, die `tests/conftest.py` nicht anbietet. Die 3 Health-Tests enden deshalb mit `ERROR at setup` (`fixture 'client' not found`), auch ohne `tb --test`. Gefunden in OODA 5 Testeingang (F16, `docs/devdocs/tb_way/testen/OODA5_bericht.md`), bewusst nicht behoben.

## API Endpoints

- `GET /api/v1/health` - Health check
- `GET /api/v1/packages` - List packages
- `POST /api/v1/packages` - Create package
- `GET /api/v1/packages/{name}` - Get package
- `POST /api/v1/packages/{name}/versions` - Upload version
- `GET /api/v1/artifacts` - List artifacts
- `POST /api/v1/resolve` - Resolve dependencies

## Configuration

Copy `.env.example` to `.env` and configure:

- `CLERK_SECRET_KEY` - Clerk authentication
- `MINIO_PRIMARY_*` - Primary storage
- `MINIO_MIRROR_*` - Optional mirror storage
docker build -t tb-registry .
- docker run -p 4025:4025 --env-file .env tb-registry
-
## License

MIT
