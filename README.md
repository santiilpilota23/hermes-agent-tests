# Hermes Agent Tests

Test suite e coverage reports per Hermes Agent.

## Test Execution

```bash
pytest tests/ -v --cov=hermes-agent --cov-report=html:results/coverage --cov-report=xml:results/coverage.xml
```

## Results

- **Coverage HTML**: `results/coverage/index.html`
- **Coverage XML**: `results/coverage.xml`

## CI

GitHub Actions esegue i test su push su `main`.
