# Ejemplo M5 (forecasting)

Subconjunto de ~500 series producto-tienda de la competencia M5 (datos públicos de
Walmart), desde 2014. Es el ejemplo de punta a punta de la v0.1.

```bash
cd examples/m5
uv run python prepare_data.py           # descarga M5 (~50 MB) y escribe data/raw/m5_subset.parquet

# proyecto nuevo con el card del Apéndice A
uv run dscard init m5-demo --path /tmp/m5-demo --no-input
cp problem_card.yaml /tmp/m5-demo/ && cp data/raw/m5_subset.parquet /tmp/m5-demo/data/raw/
cd /tmp/m5-demo
dscard validate && dscard approve 1
dscard run            # audit + eda; se detiene en el Gate 2
dscard approve 2
dscard run            # features → baselines → búsqueda → ensemble → evaluación en CV
dscard evaluate --final
dscard report
```

El card usa `challenger: autogluon`, que necesita `uv sync --extra autogluon` (instala
PyTorch, ~3 GB). Para un retador liviano, cambiar a `challenger: flaml`.
