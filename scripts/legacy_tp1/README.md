# Scripts del TP1 (solo referencia histórica)

**No ejecutar.** `setup_split.py` y `eda.py` son versiones previas que crean la columna `Target_Bin` y
**sobrescribirían** `data/interim/train.csv` y `data/processed/test_frozen.csv` con otra semilla/columnas,
invalidando los hashes del split congelado. El split oficial lo crea y verifica `src/data.py::make_split()`.
`gen_nb3.py` y `gen_json.py` generaron el notebook 03 y `reports/numeros_oficiales.json` del TP1.
